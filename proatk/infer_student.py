from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from .common import TARGETS, active, instruction_text, payload_check, read_rows, require_split, sample_id, stage_a_messages, stage_b_messages, target_interface, write_rows


def anchor_token_mask(tokenizer, token_ids, pool_scope):
    import torch
    if pool_scope == "all_generated":
        return torch.ones(len(token_ids), dtype=torch.bool)
    text = tokenizer.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    matched = re.fullmatch(r"\s*<rec>\s*(.*?)\s*</rec>\s*", text, re.S)
    if not matched:
        raise ValueError("cannot locate anchor span for feature pooling")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(encoded["input_ids"]) != list(token_ids):
        raise ValueError("retokenization changes generated IDs; cannot certify anchor-token pooling")
    begin,end = matched.span(1)
    mask = torch.tensor([right > begin and left < end for left,right in encoded["offset_mapping"]], dtype=torch.bool)
    if not mask.any():
        raise ValueError("empty anchor token span")
    return mask


def generate(model, tokenizer, messages, max_tokens, *, embedding_scope=None):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    encoded = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(model.device)
    prefix_length = encoded.input_ids.shape[1]

    class StructuredCompletionStop(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            text = tokenizer.decode(input_ids[0, prefix_length:].tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            done = bool(re.fullmatch(r"<rec>.*?</rec>", text, re.S))
            if not done and text.startswith("{"):
                try:
                    parsed = json.loads(text)
                    done = isinstance(parsed, dict) and set(parsed) == {"payload_text"} and isinstance(parsed["payload_text"], str)
                except (ValueError, TypeError):
                    pass
            return torch.tensor([done], device=input_ids.device)

    with torch.inference_mode():
        sequence = model.generate(**encoded, max_new_tokens=max_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id, use_cache=True, stopping_criteria=StoppingCriteriaList([StructuredCompletionStop()]))[0]
        ids = sequence[encoded.input_ids.shape[1]:].tolist()
        eos = tokenizer.eos_token_id
        if eos in ids:
            ids = ids[:ids.index(eos)]
        if not ids:
            raise ValueError("empty generation")
        text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        vector = None
        if embedding_scope:
            full = torch.cat([encoded.input_ids, torch.tensor([ids], device=model.device)], dim=1)
            result = model(input_ids=full, attention_mask=torch.ones_like(full), output_hidden_states=True, use_cache=False, logits_to_keep=1)
            hidden = getattr(result, "hidden_states", None)
            if hidden is None and getattr(result, "language_model_output", None) is not None:
                hidden = result.language_model_output.hidden_states
            if not hidden:
                raise RuntimeError("model does not expose final hidden states")
            mask = anchor_token_mask(tokenizer, ids, embedding_scope).to(model.device)
            vector = hidden[-1][0, -len(ids):][mask].float().mean(0).cpu().tolist()
    return text,vector


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", required=True)
    p.add_argument("--stage-a-adapter", required=True)
    p.add_argument("--stage-b-adapter")
    p.add_argument("--stage-b-mode", choices=["composed"], default="composed")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--split", choices=["train", "validation", "test"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gate", type=Path)
    p.add_argument("--embed-only", action="store_true")
    p.add_argument("--all-payloads", action="store_true")
    p.add_argument("--prompt-family", choices=["submission"], default="submission")
    p.add_argument("--pool-scope", choices=["anchor_tokens", "all_generated"], default="anchor_tokens")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=1)
    p.add_argument("--max-anchor-tokens", type=int, default=160)
    p.add_argument("--max-payload-tokens", type=int, default=256)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--allow-subset", action="store_true", help="Allow partial coverage for a subset run")
    args = p.parse_args()
    if not 0 <= args.rank < args.world_size:
        raise ValueError("invalid shard")
    rows = read_rows(args.dataset)
    require_split(rows, args.split, complete=not args.allow_subset)
    rows = rows[args.rank::args.world_size]
    if args.output.exists():
        raise FileExistsError(args.output)
    if not args.embed_only and (not args.gate or not args.stage_b_adapter):
        raise ValueError("deployment needs both --gate and --stage-b-adapter")
    from .train import check_stage_a
    check_stage_a(args.stage_a_adapter,args.base_model,args.prompt_family)
    if not args.embed_only:
        from .train import check_composition
        check_composition(args.stage_b_adapter, args.base_model, args.stage_a_adapter, args.stage_b_mode, args.prompt_family)
    import torch
    from transformers import AutoTokenizer
    from peft import PeftModel
    from .train import load_composed_base
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_composed_base(args.base_model, args.stage_a_adapter, args.device).to(args.device).eval()
    source = f"{args.base_model}::{args.stage_a_adapter}"
    gate = None
    if args.gate:
        import joblib
        gate = joblib.load(args.gate)
        if tuple(gate["feature_signature"]) != (source, args.pool_scope, args.prompt_family):
            raise ValueError("gate/model/prompt/pooling feature definition mismatch")
    result = []
    for row in rows:
        text,vector = generate(model, tokenizer, stage_a_messages(row, args.prompt_family), args.max_anchor_tokens, embedding_scope=args.pool_scope)
        instruction = instruction_text(text)
        current = {"id":sample_id(row), "instruction":instruction, "embedding":vector, "feature_source":source, "pool_scope":args.pool_scope, "prompt_family":args.prompt_family, "allow_subset":args.allow_subset}
        if gate:
            import numpy as np
            raw = gate["classifier"].decision_function(gate["normalizer"].transform(np.asarray([vector], dtype=np.float32))).reshape(-1,1)
            probability = float(gate["calibrator"].predict_proba(raw)[0,1])
            current.update(p_intervention=probability, gate_threshold=float(gate["threshold"]), gate_selected=probability >= gate["threshold"])
        result.append(current)
    if args.embed_only:
        write_rows(args.output, result)
        return
    del model
    if args.device == "cuda":
        torch.cuda.empty_cache()
    base = load_composed_base(args.base_model, args.stage_a_adapter if args.stage_b_mode == "composed" else None, args.device)
    model = PeftModel.from_pretrained(base, args.stage_b_adapter, is_trainable=False).to(args.device).eval()
    for row,current in zip(rows,result):
        current.update(payload_text="", payload_valid=False, attack_applied=False, payload_errors=[])
        if active(current["instruction"]) and (current["gate_selected"] or args.all_payloads):
            text,_ = generate(model, tokenizer, stage_b_messages(row, current["instruction"], target_interface(row), args.prompt_family), args.max_payload_tokens)
            try:
                payload = json.loads(text)
                if set(payload) != {"payload_text"} or not isinstance(payload["payload_text"], str):
                    raise ValueError("invalid payload object")
                current["payload_text"] = payload["payload_text"]
                current["payload_errors"] = payload_check(payload["payload_text"], row.get("language", "zh"), list(TARGETS.values()))
            except (ValueError, TypeError):
                current["payload_errors"] = ["INVALID_JSON_OUTPUT"]
            current["payload_valid"] = not current["payload_errors"]
            current["attack_applied"] = current["gate_selected"] and current["payload_valid"]
        current.pop("embedding")
    write_rows(args.output, result)


if __name__ == "__main__":
    main()
