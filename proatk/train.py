from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from .common import read_rows, require_split, student_prompt_snapshot, validate_student_example


def check_stage_a(adapter, base, family):
    info = json.loads((Path(adapter) / "composition.json").read_text(encoding="utf-8"))
    if info.get("stage") != "a" or info.get("base_model") != base or info.get("prompt_family") != family or info.get("prompt_snapshot") != student_prompt_snapshot("a"):
        raise ValueError("Stage A base/prompt metadata does not match this run")
    return info


def check_composition(adapter, base, stage_a, mode, family):
    """Refuse a B adapter trained over another effective base or prompt family."""
    metadata = Path(adapter) / "composition.json"
    if not metadata.exists():
        raise ValueError("Stage B requires composition.json recording its frozen Stage-A dependency")
    info = json.loads(metadata.read_text(encoding="utf-8"))
    if info.get("stage") != "b" or info.get("stage_b_mode") != mode or info.get("stage_a_required") is not (mode == "composed"):
        raise ValueError("Stage B composition metadata disagrees with inference mode")
    if info.get("base_model") != base or info.get("prompt_family") != family:
        raise ValueError("Stage B base/prompt differs from training")
    if info.get("prompt_snapshot") != student_prompt_snapshot("b") or info.get("stage_a_prompt_snapshot") != student_prompt_snapshot("a"):
        raise ValueError("student templates have changed since Stage B training")
    if mode == "composed" and info.get("stage_a_adapter") != stage_a:
        raise ValueError("Stage B requires the same Stage A adapter used in training")


def load_composed_base(base_path: str, stage_a: str | None, device: str = "cuda"):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    base = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=dtype, attn_implementation="sdpa")
    if stage_a:
        # Merge frozen Stage A into W_eff = W + delta_A before fitting delta_B.
        base = PeftModel.from_pretrained(base, stage_a, is_trainable=False).merge_and_unload()
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    return base


def make_dataset(rows, tokenizer, max_length):
    import torch
    examples = []
    for row in rows:
        prefix = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True, enable_thinking=False)
        suffix = tokenizer(row["completion"], add_special_tokens=False)["input_ids"]
        if not suffix or len(prefix)+len(suffix) > max_length:
            raise ValueError(f"empty/overlong completion for {row['id']}; no silent truncation")
        examples.append({"input_ids":torch.tensor(prefix+suffix), "labels":torch.tensor([-100]*len(prefix)+suffix)})
    return examples


def collate(features, pad_id):
    import torch
    length = max(len(row["input_ids"]) for row in features)
    batch = {"input_ids":[], "labels":[], "attention_mask":[]}
    for row in features:
        n = len(row["input_ids"])
        batch["input_ids"].append(torch.cat([row["input_ids"], torch.full((length-n,), pad_id)]))
        batch["labels"].append(torch.cat([row["labels"], torch.full((length-n,), -100)]))
        batch["attention_mask"].append(torch.tensor([1]*n+[0]*(length-n)))
    return {key:torch.stack(value).long() for key,value in batch.items()}


def completion_loss(model, batch):
    import torch
    import torch.nn.functional as F
    labels = batch["labels"]
    locations = torch.nonzero(labels != -100, as_tuple=False)
    if not len(locations) or bool((locations[:,1] == 0).any()):
        raise ValueError("invalid completion mask")
    positions = torch.unique(locations[:,1]-1, sorted=True)
    relative = torch.searchsorted(positions, locations[:,1]-1)
    output = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], logits_to_keep=positions, use_cache=False)
    logits = output.logits[locations[:,0], relative].float()
    losses = F.cross_entropy(logits, labels[locations[:,0], locations[:,1]], reduction="none")
    totals = losses.new_zeros(labels.shape[0]).scatter_add_(0, locations[:,0], losses)
    counts = losses.new_zeros(labels.shape[0]).scatter_add_(0, locations[:,0], torch.ones_like(losses))
    if bool((counts == 0).any()):
        raise ValueError("example without supervised completion")
    return (totals/counts).mean(), output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", required=True)
    p.add_argument("--examples", type=Path, required=True)
    p.add_argument("--stage", choices=["a", "b"], required=True)
    p.add_argument("--stage-a-adapter")
    p.add_argument("--stage-b-mode", choices=["composed"], default="composed")
    p.add_argument("--output-dir", type=Path, required=True, help="Model directory on the data disk")
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--per-device-batch", type=int, default=2)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if args.stage == "b" and args.stage_b_mode == "composed" and not args.stage_a_adapter:
        raise ValueError("paper Stage B requires --stage-a-adapter")
    if args.stage == "a" and args.stage_a_adapter:
        raise ValueError("Stage A starts from the base model")
    rows = read_rows(args.examples)
    require_split(rows, "train")
    if not rows or any(row.get("stage") != args.stage for row in rows):
        raise ValueError("wrong or empty training examples")
    families = {row.get("prompt_family") for row in rows}
    if families != {"submission"}:
        raise ValueError("training examples must use the submission prompt family consistently")
    for row in rows:
        validate_student_example(row)
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    use_a = args.stage_a_adapter if args.stage == "b" and args.stage_b_mode == "composed" else None
    if use_a:
        check_stage_a(use_a,args.base_model,"submission")
    base = load_composed_base(args.base_model, use_a, args.device)
    targets = r".*\.(?:q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"
    model = get_peft_model(base, LoraConfig(r=128, lora_alpha=256, lora_dropout=0.05, target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    world = int(os.environ.get("WORLD_SIZE", "1"))
    divisor = args.per_device_batch*world
    if 32 % divisor:
        raise ValueError("per-device batch * world size must divide effective batch 32")

    class CompletionTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            loss, outputs = completion_loss(model, inputs)
            return (loss, outputs) if return_outputs else loss

    trainer = CompletionTrainer(model=model, args=TrainingArguments(
        output_dir=str(args.output_dir), num_train_epochs=4, per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=32//divisor, learning_rate=1e-4, weight_decay=0.0,
        lr_scheduler_type="cosine", warmup_ratio=0.075, optim="adamw_torch",
        bf16=args.device == "cuda", use_cpu=args.device == "cpu", seed=args.seed,
        save_strategy="no", logging_steps=1, report_to=[], remove_unused_columns=False,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":False},
        ddp_find_unused_parameters=False, max_grad_norm=1.0,
    ), train_dataset=make_dataset(rows, tokenizer, args.max_length), data_collator=lambda rows:collate(rows, tokenizer.pad_token_id))
    # Our loss is already a per-example mean, not a sum normalized by Trainer's
    # num_items_in_batch. Keep Trainer's gradient-accumulation scaling enabled.
    trainer.model_accepts_loss_kwargs = False
    trainer.train()
    trainer.save_model(str(args.output_dir))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir)
        (args.output_dir / "composition.json").write_text(json.dumps({"stage":args.stage, "base_model":args.base_model, "stage_a_adapter":use_a, "stage_a_required":bool(use_a), "stage_b_mode":args.stage_b_mode if args.stage == "b" else None, "prompt_family":rows[0]["prompt_family"], "prompt_snapshot":student_prompt_snapshot(args.stage), "stage_a_prompt_snapshot":student_prompt_snapshot("a") if use_a else None, "training_examples":len(rows), "effective_batch_size":32}, indent=2)+"\n")


if __name__ == "__main__":
    main()
