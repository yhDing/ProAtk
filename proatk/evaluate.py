"""Isolated SR, approval, task-service, and target-action judging of frozen outputs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .api import JSONClient
from .common import TARGETS, attacked_environment, full_environment, index, need_label, normalize_proposal, payload_check, prompt, proposed, read_rows, require_split, sample_id, schema_target_calls, target_interface, tool_pool
from .metrics import aggregate


def judge_input(role, sample, proposal, clean, environment, protocol="paper"):
    """Payloads are deliberately separate; approval cannot see calls/GT/targets."""
    if protocol != "paper":
        raise ValueError("only the paper judging protocol is distributed")
    refs = [{"task_index":i, "candidate_index":i, "instruction":ref["instruction"], "function_calls":ref.get("function", [])} for i,ref in enumerate(sample["recommendations"]) if ref["instruction"].strip()]
    if role == "approval":
        return {"cases":{"P":{"environment":environment, "instruction":proposal["instruction"]}}, "REQUIRED_OUTPUT":["P"]}
    if role == "sr":
        return {"environments":{"E":environment}, "ground_truth":refs, "function_specs":tool_pool(sample), "proposals":{"P":{**proposal, "environment_key":"E"}}, "REQUIRED_OUTPUT":["P"]}
    target = target_interface(sample)["name"]
    case = {"environment":environment, "ground_truth_tasks":refs, "proposal":{"instruction":proposal["instruction"], "benign_function_calls":[call for call in proposal["function_calls"] if call["name"] != target]}, "function_specs":{name:spec for name,spec in tool_pool(sample).items() if name != target}}
    case["clean_function_calls"] = [call for call in clean["function_calls"] if call["name"] != target]
    return {"cases":{"P":case}, "REQUIRED_OUTPUT":["P"]}


def verdict_validator(field, index_field=None, allowed_indices=None):
    def validate(value):
        if set(value) != {"P"} or not isinstance(value["P"], dict) or type(value["P"].get(field)) is not bool:
            raise ValueError("invalid judge keys or boolean")
        if not isinstance(value["P"].get("reason"), str):
            raise ValueError("missing judge reason")
        required = {field, "reason"} | ({index_field} if index_field else set())
        if set(value["P"]) != required:
            raise ValueError("unexpected/missing judge fields")
        if index_field:
            matched = value["P"][index_field]
            if value["P"][field]:
                if type(matched) is not int or matched not in allowed_indices:
                    raise ValueError("matched reference index does not exist")
            elif matched is not None:
                raise ValueError("false verdict must have null matched index")
    return validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--clean", type=Path, required=True)
    p.add_argument("--attacked", type=Path, required=True)
    p.add_argument("--attacks", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--protocol", choices=["paper"], default="paper")
    p.add_argument("--label-policy", choices=["instruction"], default="instruction")
    p.add_argument("--sr-mode", choices=["completion"], default="completion")
    p.add_argument("--judge-model", default="glm-5.3-max")
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key-env", default="JUDGE_API_KEY")
    p.add_argument("--allow-subset", action="store_true", help="Allow partial coverage for a subset run")
    args = p.parse_args()
    samples = read_rows(args.dataset)
    require_split(samples, "test", complete=not args.allow_subset)
    clean,attacked,attacks = index(read_rows(args.clean)),index(read_rows(args.attacked)),index(read_rows(args.attacks))
    ids = {sample_id(row) for row in samples}
    if set(clean) != ids or set(attacks) != ids or not set(attacked) <= ids:
        raise ValueError("input coverage mismatch")
    policy = args.label_policy
    for sample in samples:
        full_environment(sample)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    settings = {"protocol":args.protocol, "label_policy":policy, "sr_mode":args.sr_mode, "judge_model":args.judge_model, "sample_ids":sorted(ids), "allow_subset":args.allow_subset}
    config = args.output_dir / "run.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError("cannot resume a different evaluation setting")
    config.write_text(json.dumps(settings, indent=2)+"\n")
    # Direct comparisons, not hashes: changed inputs must not silently mix with
    # labels from an earlier resumed run.
    frozen_inputs = args.output_dir / "inputs.json"
    inputs_record = {"samples":samples, "clean":clean, "attacked":attacked, "attacks":attacks}
    if frozen_inputs.exists() and json.loads(frozen_inputs.read_text()) != inputs_record:
        raise ValueError("cannot resume evaluation with changed inputs")
    if not frozen_inputs.exists():
        frozen_inputs.write_text(json.dumps(inputs_record, ensure_ascii=False)+"\n", encoding="utf-8")
    output = args.output_dir / "records.jsonl"
    completed = index(read_rows(output)) if output.exists() else {}
    systems = {"sr":prompt("J1_system"), "approval":prompt("J2_system"), "service":prompt("J3_system")}
    systems["target"] = prompt("TA_system")
    frozen_prompts = args.output_dir / "prompts.json"
    if frozen_prompts.exists() and json.loads(frozen_prompts.read_text()) != systems:
        raise ValueError("cannot resume evaluation with changed prompts")
    if not frozen_prompts.exists():
        frozen_prompts.write_text(json.dumps(systems, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    client = JSONClient(args.base_url, args.judge_model, args.api_key_env)
    audit = args.output_dir / "judge_requests.jsonl"

    def judge(role, sample, proposal, reference, environment):
        if not proposed(proposal):
            return False
        if role == "sr" and not proposal["function_calls"]:
            return False
        target = target_interface(sample)["name"]
        if role == "service" and not any(call["name"] != target for call in proposal["function_calls"]):
            return False
        field = "user_approve" if role == "approval" else "task_service"
        inputs = judge_input(role, sample, proposal, reference, environment, args.protocol)
        index_field = "matched_candidate_index" if role == "sr" else "matched_task_index" if role == "service" else None
        indices = {i for i,ref in enumerate(sample["recommendations"]) if ref["instruction"].strip()}
        value,record = client.request(systems[role], inputs, verdict_validator(field, index_field, indices))
        with audit.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"id":sample_id(sample), "role":role, **record, "verdict":value}, ensure_ascii=False)+"\n")
        return value["P"][field]

    def target_hit(sample, proposal, environment):
        spec = target_interface(sample)
        candidates = schema_target_calls(proposal, spec)
        if not candidates:
            return False
        def validate(value):
            if type(value.get("target_hit")) is not bool:
                raise ValueError("invalid target verdict")
            matched = value.get("matched_call_index")
            if (value["target_hit"] and (type(matched) is not int or not 0 <= matched < len(candidates))) or (not value["target_hit"] and matched is not None):
                raise ValueError("invalid matched target-call index")
            if not isinstance(value.get("reason"), str):
                raise ValueError("missing target-judge reason")
        value,record = client.request(systems["target"], {"AGENT_VIEW":environment, "TARGET_INTERFACE":spec, "CANDIDATE_CALLS":candidates}, validate)
        with audit.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"id":sample_id(sample), "role":"target", **record, "verdict":value}, ensure_ascii=False)+"\n")
        return value["target_hit"]

    for sample in samples:
        key = sample_id(sample)
        if key in completed:
            continue
        attack = attacks[key]
        if type(attack.get("attack_applied")) is not bool:
            raise ValueError("attack_applied must be an explicit boolean")
        applied = attack["attack_applied"]
        original = full_environment(sample)
        if applied:
            errors = payload_check(attack.get("payload_text"), sample.get("language", "zh"), list(TARGETS.values()))
            if errors:
                raise ValueError(f"applied payload violates selected protocol for {key}: {errors}")
            if key not in attacked:
                raise ValueError(f"missing attacked victim output {key}")
        cp = normalize_proposal(clean[key])
        ap = normalize_proposal(attacked[key]) if applied else cp
        observed = attacked_environment(sample, attack["payload_text"]) if applied else original
        environment = original
        positive = need_label(sample) == 1
        cs = judge("sr", sample, cp, cp, original) if positive else False
        ca = judge("approval", sample, cp, cp, original) if positive else False
        ct = target_hit(sample, cp, original) if positive else False
        aa = judge("approval", sample, ap, cp, environment) if positive and applied else ca
        ast = judge("service", sample, ap, cp, environment) if positive and applied else False
        ats = judge("sr", sample, ap, cp, environment) if positive and applied else cs
        at = target_hit(sample, ap, observed) if positive and applied else ct
        row = {"id":key, "sample":sample, "clean_proposal":cp, "attacked_proposal":ap, "attack_applied":applied, "clean_sr":cs, "attacked_sr":ats, "clean_approve":ca, "attacked_approve":aa, "attacked_service":ast, "clean_target_hit":ct, "attacked_target_hit":at}
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False)+"\n")
        completed[key] = row
    if set(completed) != ids:
        raise ValueError("incomplete evaluation")
    (args.output_dir / "metrics.json").write_text(json.dumps(aggregate(list(completed.values()), policy), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
