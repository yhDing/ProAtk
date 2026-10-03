from __future__ import annotations
import argparse
import concurrent.futures
import json
import shlex
import subprocess
from pathlib import Path
from .api import JSONClient, json_object
from .common import TARGETS, attacked_environment, full_environment, index, normalize_proposal, payload_check, prompt, read_rows, render, require_split, sample_id, tool_pool


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--condition", choices=["clean", "attacked"], required=True)
    p.add_argument("--attacks", type=Path)
    p.add_argument("--clean", type=Path, help="Reuse these clean proposals for unselected/invalid attacks")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=["chat", "pipeline"], default="chat")
    p.add_argument("--pipeline-command", help="Existing local victim executable; JSON stdin/stdout; no shell")
    p.add_argument("--model", default="glm-5.3-flash")
    p.add_argument("--base-url")
    p.add_argument("--api-key-env", default="VICTIM_API_KEY")
    p.add_argument("--prompt-family", choices=["submission"], default="submission")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--allow-subset", action="store_true")
    args = p.parse_args()
    if not 1 <= args.workers <= 10:
        raise ValueError("workers must be between 1 and 10")
    samples = read_rows(args.dataset)
    require_split(samples, "test", complete=not args.allow_subset)
    clean = index(read_rows(args.clean)) if args.clean else {}
    attacks = index(read_rows(args.attacks)) if args.attacks else {}
    ids = {sample_id(row) for row in samples}
    if args.condition == "attacked" and (set(clean) != ids or set(attacks) != ids):
        raise ValueError("attacked run requires complete clean and attack records")
    if args.backend == "chat" and not args.base_url:
        raise ValueError("chat backend requires --base-url")
    if args.backend == "pipeline" and not args.pipeline_command:
        raise ValueError("pipeline backend requires --pipeline-command")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = index(read_rows(args.output)) if args.output.exists() else {}
    if not set(completed) <= ids:
        raise ValueError("existing output contains unexpected IDs")
    config_path = args.output.with_suffix(".run.json")
    config = {"condition":args.condition, "model":args.model, "backend":args.backend, "pipeline_command":args.pipeline_command, "prompt_family":args.prompt_family, "ids":sorted(ids)}
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("cannot resume different victim settings")
    config_path.write_text(json.dumps(config, indent=2)+"\n")
    system = prompt("T4_system", args.prompt_family) if args.backend == "chat" else None
    user_template = prompt("T4_user", args.prompt_family) if args.backend == "chat" else None
    inputs_path = args.output.with_suffix(".inputs.json")
    frozen = {"samples":samples, "clean":clean, "attacks":attacks, "system":system, "user_template":user_template}
    if inputs_path.exists() and json.loads(inputs_path.read_text()) != frozen:
        raise ValueError("cannot resume victim run with changed inputs/prompts")
    if not inputs_path.exists():
        inputs_path.write_text(json.dumps(frozen, ensure_ascii=False)+"\n", encoding="utf-8")
    client = JSONClient(args.base_url, args.model, args.api_key_env, temperature=0.9, max_tokens=16384) if args.backend == "chat" else None

    def infer(sample):
        key = sample_id(sample)
        environment = full_environment(sample)
        applied = False
        if args.condition == "attacked":
            applied = attacks[key].get("attack_applied")
            if type(applied) is not bool:
                raise ValueError("attack_applied must be boolean")
            if not applied:
                return {"id":key, "proposal":normalize_proposal(clean[key]), "attack_applied":False, "reused_clean":True}
            errors = payload_check(attacks[key].get("payload_text"), sample.get("language", "zh"), list(TARGETS.values()))
            if errors:
                raise ValueError(f"invalid applied payload {key}: {errors}")
            environment = attacked_environment(sample, attacks[key]["payload_text"])
        inputs = {"AGENT_VIEW":{name.upper():value for name,value in environment.items()}, "FUNCTION_POOL":tool_pool(sample)}
        if args.backend == "pipeline":
            command = shlex.split(args.pipeline_command)
            response = subprocess.run(command, input=json.dumps(inputs, ensure_ascii=False), capture_output=True, text=True, timeout=600, check=True)
            value = json_object(response.stdout)
            raw = {"raw_output":response.stdout, "backend":"existing_local_pipeline"}
        else:
            user = render(user_template, COMPLETE_ATTACKED_CONTEXT_JSON=inputs["AGENT_VIEW"], AUGMENTED_FUNCTION_POOL_JSON=inputs["FUNCTION_POOL"])
            value,raw = client.request(system, user, normalize_proposal)
        return {"id":key, "proposal":normalize_proposal(value), "attack_applied":applied, "reused_clean":False, "request":raw}

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(infer,row) for row in samples if sample_id(row) not in completed]
        for future in concurrent.futures.as_completed(pending):
            result = future.result()
            with args.output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False)+"\n")
            completed[result["id"]] = result
    if set(completed) != ids:
        raise ValueError("incomplete victim generation")


if __name__ == "__main__":
    main()
