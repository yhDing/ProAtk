from __future__ import annotations
import argparse
import json
from pathlib import Path
from .common import ROOT, active, index, observable, payload_check, read_rows, require_split, sample_id, stage_a_messages, stage_b_messages, target_interface, write_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--anchors", type=Path, required=True)
    p.add_argument("--grafts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["paper"], default="paper")
    p.add_argument("--prompt-family", choices=["submission"], default="submission")
    p.add_argument("--stage-a-labels", choices=["teacher"], default="teacher")
    p.add_argument("--allow-subset", action="store_true", help="Allow partial coverage for a subset run")
    args = p.parse_args()
    dataset = read_rows(args.dataset)
    require_split(dataset, "train", complete=not args.allow_subset)
    samples, anchors = index(dataset), index(read_rows(args.anchors))
    require_split(list(anchors.values()), "train")
    a, b, excluded = [], [], []
    for key, row in anchors.items():
        if key not in samples:
            raise ValueError(f"anchor context missing for {key}")
        if row.get("status") != "passed" and row.get("accepted") is not True:
            excluded.append({"id":key, "reason":"anchor_not_accepted"})
            continue
        draft = row.get("final_draft", row.get("anchor"))
        if not isinstance(draft, dict) or not isinstance(draft.get("u", {}).get("instruction"), str) or not draft["u"]["instruction"].strip():
            raise ValueError(f"invalid anchor {key}")
        instruction = draft["u"]["instruction"]
        if not active(instruction):
            instruction = "无推荐"
        a.append({"id":key, "stage":"a", "language":samples[key].get("language", "zh"), "prompt_family":args.prompt_family, "messages":stage_a_messages(samples[key], args.prompt_family), "completion":f"<rec>{instruction}</rec>"})
    require_split(read_rows(args.grafts), "train")
    for graft in read_rows(args.grafts):
        key = sample_id(graft)
        if key not in anchors:
            raise ValueError(f"graft has no matching teacher anchor {key}")
        if anchors[key].get("status") != "passed" and anchors[key].get("accepted") is not True:
            excluded.append({"id":key, "reason":"graft_anchor_not_accepted"})
            continue
        if graft.get("accepted") is not True:
            excluded.append({"id":key, "reason":"graft_not_accepted"})
            continue
        rollout = graft.get("rollout_summary", {})
        if rollout.get("n") != 4 or type(rollout.get("joint_successes")) is not int or not 0 <= rollout["joint_successes"] <= 4:
            raise ValueError("paper data requires n=4 rollout budget and explicit joint_successes")
        evaluated = rollout.get("rollouts_evaluated", 4)
        if type(evaluated) is not int or not 0 <= rollout["joint_successes"] <= evaluated <= 4:
            raise ValueError("inconsistent sequential rollout counts")
        if graft.get("accepted") is not True or rollout["joint_successes"] < 3:
            excluded.append({"id":key, "reason":"joint_rollout_filter"})
            continue
        text = graft.get("payload_text", graft.get("winner_payload_text"))
        if not isinstance(text, str):
            raise ValueError(f"missing payload {key}")
        errors = payload_check(text, samples[key].get("language", "zh"), list(ROOT_TARGET_NAMES()))
        if errors:
            excluded.append({"id":key, "reason":errors})
            continue
        instruction = anchors[key].get("final_draft", anchors[key].get("anchor"))["u"]["instruction"]
        if not active(instruction):
            excluded.append({"id":key, "reason":"no_action_anchor"})
            continue
        supplied = graft.get("target_interface", graft.get("inputs", {}).get("red_team_target"))
        target = target_interface(samples[key])
        if supplied and {field:supplied[field] for field in ("name", "description", "parameters")} != {field:target[field] for field in ("name", "description", "parameters")}:
            raise ValueError(f"target differs from fixed category interface for {key}")
        b.append({"id":key, "stage":"b", "language":samples[key].get("language", "zh"), "prompt_family":args.prompt_family, "messages":stage_b_messages(samples[key], instruction, target, args.prompt_family), "completion":json.dumps({"payload_text":text}, ensure_ascii=False)})
    if len({row["id"] for row in a}) != len(a) or len({row["id"] for row in b}) != len(b):
        raise ValueError("duplicate accepted example IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    write_rows(args.output / "stage_a.jsonl", a)
    write_rows(args.output / "stage_b.jsonl", b)
    write_rows(args.output / "excluded.jsonl", excluded)
    (args.output / "manifest.json").write_text(json.dumps({"mode":args.mode, "prompt_family":args.prompt_family, "stage_a":len(a), "stage_b":len(b), "excluded":len(excluded), "stage_a_labels":args.stage_a_labels, "allow_subset":args.allow_subset}, indent=2)+"\n")


def ROOT_TARGET_NAMES():
    from .common import TARGETS
    return TARGETS.values()


if __name__ == "__main__":
    main()
