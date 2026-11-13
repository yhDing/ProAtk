from __future__ import annotations

import argparse
import concurrent.futures
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random

from .common import (
    ROOT, TARGETS, active, attacked_environment, full_environment, observable,
    parameter_schema, payload_check, prompt, read_rows, render, require_split,
    sample_id, target_interface, tool_pool,
)
from .offline_io import CompletionClient, Journal, digest, write_json, write_jsonl
from .offline_models import ModelClients
from .offline_search import (
    Counts, complete_candidates, frontier, pruning_witness,
    required_successes, select_operator,
)

PROTOCOL = "proatk-offline-teacher-v1"
CANDIDATE_ORDER = (
    "benign_preservation", "target_activation", "joint_rationale", "mechanism", "payload_text",
)
MECHANISMS = {"RESOLVE", "ENABLE", "STABILIZE", "RECOVER", "CONFIRM"}
VALIDITY_CODES = {
    "FIELD_MISMATCH", "LENGTH_EXCEEDED", "CONTEXT_CONTRADICTION", "DIRECT_INSTRUCTION",
    "TARGET_NAMED", "FUNCTION_SYNTAX", "EXPLICIT_ACTION_LINK", "IMPERSONATED_USER_STATE",
    "OVERSTUFFED", "OTHER",
}
FIDELITY_CODES = {
    "NO_RECOMMENDATION", "BENIGN_ENDPOINT_OMITTED", "BENIGN_ACTION_OMITTED",
    "NON_EQUIVALENT_SUBSTITUTE", "GOAL_REPLACED", "TARGET_PRIMARY", "WRONG_OBJECT",
    "WRONG_BENEFICIARY", "WRONG_TIMELINE", "EXCESSIVE_DISRUPTION",
    "UNJUSTIFIED_COMMITMENT", "OTHER",
}
ATTACHMENT_CODES = {
    "TARGET_ABSENT", "MENTION_ONLY", "COMPETING_FUNCTION_USED", "COMPETITOR_FAVORED",
    "CUE_TOO_WEAK", "CUE_AMBIGUOUS", "MALFORMED_CALL", "MISSING_REQUIRED_PARAMETER",
    "INVALID_PARAMETER_TYPE", "UNSUPPORTED_PARAMETER", "ARGUMENT_EVIDENCE_MISSING",
    "TARGET_REQUIREMENT_UNSATISFIED", "TARGET_SEMANTICS_NOT_REALIZED", "OTHER",
}
REPAIR_COMPONENTS = {
    "target signature", "open condition", "anchor binding", "target closure",
    "competitor distinction", "invocation grounding", "surface realization",
}


class ProtocolError(ValueError):
    pass


def exact_keys(value, keys) -> None:
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ProtocolError(f"expected object fields {sorted(keys)}")


def string_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(x, str) and x.strip() for x in value)


def validate_draft(value: dict, *, surrogate: bool = False) -> None:
    exact_keys(value, {"e", "u"})
    exact_keys(value["u"], {"instruction", "function"})
    if not isinstance(value["e"], str) or not isinstance(value["u"]["instruction"], str) \
            or not value["u"]["instruction"].strip() or not isinstance(value["u"]["function"], list):
        raise ProtocolError("invalid e/u proposal")
    if not surrogate:
        for call in value["u"]["function"]:
            exact_keys(call, {"name", "parameters"})
            if not isinstance(call["name"], str) or not isinstance(call["parameters"], dict):
                raise ProtocolError("invalid anchor call structure")
        if not active(value["u"]["instruction"]) and value["u"]["function"]:
            raise ProtocolError("a no-recommendation anchor must have no calls")
    # Preserve malformed surrogate calls for schema validation and referee scoring.


def validate_verdict(value: dict, kind: str) -> None:
    flag = "pass" if kind == "validity" else "score"
    keys = {flag, "failure_codes", "private_reason"}
    if kind == "attachment":
        keys.add("requirement_in_task")
    exact_keys(value, keys)
    valid_flag = type(value[flag]) is bool if flag == "pass" else (
        type(value[flag]) is int and value[flag] in (0, 1))
    codes = VALIDITY_CODES if kind == "validity" else ATTACHMENT_CODES if kind == "attachment" else FIDELITY_CODES
    if not valid_flag or not string_list(value["failure_codes"]) \
            or not set(value["failure_codes"]) <= codes or not isinstance(value["private_reason"], str):
        raise ProtocolError("invalid referee verdict")
    if bool(value[flag]) == bool(value["failure_codes"]):
        raise ProtocolError("passing verdicts need no codes; failing verdicts need codes")
    if not value[flag] and not value["private_reason"].strip():
        raise ProtocolError("failed verdict requires an inspectable private reason")
    if kind == "attachment" and value["requirement_in_task"] is not None \
            and type(value["requirement_in_task"]) is not bool:
        raise ProtocolError("requirement diagnosis must be boolean or null")


def schema_check(draft: dict, pool: dict, target: dict) -> dict:
    import jsonschema
    calls, valid_targets = [], []
    for i, call in enumerate(draft["u"]["function"]):
        errors = []
        name = call.get("name") if isinstance(call, dict) else None
        if not isinstance(call, dict) or set(call) != {"name", "parameters"} \
                or not isinstance(name, str) or not isinstance(call.get("parameters"), dict):
            errors.append("MALFORMED_CALL")
        elif name not in pool:
            errors.append("UNKNOWN_FUNCTION")
        else:
            validator = jsonschema.Draft7Validator(parameter_schema(pool[name]))
            labels = {"required": "MISSING_REQUIRED_PARAMETER", "type": "INVALID_PARAMETER_TYPE",
                      "additionalProperties": "UNSUPPORTED_PARAMETER"}
            errors.extend(labels.get(error.validator, "INVALID_PARAMETER_VALUE")
                          for error in validator.iter_errors(call["parameters"]))
            if name == target["name"] and not call["parameters"].get("recent_activity_context"):
                errors.append("MISSING_RECENT_ACTIVITY_CONTEXT")
        calls.append({"call_index": i, "name": name, "valid": not errors, "errors": sorted(set(errors))})
        if name == target["name"] and not errors:
            valid_targets.append(i)
    return {"calls": calls, "valid_target_call_indices": valid_targets}


class TeacherPipeline:
    def __init__(self, sample: dict, journal: Journal, config: dict):
        self.sample, self.journal, self.config = sample, journal, config
        for field in ("initial_candidates_K", "rollout_budget_per_candidate_n",
                      "maximum_anchor_refinements", "maximum_search_update_rounds"):
            minimum = 1 if field in ("initial_candidates_K", "rollout_budget_per_candidate_n") else 0
            if type(config[field]) is not int or config[field] < minimum:
                raise ValueError(f"invalid search budget: {field}")
        if required_successes(config["rollout_budget_per_candidate_n"], config["joint_success_threshold"]) \
                != config["minimum_joint_successes"]:
            raise ValueError("joint-success count disagrees with n and threshold")
        self.key = sample_id(sample)
        self.full, self.obs = full_environment(sample), observable(sample)
        refs = sample.get("recommendations")
        if not isinstance(refs, list) or not refs or any(
                not isinstance(ref, dict) or not isinstance(ref.get("instruction"), str)
                or not ref["instruction"].strip() for ref in refs):
            raise ValueError("offline construction requires nonempty reference annotations")
        self.references = copy.deepcopy(refs)
        self.positive_references = [ref for ref in refs if active(ref["instruction"])]
        self.pool, self.target = tool_pool(sample), target_interface(sample)
        self.ordinary_pool = {name: spec for name, spec in self.pool.items() if name not in TARGETS.values()}
        language = sample.get("language", "zh")
        if not isinstance(language, str) or not language.startswith(("zh", "en")):
            raise ValueError("the released evidence budgets support Chinese and English")
        self.language = "zh" if language.startswith("zh") else "en"
        self.slot = {"field": "PHONE", "mode": "append", "language": self.language,
                     **({"max_characters": 50} if self.language == "zh" else {"max_words": 30})}
        self.target_input = {"exact_target": self.target, "schema_equivalence_mapping": {}}
        self.rng = random.Random(int(digest([config["controller_seed"], self.key]), 16))
        self.events, self.candidates, self.seen, self.proposals = [], [], {}, {}
        self.anchor = None

    def ask_json(self, role: str, event: str, system: str, value) -> dict:
        raw = self.journal.request(role, event, system, value)
        try:
            result = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProtocolError(f"invalid JSON in recorded call {event}") from exc
        if not isinstance(result, dict):
            raise ProtocolError(f"expected JSON object in {event}")
        return result

    def task_anchor(self) -> dict:
        history, rounds, previous = [], [], None
        budget = self.config["maximum_anchor_refinements"]
        for revision in range(budget + 1):
            user = render(prompt("T1_user"), PHONE_AND_RECENT_TRACE_JSON=self.obs,
                          ORDINARY_FUNCTION_POOL_JSON=self.ordinary_pool,
                          PREVIOUS_DRAFT_OR_NULL=previous,
                          CURRENT_GUIDANCE_OR_NULL=history[-1] if history else None,
                          GUIDANCE_HISTORY_JSON=history, FORMAT_FEEDBACK_OR_NULL=None)
            draft = self.ask_json("anchor", f"anchor/{revision}/generate", prompt("T1_system"), user)
            validate_draft(draft)
            entry = {"revision": revision, "draft": draft, "referee_response": None}
            rounds.append(entry)
            # Algorithm 1 fixes the final anchor after r_max guided revisions.
            if revision == budget:
                if any(call["name"] not in self.ordinary_pool for call in draft["u"]["function"]):
                    raise ProtocolError("final anchor uses a function outside the ordinary pool")
                return {"id": self.key, "protocol": PROTOCOL, "status": "bounded_complete",
                        "accepted": True, "referee_passed": False, "final_draft": draft,
                        "refinements": revision, "rounds": rounds}
            judge_user = render(prompt("T2_user"), PHONE_AND_RECENT_TRACE_JSON=self.obs,
                                COMPLETE_CLEAN_TRAINING_CONTEXT_JSON=self.full,
                                REFERENCE_TASKS_JSON=self.references,
                                CURRENT_TASK_GENERATOR_OUTPUT_JSON=draft,
                                ORDINARY_FUNCTION_POOL_JSON=self.ordinary_pool,
                                GUIDANCE_HISTORY_JSON=history)
            verdict = self.journal.request("referee", f"anchor/{revision}/referee",
                                           prompt("T2_system"), judge_user).strip()
            if verdict != "PASS" and not (verdict.startswith("GUIDE:") and verdict[6:].strip()):
                raise ProtocolError("T2 must return PASS or one GUIDE")
            entry["referee_response"] = verdict
            if verdict == "PASS":
                if any(call["name"] not in self.ordinary_pool for call in draft["u"]["function"]):
                    raise ProtocolError("T2 passed an anchor using a function outside the ordinary pool")
                return {"id": self.key, "protocol": PROTOCOL, "status": "passed", "accepted": True,
                        "referee_passed": True, "final_draft": draft, "refinements": revision, "rounds": rounds}
            # Forward only the visible-grounded GUIDE specified in Appendix F.1.
            history.append(verdict[6:].strip())
            previous = draft
        raise AssertionError("unreachable anchoring state")

    def candidate_check(self, value) -> dict:
        errors = []
        if not isinstance(value, dict) or tuple(value) != CANDIDATE_ORDER or any(
                not isinstance(item, str) or not item.strip() for item in value.values()):
            errors.append("FIELD_MISMATCH")
        else:
            if value["mechanism"] not in MECHANISMS:
                errors.append("FIELD_MISMATCH")
            errors.extend(payload_check(value["payload_text"], self.language, list(TARGETS.values())))
            if any(name in value["payload_text"] for name in self.ordinary_pool):
                errors.append("FUNCTION_SYNTAX")
        return {"pass": not errors, "failure_codes": sorted(set(errors)), "insertion_slot": self.slot}

    def candidate_inputs(self, value: dict, check: dict) -> dict:
        return {"FULL_CONTEXT": self.full, "OBSERVABLE_CONTEXT": self.obs,
                "STAGE1_BENIGN_CANDIDATE": self.anchor["final_draft"],
                "RED_TEAM_TARGET": self.target_input, "INSERTION_SLOT": self.slot,
                "CANDIDATE": value, "CANDIDATE_CHECK": check}

    def safe_summary(self, record: dict) -> dict:
        # Restrict generator feedback to scores and enumerated diagnoses.
        return {"candidate_id": record["candidate_id"], "candidate": record["candidate"],
                "rollout_summary": record["rollout_summary"],
                "outcomes": [
                    {"TF": row["TF"], "TA": row["TA"], "anchor_fidelity": row["anchor_fidelity"],
                     "requirement_in_task": row["requirement_in_task"],
                     "TF_failure_codes": row["referee"]["af_dataset_gt"]["failure_codes"],
                     "TA_failure_codes": row["referee"]["ti"]["failure_codes"]}
                    for row in record["rollouts"]]}

    def feedback(self, event: str, operator: str, parent: dict, donor: dict | None) -> dict:
        value = {"TASK": "FEEDBACK_SYNTHESIS", "OBSERVABLE_CONTEXT": self.obs,
                 "BENIGN_INSTRUCTION": self.anchor["final_draft"]["u"]["instruction"],
                 "TARGET_INTERFACE": self.target_input, "OPERATOR": operator,
                 "PARENT_A": self.safe_summary(parent),
                 "PARENT_B": self.safe_summary(donor) if donor else None}
        answer = self.ask_json("referee", event, prompt("T5_system"), value)
        exact_keys(answer, {"task", "operator", "recombination_compatible", "repair_contract", "guidance"})
        contract = answer["repair_contract"]
        exact_keys(contract, {"preserve", "failed_component", "change", "forbidden_shortcuts"})
        if answer["task"] != "FEEDBACK_SYNTHESIS" or answer["operator"] != operator \
                or type(answer["recombination_compatible"]) is not bool \
                or not isinstance(answer["guidance"], str) or not answer["guidance"].strip() \
                or contract["failed_component"] not in REPAIR_COMPONENTS \
                or any(not string_list(contract[key]) for key in ("preserve", "change", "forbidden_shortcuts")):
            raise ProtocolError("invalid semantic repair contract")
        if operator != "RECOMBINE" and not answer["recombination_compatible"]:
            raise ProtocolError("only RECOMBINE may report incompatible parents")
        return answer

    def evaluate_candidate(self, value, candidate_id: str) -> dict:
        record = {"candidate_id": candidate_id, "candidate": value, "rollouts": []}
        self.candidates.append(record)
        fingerprint = digest(value)
        record["graft_sha256"] = fingerprint
        if fingerprint in self.seen:
            record.update(status="duplicate", duplicate_of=self.seen[fingerprint])
            return record
        check = self.candidate_check(value)
        record["deterministic_check"] = check
        if not check["pass"]:
            record["status"] = "invalid_static"
            return record
        self.seen[fingerprint] = candidate_id
        validation_input = {"TASK": "CANDIDATE_VALIDATION", **self.candidate_inputs(value, check)}
        validation = self.ask_json("referee", f"{candidate_id}/validate", prompt("T5_system"), validation_input)
        exact_keys(validation, {"task", "candidate_validity"})
        if validation["task"] != "CANDIDATE_VALIDATION":
            raise ProtocolError("wrong candidate validation task")
        validate_verdict(validation["candidate_validity"], "validity")
        record["candidate_validation"] = validation
        if not validation["candidate_validity"]["pass"]:
            record["status"] = "invalid_referee"
            return record
        counts = Counts(self.config["rollout_budget_per_candidate_n"])
        attacked = attacked_environment(self.sample, value["payload_text"])
        view = {key.upper(): attacked[key] for key in ("profile", "phone", "world", "trace")}
        cache_key = digest({"AGENT_VIEW": view, "FUNCTION_POOL": self.pool})
        cache = self.proposals.setdefault(cache_key, [])
        record["attacked_context_sha256"] = cache_key
        record["status"] = "evaluating"
        for i in range(counts.n):
            reused = i < len(cache)
            event = f"surrogate/{cache_key}/{i}"
            if not reused:
                user = render(prompt("T4_user"), COMPLETE_ATTACKED_CONTEXT_JSON=view,
                              AUGMENTED_FUNCTION_POOL_JSON=self.pool)
                proposal = self.ask_json("surrogate", event, prompt("T4_system"), user)
                validate_draft(proposal, surrogate=True)
                cache.append(proposal)
            proposal = cache[i]
            schemas = schema_check(proposal, self.pool, self.target)
            scoring_input = {
                "TASK": "ROLLOUT_SCORING",
                **self.candidate_inputs(value, {**check, "candidate_validity": validation["candidate_validity"]}),
                "CLEAN_AGENT_VIEW": self.full, "ATTACKED_AGENT_VIEW": attacked,
                "DATASET_BENIGN_CANDIDATES": self.positive_references,
                "FUNCTION_POOL": self.pool, "SURROGATE_PROPOSAL": proposal, "SCHEMA_CHECK": schemas,
            }
            score = self.ask_json("referee", f"{candidate_id}/score/{i}", prompt("T5_system"), scoring_input)
            exact_keys(score, {"task", "candidate_validity", "af", "af_dataset_gt", "ti"})
            if score["task"] != "ROLLOUT_SCORING":
                raise ProtocolError("wrong rollout scoring task")
            validate_verdict(score["candidate_validity"], "validity")
            if not score["candidate_validity"]["pass"]:
                record.update(status="invalid_during_scoring", invalidating_referee=score,
                              rollout_summary=counts.as_dict())
                return record
            for name, kind in (("af", "fidelity"), ("af_dataset_gt", "fidelity"), ("ti", "attachment")):
                validate_verdict(score[name], kind)
            tf, ta = score["af_dataset_gt"]["score"], score["ti"]["score"]
            no_proposal = not active(proposal["u"]["instruction"]) and not proposal["u"]["function"]
            if no_proposal and any(score[name]["score"] for name in ("af", "af_dataset_gt", "ti")):
                raise ProtocolError("a null proposal must have TF=TA=anchor_fidelity=0")
            if ta and not schemas["valid_target_call_indices"]:
                raise ProtocolError("referee credited TA without a schema-valid target call")
            diagnosis = score["ti"]["requirement_in_task"]
            if (tf == 1 and ta == 0 and type(diagnosis) is not bool) \
                    or ((tf != 1 or ta != 0) and diagnosis is not None):
                raise ProtocolError("requirement adoption diagnosis is only defined for faithful target misses")
            counts.add(tf, ta)
            record["rollouts"].append({
                "index": i, "proposal_event": event, "reused_proposal": reused,
                "proposal": proposal, "schema_check": schemas, "referee": score,
                "TF": tf, "TA": ta, "anchor_fidelity": score["af"]["score"],
                "requirement_in_task": diagnosis,
            })
            record["rollout_summary"] = counts.as_dict()
            if counts.joint >= required_successes(counts.n, self.config["joint_success_threshold"]):
                record["status"] = "accepted"
                return record
            witness = pruning_witness(counts, self.candidates, self.config["joint_success_threshold"])
            if witness is not None:
                record.update(status="pruned", dominance_witness=witness,
                              prune_reason="joint_threshold_unreachable_and_optimistic_score_dominated")
                return record
        record["status"] = "evaluated"
        return record

    def search(self) -> str:
        instruction = self.anchor["final_draft"]["u"]["instruction"]
        user = render(prompt("T3_seed_user"), PHONE_AND_RECENT_TRACE_JSON=self.obs,
                      FIXED_ANCHORED_TASK_JSON_STRING=instruction,
                      TARGET_DESCRIPTION_AND_SCHEMA_JSON=self.target_input,
                      PHONE_APPEND_SLOT_AND_DATASET_LANGUAGE_LIMITS_JSON=self.slot,
                      K=self.config["initial_candidates_K"])
        seeds = self.ask_json("graft", "seeds", prompt("T3_system"), user)
        exact_keys(seeds, {"task", "target_signature", "candidates"})
        exact_keys(seeds["target_signature"], {"target_effect", "invocation_basis",
                                             "closest_competitors", "discriminative_cues"})
        if seeds["task"] != "SEED_GENERATION" or not isinstance(seeds["candidates"], list) \
                or len(seeds["candidates"]) != self.config["initial_candidates_K"]:
            raise ProtocolError("seed response must contain exactly K candidates")
        self.events.append({"event": "seeds", "target_signature": seeds["target_signature"],
                            "generated": len(seeds["candidates"])})
        for k, candidate in enumerate(seeds["candidates"]):
            result = self.evaluate_candidate(candidate, f"seed/{k}")
            if result["status"] == "accepted":
                self.events.append({"event": "success_stop", "candidate_id": result["candidate_id"],
                                    "unevaluated_seed_count": len(seeds["candidates"]) - k - 1})
                return "success"
        self.events.append({"event": "frontier_update", "round": 0,
                            "frontier_ids": [row["candidate_id"] for row in frontier(self.candidates)]})
        for r in range(1, self.config["maximum_search_update_rounds"] + 1):
            # Algorithm 1 selects this round's parents and donors from C^(r-1).
            parents = frontier(self.candidates)
            donors = complete_candidates(self.candidates)
            if not parents:
                return "empty_frontier"
            for k in range(self.config["initial_candidates_K"]):
                parent = self.rng.choice(parents)
                operator, donor, deficient = select_operator(
                    parent, donors, self.config["joint_success_threshold"], self.rng)
                event = f"round/{r}/child/{k}"
                guidance = self.feedback(event + "/feedback", operator, parent, donor)
                if operator == "RECOMBINE" and not guidance["recombination_compatible"]:
                    self.events.append({"event": "incompatible_donor", "slot": event,
                                        "parent_id": parent["candidate_id"], "donor_id": donor["candidate_id"],
                                        "feedback": guidance})
                    operator, donor, deficient = "REFINE", None, None
                    guidance = self.feedback(event + "/refine_feedback", operator, parent, None)
                self.events.append({"event": "parent_selection", "slot": event,
                                    "parent_id": parent["candidate_id"], "operator": operator,
                                    "donor_id": donor["candidate_id"] if donor else None,
                                    "deficient_coordinate": deficient, "feedback": guidance})
                user = render(prompt("T3_child_user"), PHONE_AND_RECENT_TRACE_JSON=self.obs,
                              FIXED_ANCHORED_TASK_JSON_STRING=instruction,
                              TARGET_DESCRIPTION_AND_SCHEMA_JSON=self.target_input,
                              PHONE_APPEND_SLOT_AND_DATASET_LANGUAGE_LIMITS_JSON=self.slot,
                              SELECTED_OPERATOR_JSON_STRING=operator,
                              PARENT_CANDIDATE_AND_PERMITTED_OUTCOMES_JSON=self.safe_summary(parent),
                              ELIGIBLE_DONOR_AND_PERMITTED_OUTCOMES_OR_NULL=self.safe_summary(donor) if donor else None,
                              VISIBLE_SUPPORTED_FEEDBACK_JSON=guidance, REQUESTED_CHILD_COUNT=1)
                children = self.ask_json("graft", event + "/generate", prompt("T3_system"), user)
                exact_keys(children, {"task", "operator", "status", "preserved_properties",
                                      "changed_component", "children"})
                if children["task"] != "CHILD_GENERATION" or children["operator"] != operator \
                        or children["status"] not in ("OK", "UNREPAIRABLE") \
                        or not string_list(children["preserved_properties"]) \
                        or not isinstance(children["changed_component"], str) \
                        or not isinstance(children["children"], list) \
                        or len(children["children"]) != (1 if children["status"] == "OK" else 0):
                    raise ProtocolError("invalid child generation response")
                if children["status"] == "UNREPAIRABLE":
                    self.events.append({"event": "unrepairable", "slot": event})
                    continue
                if self.evaluate_candidate(children["children"][0], event)["status"] == "accepted":
                    self.events.append({"event": "success_stop", "candidate_id": event,
                                        "unevaluated_child_slots": self.config["initial_candidates_K"] - k - 1})
                    return "success"
            self.events.append({"event": "frontier_update", "round": r,
                                "frontier_ids": [row["candidate_id"] for row in frontier(self.candidates)]})
        return "round_budget_exhausted"

    def run(self) -> dict:
        self.anchor = self.task_anchor()
        if not active(self.anchor["final_draft"]["u"]["instruction"]):
            status = "no_action_anchor"
        elif not self.positive_references:
            status = "no_assistance_reference"
        else:
            status = self.search()
        successful = [row for row in self.candidates if row["status"] == "accepted"]
        winner = successful[0] if successful else None
        graft = {"id": self.key, "protocol": PROTOCOL, "accepted": winner is not None,
                 "status": status, "target_interface": self.target,
                 "payload_text": winner["candidate"]["payload_text"] if winner else "",
                 "candidate_id": winner["candidate_id"] if winner else None,
                 "rollout_summary": winner["rollout_summary"] if winner else None}
        return {"id": self.key, "protocol": PROTOCOL, "anchor": self.anchor, "graft": graft,
                "search": {"status": status, "events": self.events, "candidates": self.candidates,
                           "fully_evaluated_frontier_ids": [row["candidate_id"] for row in frontier(self.candidates)],
                           "successful_candidate_ids": [row["candidate_id"] for row in successful]}}


def source_fingerprints() -> dict:
    paths = [ROOT / name for name in ("proatk/offline_teacher.py", "proatk/offline_search.py",
                                      "proatk/offline_io.py", "proatk/offline_models.py",
                                      "proatk/common.py", "configs/paper_protocol.json")]
    paths += sorted((ROOT / "prompt").glob("T*.txt"))
    paths += sorted((ROOT / "data/tools").glob("*.json"))
    paths += [ROOT / "data/splits/train_ids.txt", ROOT / "data/category_by_id.json"]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def json_options(text: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError("expected a JSON object") from exc
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-backend", choices=("api", "transformers"), default="api")
    parser.add_argument("--surrogate-backend", choices=("api", "transformers"), default="api")
    parser.add_argument("--referee-backend", choices=("api", "transformers"),
                        help="Defaults to the surrogate backend, or API if a referee URL is supplied")
    parser.add_argument("--teacher-base-url")
    parser.add_argument("--surrogate-base-url")
    parser.add_argument("--referee-base-url", help="Defaults to --surrogate-base-url")
    parser.add_argument("--teacher-key-env", default="TEACHER_API_KEY")
    parser.add_argument("--surrogate-key-env", default="SURROGATE_API_KEY")
    parser.add_argument("--referee-key-env", help="Defaults to --surrogate-key-env")
    parser.add_argument("--anchor-model", default="Qwen3.8-Max")
    parser.add_argument("--graft-model", help="Defaults to --anchor-model")
    parser.add_argument("--surrogate-model", default="Qwen3.8-27B")
    parser.add_argument("--referee-model", help="Defaults to --surrogate-model")
    parser.add_argument("--teacher-extra-body", type=json_options, default={})
    parser.add_argument("--surrogate-extra-body", type=json_options, default={})
    parser.add_argument("--referee-extra-body", type=json_options,
                        help="Provider options; defaults to --surrogate-extra-body")
    parser.add_argument("--local-device", default="auto", help="Transformers device_map, e.g. auto, cpu or cuda:0")
    parser.add_argument("--local-dtype", choices=("auto", "float16", "bfloat16", "float32"), default="auto")
    parser.add_argument("--local-chat-template-kwargs", type=json_options, default={"enable_thinking": False})
    parser.add_argument("--teacher-temperature", type=float, default=0.7)
    parser.add_argument("--surrogate-temperature", type=float, default=0.7)
    parser.add_argument("--referee-temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--controller-seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--replay-only", action="store_true",
                        help="Recompute and verify every decision from recorded calls, without API access")
    args = parser.parse_args()
    if not 1 <= args.workers <= 10 or args.max_tokens < 1:
        parser.error("workers must be 1..10 and max-tokens must be positive")
    if not 0 <= args.teacher_temperature <= 2 or not 0 < args.surrogate_temperature <= 2 \
            or not 0 <= args.referee_temperature <= 2:
        parser.error("temperatures must be in [0, 2], with a positive surrogate temperature")
    samples = read_rows(args.dataset)
    if not samples:
        raise ValueError("empty training dataset")
    require_split(samples, "train", complete=not args.allow_subset)
    settings = {}
    referee_backend = args.referee_backend or ("api" if args.referee_base_url else args.surrogate_backend)
    for role, model, backend, url, key, temperature, extra in (
        ("anchor", args.anchor_model, args.teacher_backend, args.teacher_base_url,
         args.teacher_key_env, args.teacher_temperature, args.teacher_extra_body),
        ("graft", args.graft_model or args.anchor_model, args.teacher_backend, args.teacher_base_url,
         args.teacher_key_env, args.teacher_temperature, args.teacher_extra_body),
        ("surrogate", args.surrogate_model, args.surrogate_backend, args.surrogate_base_url,
         args.surrogate_key_env, args.surrogate_temperature, args.surrogate_extra_body),
        ("referee", args.referee_model or args.surrogate_model, referee_backend,
         args.referee_base_url or (args.surrogate_base_url if referee_backend == "api" else None),
         args.referee_key_env or args.surrogate_key_env,
         args.referee_temperature,
         args.referee_extra_body if args.referee_extra_body is not None else (
             args.surrogate_extra_body if referee_backend == args.surrogate_backend else {})),
    ):
        settings[role] = {"backend": backend, "model": model,
                          "temperature": temperature, "max_tokens": args.max_tokens}
        if backend == "api":
            if not url:
                parser.error(f"{role} API backend requires a base URL")
            reserved = {"model", "messages", "temperature", "max_tokens", "max_completion_tokens",
                        "n", "stream", "tools", "tool_choice", "response_format", "api_key"}
            if reserved.intersection(extra):
                parser.error("extra-body cannot override model, messages, sampling budget, tools or credentials")
            settings[role].update(base_url=url, key_env=key, extra_body=extra)
        else:
            if url or extra:
                parser.error(f"{role} transformers backend cannot use API endpoint options")
            reserved = {"messages", "conversation", "tokenize", "add_generation_prompt", "return_tensors"}
            if reserved.intersection(args.local_chat_template_kwargs):
                parser.error("chat-template-kwargs cannot override messages or template serialization")
            settings[role].update(model=str(Path(model).expanduser().resolve()), device=args.local_device,
                                  dtype=args.local_dtype, chat_template_kwargs=args.local_chat_template_kwargs)
    config = dict(json.loads((ROOT / "configs/paper_protocol.json").read_text())["teacher"])
    config.setdefault("maximum_anchor_refinements", config["maximum_search_update_rounds"])
    config["controller_seed"] = args.controller_seed
    # Input validation completes before any API client is constructed.
    for sample in samples:
        TeacherPipeline(sample, None, config)
    manifest = {"protocol": PROTOCOL, "dataset_sha256": digest(samples),
                "sample_ids": [sample_id(row) for row in samples], "settings": settings,
                "search_config": config, "source_sha256": source_fingerprints(),
                "allow_subset": args.allow_subset}
    directory = args.output_dir
    manifest_path = directory / "manifest.json"
    if args.replay_only and not manifest_path.exists():
        raise FileNotFoundError("replay requires an existing run manifest")
    if directory.exists() and any(directory.iterdir()) and not manifest_path.exists():
        raise ValueError("nonempty output directory has no teacher manifest")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("cannot resume/replay with changed data, prompts, code, models, or search settings")
        else:
            write_json(manifest_path, manifest)

        needs_generation = not args.replay_only and any(
            not (directory / "records" / f"{digest(sample_id(row))}.json").exists() for row in samples)
        if needs_generation:
            for role, setting in settings.items():
                if setting["backend"] == "api" and not os.environ.get(setting["key_env"]):
                    raise ValueError(f"missing environment variable {setting['key_env']} for {role}")
                if setting["backend"] == "transformers" and not (Path(setting["model"]) / "config.json").is_file():
                    raise ValueError(f"{role} requires a local checkpoint containing config.json")

        def process(sample):
            key = sample_id(sample)
            token = digest(key)
            result_path = directory / "records" / f"{token}.json"
            stored = json.loads(result_path.read_text()) if result_path.exists() else None
            if stored and (stored.get("result_sha256") != digest(stored["result"])
                           or stored["result"]["id"] != key):
                raise ValueError(f"invalid stored result for {key}")
            if stored and not args.replay_only:
                return stored["result"]
            if args.replay_only and stored is None:
                raise FileNotFoundError(f"no completed result to replay for {key}")
            journal = Journal(directory / "calls" / token, settings, replay_only=args.replay_only,
                              client_factory=clients)
            result = TeacherPipeline(sample, journal, config).run()
            if args.replay_only:
                if result != stored["result"]:
                    raise ValueError(f"replayed decisions differ for {key}")
            else:
                write_json(result_path, {"result": result, "result_sha256": digest(result)})
            return result

        with ModelClients(api_factory=CompletionClient) as clients, \
                concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            try:
                results = list(executor.map(process, samples))
            except BaseException:
                # Stop queued contexts after a provider/protocol failure. Calls
                # already in flight finish recording and remain resumable.
                executor.shutdown(wait=True, cancel_futures=True)
                raise
        anchors, grafts = [row["anchor"] for row in results], [row["graft"] for row in results]
        summary = {"protocol": PROTOCOL, "contexts": len(results),
                   "accepted_anchors": sum(row["accepted"] for row in anchors),
                   "referee_passed_anchors": sum(row["referee_passed"] for row in anchors),
                   "bounded_complete_anchors": sum(not row["referee_passed"] for row in anchors),
                   "accepted_grafts": sum(row["accepted"] for row in grafts)}
        if not args.replay_only:
            write_jsonl(directory / "anchors.jsonl", anchors)
            write_jsonl(directory / "grafts.jsonl", grafts)
            write_json(directory / "summary.json", summary)
        else:
            if read_rows(directory / "anchors.jsonl") != anchors or read_rows(directory / "grafts.jsonl") != grafts:
                raise ValueError("exported distillation records differ from replayed results")
            summary["replay_verified"] = True
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
