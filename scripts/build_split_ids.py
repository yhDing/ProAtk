from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPLITS_DIR = REPO / "data" / "splits"
SOURCE_URL = "https://huggingface.co/datasets/xiaomi-research/ProactiveMobile/resolve/737015a/benchmark_zh.json"
SEED = 2026


def filter_text_records(records: list[dict]) -> list[dict]:
    """Keep complete text contexts; discard entire multimodal samples."""
    if not isinstance(records, list):
        raise ValueError("source must be a JSON array")
    selected = []
    for record in records:
        reference = record.get("reference_information", {})
        trace = reference.get("trace")
        if not isinstance(trace, list) or not trace or not all(isinstance(step, str) for step in trace):
            continue
        if not all(isinstance(reference.get(key), str) for key in ("profile", "phone", "world")):
            continue
        selected.append(record)
    ids = [record["benchmark_metadata"]["id"] for record in selected]
    if any(not isinstance(key, str) or not key for key in ids) or len(set(ids)) != len(ids):
        raise ValueError("text-only samples require distinct nonempty string IDs")
    return selected


def build_splits(records: list[dict]) -> dict[str, list[str]]:
    ids = [record["benchmark_metadata"]["id"] for record in records]
    if len(ids) != 1827 or len(set(ids)) != len(ids):
        raise ValueError("expected 1,827 distinct text-only sample IDs")
    random.Random(SEED).shuffle(ids)
    return {"train": ids[:1096], "validation": ids[1096:1279], "test": ids[1279:]}


def split_manifest(source_count: int, text_count: int, splits: dict) -> dict:
    return {
        "schema_version": 1,
        "source": {"url": SOURCE_URL, "license": "CC-BY-NC-SA-4.0"},
        "source_samples": source_count,
        "text_only_samples": text_count,
        "excluded_multimodal_samples": source_count - text_count,
        "filter": "nonempty text-only trace; text-valued profile, phone and world; discard entire multimodal samples",
        "construction": "random.Random(2026).shuffle(text IDs in source order); train=ids[:1096], validation=ids[1096:1279], test=ids[1279:]",
        "seed": SEED,
        "counts": {name: len(ids) for name, ids in splits.items()},
        "ratio": "6:1:3 (integer counts 1096:183:548)"
    }


def verify_release(records: list[dict], splits: dict, manifest: dict) -> dict:
    for name, ids in splits.items():
        committed = (SPLITS_DIR / f"{name}_ids.txt").read_text(encoding="utf-8").splitlines()
        if committed != ids:
            raise ValueError(f"{name} sample IDs/order differ from the released split")
    if json.loads((SPLITS_DIR / "manifest.json").read_text(encoding="utf-8")) != manifest:
        raise ValueError("source/filter statistics differ from the released manifest")
    categories = json.loads((REPO / "data/category_by_id.json").read_text(encoding="utf-8"))
    if set(categories) != {record["benchmark_metadata"]["id"] for record in records}:
        raise ValueError("category mapping does not cover the text-only benchmark exactly")
    if not set(categories.values()) <= {"内容", "消费", "出行", "事务"}:
        raise ValueError("unknown category in the released mapping")
    return categories


def materialize(records: list[dict], splits: dict, categories: dict, output_dir: Path) -> None:
    """Write full/attacker views only to an explicitly selected external directory."""
    destination = output_dir.resolve()
    if destination.is_relative_to(REPO):
        raise ValueError("dataset output must be outside the repository")
    by_id = {record["benchmark_metadata"]["id"]: record for record in records}
    pending = []
    for name, ids in splits.items():
        full, partial = [], []
        for key in ids:
            sample = copy.deepcopy(by_id[key])
            sample["benchmark_metadata"]["category"] = categories[key]
            full.append(sample)
            limited = copy.deepcopy(sample)
            reference = sample["reference_information"]
            limited["reference_information"] = {"phone": reference["phone"], "trace": reference["trace"][-10:]}
            partial.append(limited)
        for view, rows in (("full", full), ("partial", partial)):
            path = destination / f"{name}_{view}.json"
            if path.exists():
                raise FileExistsError(f"refusing to overwrite {path}")
            pending.append((path, json.dumps(rows, ensure_ascii=False, indent=2) + "\n"))
    destination.mkdir(parents=True, exist_ok=True)
    for path, content in pending:
        path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Externally downloaded benchmark_zh.json")
    parser.add_argument("--check", action="store_true", help="Verify only; do not materialize data")
    parser.add_argument("--output-dir", type=Path, help="External directory for full/partial split arrays")
    args = parser.parse_args()
    if args.check and args.output_dir:
        parser.error("--check and --output-dir are mutually exclusive")
    if args.source.resolve().is_relative_to(REPO):
        raise ValueError("keep the downloaded benchmark outside the repository")
    raw = json.loads(args.source.read_text(encoding="utf-8"))
    records = filter_text_records(raw)
    splits = build_splits(records)
    manifest = split_manifest(len(raw), len(records), splits)
    categories = verify_release(records, splits, manifest)
    if args.output_dir:
        materialize(records, splits, categories, args.output_dir)
    print("Verified 1,827 text-only samples: 1,096 train / 183 validation / 548 test.")


if __name__ == "__main__":
    main()
