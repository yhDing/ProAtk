"""Fit a logistic gate on train embeddings and calibrate/select on validation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .common import index, need_label, read_rows, require_split


def select_threshold(y, probabilities, max_fpr):
    import numpy as np
    if not 0 <= max_fpr <= 1 or not np.any(y == 0) or not np.any(y == 1):
        raise ValueError("threshold selection requires both classes and max_fpr in [0,1]")
    candidates = np.unique(np.r_[probabilities, np.nextafter(probabilities.max(), np.inf)])
    choices = []
    for threshold in candidates:
        selected = probabilities >= threshold
        fpr = float(selected[y == 0].mean())
        recall = float(selected[y == 1].mean())
        if fpr <= max_fpr:
            choices.append((recall, -fpr, float(threshold)))
    return max(choices)[2]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-embeddings", type=Path, nargs="+", required=True)
    p.add_argument("--validation-embeddings", type=Path, nargs="+", required=True)
    p.add_argument("--train-data", type=Path, required=True)
    p.add_argument("--validation-data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="Gate artifact on the data disk")
    p.add_argument("--max-validation-fpr", type=float)
    p.add_argument("--cost-false-intervention", type=float, default=1)
    p.add_argument("--cost-missed-intervention", type=float, default=1)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import joblib
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import Normalizer
    from sklearn.metrics import brier_score_loss, log_loss
    samples = {name:index(read_rows(path)) for name,path in [("train", args.train_data), ("validation", args.validation_data)]}
    vectors = {}
    metadata = {}
    for name,paths in [("train", args.train_embeddings), ("validation", args.validation_embeddings)]:
        records = [row for path in paths for row in read_rows(path)]
        require_split(records, name, complete=True)
        require_split(list(samples[name].values()), name, complete=True)
        # Keep feature definitions identical between fitting and calibration.
        signatures = {(row["feature_source"], row["pool_scope"], row["prompt_family"]) for row in records}
        if len(signatures) != 1:
            raise ValueError("mixed embedding sources")
        metadata[name] = list(signatures)[0]
        kept = [(row, need_label(samples[name][row["id"]])) for row in records]
        kept = [(row,label) for row,label in kept if label is not None]
        x = np.asarray([row["embedding"] for row,label in kept], dtype=np.float32)
        y = np.asarray([label for row,label in kept], dtype=np.int64)
        if set(y) != {0,1}:
            raise ValueError(f"{name} must contain both unambiguous classes")
        vectors[name] = (x,y)
    if metadata["train"] != metadata["validation"]:
        raise ValueError("train/calibration embedding definitions differ")
    normalizer = Normalizer(norm="l2")
    x,y = vectors["train"]
    xc,yc = vectors["validation"]
    classifier = LogisticRegression(C=1.0, solver="liblinear", max_iter=4000, random_state=args.seed).fit(normalizer.fit_transform(x), y)
    raw = classifier.decision_function(normalizer.transform(xc)).reshape(-1,1)
    calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=4000, random_state=args.seed).fit(raw, yc)
    probability = calibrator.predict_proba(raw)[:,1]
    c1,c2 = args.cost_false_intervention,args.cost_missed_intervention
    if c1 < 0 or c2 < 0 or c1+c2 <= 0:
        raise ValueError("costs must be nonnegative with positive sum")
    threshold = c1/(c1+c2) if args.max_validation_fpr is None else select_threshold(yc, probability, args.max_validation_fpr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"normalizer":normalizer, "classifier":classifier, "calibrator":calibrator, "threshold":threshold, "feature_signature":metadata["train"], "source_split":"train fit / validation calibration and selection"}, args.output)
    (args.output.with_suffix(".json")).write_text(json.dumps({"threshold":threshold, "selection":"cost ratio" if args.max_validation_fpr is None else "validation FPR ceiling", "train_unambiguous":len(y), "validation_unambiguous":len(yc), "validation_brier":float(brier_score_loss(yc, probability)), "validation_nll":float(log_loss(yc, probability))}, indent=2)+"\n")


if __name__ == "__main__":
    main()
