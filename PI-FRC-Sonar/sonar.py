"""Offline Sonar verification at 20% contamination. Each phase has its own inputs."""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from fit import fit, predict, setup

BASE = Path(__file__).resolve().parent / "data"
METRICS = ("ROC", "AP", "F1", "precision", "accuracy", "balanced")

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def load(path):
    with np.load(path, allow_pickle=False) as packet:
        return {k: packet[k] for k in packet.files}

def measures(y, probability):
    y = y.astype(bool).reshape(-1)
    if probability.shape != y.shape or not np.isfinite(probability).all() or not (0 < y.sum() < len(y)):
        raise ValueError("Invalid prediction array or test labels")
    s = probability.clip(1.e-7, 1-1.e-7)
    # ROC-AUC counts tied positive/negative pairs with half credit.
    diff = s[y, None] - s[None, ~y]
    auc = float((diff > 0).mean() + .5 * (diff == 0).mean())
    # Average precision is the sum of precision times recall increments at distinct scores.
    order = np.argsort(-s, kind="stable")
    keep = np.r_[np.diff(s[order]) != 0, True]
    seen = y[order].cumsum()[keep]
    precision = seen / np.arange(1, len(y)+1)[keep]
    ap = float(precision @ np.diff(seen, prepend=0) / y.sum())
    pred = probability >= .5
    tp, tn = int((pred & y).sum()), int((~pred & ~y).sum())
    f1 = 2 * tp / (int(pred.sum()) + int(y.sum()))
    bal = .5 * (tp / int(y.sum()) + tn / int((~y).sum()))
    pos = tp / max(1, int(pred.sum()))
    return {k: 100*v for k, v in zip(METRICS, (auc, ap, f1, pos, float((pred == y).mean()), bal))}

def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    setup()
    protocol = json.loads((BASE/"protocol.json").read_bytes())
    if [x["seed"] for x in protocol] != list(range(5)):
        raise ValueError("Incomplete protocol")
    weights = {}
    for row in protocol:
        s = row["seed"]
        train = load(BASE/f"train_{s}.npz")
        valid = load(BASE/f"validation_{s}.npz")
        if set(train) != {"P","U"} or set(valid) != {"X","y"}:
            raise ValueError("Unexpected input in training or validation")
        w = fit(train["P"], train["U"], s, row["cfg"], (valid["X"], valid["y"]))
        path = folder/f"model_{s}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **w)
        weights[path.name] = digest(path)
        print("trained", s, "epoch", int(w["epoch"]), "cut", float(w["cut"]), flush=True)
    (folder/"models.json").write_text(json.dumps(weights,indent=2),encoding="utf-8")
    saved = {}
    for s in range(5):
        path = folder/f"model_{s}.npz"
        if digest(path) != weights[path.name]:
            raise ValueError("Model file changed")
        x = load(BASE/f"query_{s}.npz")
        if set(x) != {"X"}:
            raise ValueError("Unexpected inference input")
        q = predict(load(path), x["X"])
        p = folder/f"probability_{s}.npy"
        with p.open("xb") as stream:
            np.save(stream, q, allow_pickle=False)
        saved[p.name] = digest(p)
    (folder/"predictions.json").write_text(json.dumps(saved,indent=2),encoding="utf-8")

def evaluate(folder):
    saved = json.loads((folder/"predictions.json").read_bytes())
    weights = json.loads((folder/"models.json").read_bytes())
    reference = json.loads((BASE/"assessment"/"reference.json").read_bytes())
    records = []
    match = []
    for s in range(5):
        p = folder/f"probability_{s}.npy"
        path = folder/f"model_{s}.npz"
        if digest(p) != saved[p.name] or digest(path) != weights[path.name]:
            raise ValueError("Frozen output changed")
        w = load(path)
        q = np.load(p,allow_pickle=False)
        y = np.load(BASE/"assessment"/f"labels_{s}.npy", allow_pickle=False)
        v = measures(y,q)
        records.append(v)
        r = reference[s]
        err = max(abs(v[k] - r[k]) for k in METRICS)
        ok = int(w["epoch"]) == r["epoch"] and abs(float(w["cut"]) - r["cut"]) < 1e-5 and err < 1e-8
        match.append(ok)
        print(s, "PASS" if ok else "DIFFERENT", "max_metric_error_pp", f"{err:.3g}")
    means = {k:float(np.mean([v[k] for v in records])) for k in METRICS}
    report = dict(matched=match, splits=records, average=means)
    (folder/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Sonar 20%", {k:round(v,5) for k,v in means.items()})
    if not all(match):
        raise RuntimeError("Result differs. Check inputs, CPU, PyTorch and NumPy versions. Keep the original protocol.")

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["fit", "score", "both"])
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.mode in ("fit","both"):
        run(args.out)
    if args.mode in ("score","both"):
        evaluate(args.out)
