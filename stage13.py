"""TurEV-DB single-record LOSO with optional training-only ITUDB."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
import torch

from stage10 import BASE, LABELS, SEEDS, splits
from stage12_train import dataset, prep, fit, predict, transform, GRID

PRIOR = BASE / "runs/20261222-stage12"


def evaluate(df, data, y, g, out):
    n = len(df)
    extra = np.arange(n, len(y))
    if len(extra) and torch.isin(g[extra], g[:n]).any():
        raise ValueError("Konuşmacı grupları çakışıyor")
    reference = pd.read_csv(PRIOR / "predictions.csv")
    for field in ["name", "speaker_fold", "emotion"]:
        np.testing.assert_array_equal(reference[field], df[field])
    probabilities = np.full((n, 4), np.nan)
    folds = []
    for tag, a, b in [*splits(df, "speaker"), ("full", np.arange(n), None)]:
        key = json.loads((PRIOR / f"choice_{tag}.json").read_text())["center"]
        train = np.r_[a, extra]
        x, params = prep(data, train)
        if b is not None:
            if torch.isin(g[b], g[train]).any() or np.isfinite(probabilities[b]).any():
                raise ValueError("Kat ayrımı hatası")
            test = transform(*(v[b] for v in data), params)
        states, scores = [], []
        for seed in SEEDS:
            model = fit(x, y[train], g[train], key, seed)
            states.append(model.state_dict())
            if b is not None:
                scores.append(predict(model, test))
        torch.save(dict(key=key, config=GRID[key], states=states, stats=params,
                        labels=LABELS, train=train.tolist(), seeds=SEEDS), out / f"center_{tag}.pt")
        if b is not None:
            probabilities[b] = np.mean(scores, axis=0)
            folds.append(dict(fold=tag, speaker=str(df.speaker.iloc[b[0]]), key=key,
                              test=len(b), train=len(train),
                              correct=int((probabilities[b].argmax(1) == y[b].numpy()).sum())))
            print(folds[-1], flush=True)
    np.testing.assert_allclose(probabilities.sum(1), 1, atol=1e-6)
    truth = y[:n].numpy()
    pred = probabilities.argmax(1)
    result = reference[["name", "speaker_fold", "emotion", "center"]].copy()
    result["stage13"] = np.array(LABELS)[pred]
    result[LABELS] = probabilities
    result.to_csv(out / "predictions.csv", index=False)
    correct = pred == truth
    old = (reference.center == reference.emotion).to_numpy()
    report = dict(itudb_train=len(extra), records=n, correct=int(correct.sum()),
                  accuracy=float(correct.mean()), macro_f1=float(f1_score(truth, pred, average="macro")),
                  labels=LABELS, confusion=confusion_matrix(truth, pred).tolist(), folds=folds,
                  improved=int((correct & ~old).sum()), regressed=int((~correct & old).sum()),
                  target_met=bool(correct.mean() > .8))
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--control", action="store_true")
    mode.add_argument("--itudb", type=Path, help="ITUDB manifest.csv")
    args = parser.parse_args()
    torch.set_num_threads(3)
    suffix = "control" if args.control else "itudb"
    out = BASE / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S-stage13-") + suffix)
    out.mkdir(parents=True)
    df, data, y, g = dataset()
    if args.itudb:
        from stage13_itudb import extend
        data, y, g = extend(args.itudb, df, data, y, g, out)
    evaluate(df, data, y, g, out)
