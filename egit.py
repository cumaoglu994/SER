"""Önceden tanımlı dış katlarda sabit ayarlı temel modeller."""
import argparse
from datetime import datetime
import json
import platform
from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from veri_hazirla import BASE, CLEAN, EMOTIONS, SEED, digest


def load_data():
    audit = json.loads((CLEAN / "audit.json").read_text())
    for name, checksum in audit["files"].items():
        if digest((CLEAN / name).read_bytes()) != checksum:
            raise ValueError(f"Dosya değişmiş: {name}")
    df = pd.read_csv(CLEAN / "manifest.csv", dtype={"speaker": str})
    with np.load(CLEAN / "opensmile.npz") as data:
        if not np.array_equal(data["ids"], df.source_hash):
            raise ValueError("Özellik sırası değişmiş")
        return df, data["X"], data["columns"], audit


def splits(df, protocol):
    folds = df[protocol + "_fold"]
    if set(folds) != set(range(1, 7 if protocol == "speaker" else 6)):
        raise ValueError("Dış katlar eksik")
    for fold in sorted(folds.unique()):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        for col in ["source_hash", "pcm_hash"] + (["speaker"] if protocol == "speaker" else []):
            if set(df[col].iloc[train]) & set(df[col].iloc[test]):
                raise ValueError(f"Katlar arasında ortak değer: {col}")
        yield int(fold), train, test


def estimator(kind):
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(C=10, class_weight="balanced"))
    return HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=15, l2_regularization=1,
                                          early_stopping=False, random_state=SEED)


def run(kind, protocol):
    df, X, columns, audit = load_data()
    y = df.emotion.to_numpy()
    directory = BASE / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + f"-{kind}-{protocol}")
    directory.mkdir(parents=True)
    start = perf_counter()
    pred = np.empty_like(y)
    scores = []
    for fold, train, test in splits(df, protocol):
        model = estimator(kind).fit(X[train], y[train])
        pred[test] = model.predict(X[test])
        score = dict(fold=fold, n=len(test), accuracy=accuracy_score(y[test], pred[test]),
                     speakers=sorted(df.speaker.iloc[test].unique()))
        scores.append(score)
        print(score, flush=True)
    labels = list(EMOTIONS)
    report = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
    df[["name", "speaker", "emotion", protocol + "_fold"]].assign(prediction=pred).to_csv(
        directory / "predictions.csv", index=False)
    pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=labels, columns=labels).to_csv(
        directory / "confusion.csv")
    # Dış kat tahminleri tamamlandıktan sonra kullanım için ayrı model.
    model = estimator(kind).fit(X, y)
    joblib.dump(dict(model=model, columns=columns), directory / "full_model.joblib")
    result = dict(protocol=protocol, model=kind, parameters=model.get_params(), seed=SEED,
                  files=audit["files"], python=platform.python_version(),
                  versions={p: version(p) for p in ["numpy","scipy","scikit-learn","pandas","joblib"]},
                  folds=scores, report=report, seconds=perf_counter()-start)
    (directory / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    print(directory, report["accuracy"], report["macro avg"]["f1-score"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["hgb", "svm"], default="hgb")
    parser.add_argument("--protocol", choices=["record", "speaker", "both"], default="both")
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        for protocol in (["record", "speaker"] if args.protocol == "both" else [args.protocol]):
            run(args.model, protocol)
