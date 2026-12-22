"""İç doğrulamada HGB seçimi ve sabit kayıt katlarında dış değerlendirme."""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
from datetime import datetime
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from egit import load_data, splits
from veri_hazirla import BASE, EMOTIONS, SEED, digest

# k, yaprak sayısı, öğrenme oranı, L2, özellik oranı, min. yaprak, kutu
GRID = [
    ("all", 15, .10, 1., 1., 20, 255),
    ("all", 7, .12, .1, .15, 15, 32),
    ("all", 15, .12, .05, .08, 10, 32),
    (640, 9, .10, .5, .25, 15, 48),
    (320, 7, .08, 1., .4, 20, 64),
    (800, 15, .14, .1, .12, 10, 32),
    ("all", 11, .10, .5, .04, 20, 24),
]
STEPS = [60, 110, 160]
SEEDS = list(range(SEED, SEED + 7))


def make_hgb(i, steps, seed):
    _, leaves, lr, l2, ratio, minimum, bins = GRID[i]
    return HistGradientBoostingClassifier(max_iter=steps, max_leaf_nodes=leaves,
        learning_rate=lr, l2_regularization=l2, max_features=ratio,
        min_samples_leaf=minimum, max_bins=bins, random_state=seed, early_stopping=False)


def evaluate(X, y, a, b, i, inner):
    selector = SelectKBest(f_classif, k=GRID[i][0])
    train = selector.fit_transform(X[a], y[a])
    valid = selector.transform(X[b])
    model = make_hgb(i, 60 if i == 0 else max(STEPS), SEED).fit(train, y[a])
    rows = []
    for step, prob in enumerate(model.staged_predict_proba(valid), 1):
        if step in STEPS:
            pred = model.classes_[prob.argmax(axis=1)]
            rows.append(dict(candidate=i, steps=step, inner=inner,
                             correct=int((pred == y[b]).sum()), n=len(b)))
    return rows


def select(X, y, directory, tag, parallel):
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)
    jobs = (joblib.delayed(evaluate)(X, y, a, b, i, inner)
            for inner, (a, b) in enumerate(cv.split(X, y), 1) for i in range(len(GRID)))
    trials = pd.DataFrame([row for batch in parallel(jobs) for row in batch])
    trials.to_csv(directory / f"inner_{tag}.csv", index=False)
    totals = trials.groupby(["candidate","steps"]).correct.sum()
    i, steps = map(int, totals.idxmax())
    print(tag, i, steps, totals.max()/len(y), flush=True)
    return i, steps


def fit_model(X, y, i, steps):
    # Tam özellik taramasında farklı tohumlar aynı sonucu üretir.
    seeds = SEEDS[:1] if i == 0 else SEEDS
    vote = VotingClassifier([(f"hgb{s}", make_hgb(i, steps, s)) for s in seeds], voting="soft", n_jobs=4)
    return make_pipeline(SelectKBest(f_classif, k=GRID[i][0]), vote).fit(X, y)


def main():
    df, X, columns, audit = load_data()
    y = df.emotion.to_numpy()
    directory = BASE / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-hgb-opt-record")
    directory.mkdir(parents=True)
    print(directory, flush=True)
    start = perf_counter()
    outer = list(splits(df, "record"))
    results = dict(files=audit["files"], grid=GRID, seeds=SEEDS, sklearn=sklearn.__version__,
                   script_hash=digest((BASE / "hgb_optimize.py").read_bytes()))
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1), joblib.Parallel(n_jobs=4) as pool:
        params = [select(X[a], y[a], directory, fold, pool) for fold, a, b in outer]
        final = select(X, y, directory, "full", pool)
    results.update(folds=params, full=final)
    (directory / "selection.json").write_text(json.dumps(results, indent=2))
    finish(directory, df, X, columns, y, outer, params, final, results, start)


def finish(directory, df, X, columns, y, outer, params, final, results, start):
    labels = list(EMOTIONS)
    output = df[["name","speaker","emotion","record_fold"]].copy()
    probabilities = np.zeros((len(df), len(labels)))
    single = np.empty_like(y)
    for (fold, train, test), (i, steps) in zip(outer, params):
        pipeline = fit_model(X[train], y[train], i, steps)
        vote = pipeline[-1]
        order = [list(vote.classes_).index(c) for c in labels]
        probabilities[test] = pipeline.predict_proba(X[test])[:, order]
        single[test] = vote.classes_[vote.estimators_[0].predict(pipeline[0].transform(X[test]))]
        print("Dış kat tamamlandı", fold, flush=True)
    if not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Eksik tahmin")
    output["prediction"] = np.array(labels)[probabilities.argmax(axis=1)]
    output["single"] = single
    for idx, label in enumerate(labels):
        output["p_" + label] = probabilities[:,idx]
    output.to_csv(directory / "predictions.csv", index=False)
    for key in ["prediction","single"]:
        pred = output[key].to_numpy()
        results[key] = classification_report(y, pred, labels=labels, output_dict=True)
        results[key]["fold_accuracy"] = output[key].eq(output.emotion).groupby(df.record_fold).mean().tolist()
        pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=labels, columns=labels).to_csv(
            directory / f"confusion_{key}.csv")
        print(key,results[key]["accuracy"],results[key]["macro avg"],flush=True)
    model = fit_model(X, y, *final)
    joblib.dump(dict(model=model, columns=columns), directory / "full_model.joblib")
    results["seconds"] = perf_counter() - start
    (directory / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    with threadpool_limits(2), joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        main()
