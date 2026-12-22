"""Aynı iç tahminlerden logaritmik olasılıklarla ikinci üst model."""
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from egit import load_data, splits
from stack_models import NAMES
from veri_hazirla import EMOTIONS


def train(path, ids, y):
    with np.load(path) as data:
        np.testing.assert_array_equal(data["ids"],ids)
        np.testing.assert_array_equal(data["y"],y[ids])
        model = make_pipeline(FunctionTransformer(np.clip, kw_args={"a_min":1e-7, "a_max":1.}),
                              FunctionTransformer(np.log), StandardScaler(),
                              LogisticRegression(C=.1,max_iter=1500))
        return model.fit(data["oof"],y[ids])


def main(out):
    df, _, _, audit = load_data()
    cfg = json.loads((out/"config.json").read_text())
    if cfg["files"] != audit["files"] or cfg["order"] != NAMES:
        raise ValueError("Deney eşleşmiyor")
    labels = list(EMOTIONS)
    y = df.label.to_numpy()
    probs = np.full((len(df),4),np.nan)
    for fold,a,b in splits(df,"record"):
        model = train(out/f"inner_{fold}.npz",a,y)
        with np.load(out/f"outer_{fold}.npz") as p:
            np.testing.assert_array_equal(p["ids"],b)
            probs[b] = model.predict_proba(np.column_stack([p[k] for k in NAMES]))
    np.testing.assert_allclose(probs.sum(axis=1),1)
    pred = np.array(labels)[probs.argmax(axis=1)]
    report = classification_report(df.emotion,pred,labels=labels,output_dict=True)
    report["fold_correct"] = (df.emotion==pred).groupby(df.record_fold).sum().tolist()
    print(report["accuracy"],report["macro avg"])
    (out/"log_metrics.json").write_text(json.dumps(report,indent=2))
    pd.DataFrame(confusion_matrix(df.emotion,pred,labels=labels),index=labels,
                 columns=labels).to_csv(out/"confusion_log.csv")
    df[["name","record_fold","emotion"]].assign(log_stack=pred).to_csv(out/"log_predictions.csv",index=False)
    meta = train(out/"inner_full.npz",np.arange(len(df)),y)
    joblib.dump(meta,out/"log_meta.joblib")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
