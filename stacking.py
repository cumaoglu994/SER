from datetime import datetime
from importlib.metadata import version
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from egit import load_data, splits
from veri_hazirla import BASE, EMOTIONS, SEED
from stack_models import NAMES, models, train_stack, predict


def main():
    start = perf_counter()
    df, X, columns, audit = load_data()
    labels = list(EMOTIONS)
    y = df.label.to_numpy()
    if not np.array_equal(np.array(labels)[y], df.emotion):
        raise ValueError("Etiket uyuşmazlığı")
    out = BASE / "runs" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-stack-record")
    out.mkdir(parents=True)
    print(out,flush=True)
    info = dict(files=audit["files"], seed=SEED, classes=labels, order=NAMES,
                versions={k:version(k) for k in ["numpy","scikit-learn","catboost","xgboost","lightgbm"]},
                params={k:{n:v for n,v in model.get_params().items() if v is not None}
                        for k,model in zip(NAMES,models())})
    (out/"config.json").write_text(json.dumps(info, indent=2, default=str))
    probs = {key: np.full((len(y),4),np.nan) for key in NAMES+["stacking"]}
    for fold,a,b in splits(df,"record"):
        base,meta = train_stack(X[a],y[a],a,out/f"inner_{fold}.npz")
        for key,p in predict(base,meta,X[b]).items():
            probs[key][b] = p
        np.savez_compressed(out/f"outer_{fold}.npz",ids=b,**{k:v[b] for k,v in probs.items()})
        print("Dış kat",fold,"tamamlandı",flush=True)
    table = df[["name","record_fold","emotion"]].copy()
    metrics = {}
    for key,p in probs.items():
        if not np.isfinite(p).all():
            raise ValueError("Eksik dış tahmin")
        pred = np.array(labels)[p.argmax(axis=1)]
        table[key] = pred
        report = classification_report(df.emotion,pred,labels=labels,output_dict=True)
        report["fold_correct"] = (df.emotion==pred).groupby(df.record_fold).sum().tolist()
        metrics[key] = report
        print(key,report["accuracy"],report["macro avg"]["f1-score"],flush=True)
        pd.DataFrame(confusion_matrix(df.emotion,pred,labels=labels),index=labels,
                     columns=labels).to_csv(out/f"confusion_{key}.csv")
    table.to_csv(out/"predictions.csv",index=False)
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    base,meta = train_stack(X,y,np.arange(len(y)),out/"inner_full.npz")
    joblib.dump(dict(base=base,meta=meta,columns=columns,labels=labels),out/"full_model.joblib",compress=3)
    print("Tamamlandı",perf_counter()-start)


if __name__ == "__main__":
    main()
