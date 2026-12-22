"""Aynı kayıt katlarında HuBERT, Wav2Vec 2.0 LoRA ve birleşik model."""
from pathlib import Path
import sys
import json
from importlib.metadata import version
import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from egit import load_data, splits
from stage6_hubert import PRIOR, SETTINGS
from veri_hazirla import EMOTIONS, CLEAN, digest

GROUPS = {"prior":("old",),"hubert":("hub",),"hubert_lora":("hub","lora"),
          "prior_hubert":("old","hub"),"prior_hubert_frozen":("old","hub","frozen"),
          "combined":("old","hub","lora")}


def read(out,tag,ids,inner):
    suffix = ("inner_" if inner else "")+str(tag)+".npz"
    old_file = PRIOR / (("inner_" if inner else "outer_") + str(tag) + ".npz")
    with np.load(old_file) as old,np.load(out/("hubert_"+suffix)) as h,np.load(out/("lora_"+suffix)) as l:
        for r in [old,h,l]:
            np.testing.assert_array_equal(r["ids"],ids)
        if inner:
            for r in [h,l]:
                np.testing.assert_array_equal(r["fold"],old["fold"])
        return dict(old=old["z"],hub=h["z"],lora=l["logits"],frozen=l["frozen"])


def concat(d,keys):
    return np.column_stack([d[k] for k in keys])


def main(out):
    df,_,_,audit = load_data()
    labels = list(EMOTIONS)
    prior = pd.read_csv(PRIOR/"predictions.csv")
    for col in ["name","emotion","record_fold"]:
        np.testing.assert_array_equal(prior[col],df[col])
    if json.loads((PRIOR/"config.json").read_text())["files"]!=audit["files"]:
        raise ValueError("Veri değişmiş")
    probs = {n:np.full((len(df),4),np.nan) for n in ["frozen","lora",*GROUPS]}
    y = df.label.to_numpy()
    for tag,a,b in [*splits(df,"record"),("full",np.arange(len(df)),None)]:
        tr = read(out,tag,a,True)
        if b is not None:
            te = read(out,tag,b,False)
            for k in ["frozen","lora"]:
                probs[k][b] = softmax(te[k].astype(float),axis=1)
        meta = {}
        for n,keys in GROUPS.items():
            clf = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1500))
            clf.fit(concat(tr,keys),y[a])
            if b is not None:
                probs[n][b] = clf.predict_proba(concat(te,keys))
            else:
                meta[n] = clf
    joblib.dump(meta,out/"stack.joblib")
    table = df[["name","record_fold","emotion"]].copy()
    reports = {}
    for n,p in probs.items():
        np.testing.assert_allclose(p.sum(1),1)
        table[n] = np.array(labels)[p.argmax(axis=1)]
        r = classification_report(df.emotion,table[n],labels=labels,output_dict=True)
        r["fold_correct"] = (df.emotion==table[n]).groupby(df.record_fold).sum().tolist()
        reports[n] = r
        print(n,sum(r["fold_correct"]),round(r["accuracy"]*100,3),round(r["macro avg"]["f1-score"],5),r["fold_correct"])
        pd.DataFrame(confusion_matrix(df.emotion,table[n],labels=labels),index=labels,columns=labels).to_csv(out/f"confusion_{n}.csv")
    np.testing.assert_array_equal(prior.prediction,table.prior)
    table.to_csv(out/"predictions.csv",index=False)
    np.savez(out/"probabilities.npz",**probs)
    (out/"metrics.json").write_text(json.dumps(reports,indent=2))
    cfg = dict(previous=PRIOR.name,classes=labels,files=audit["files"],groups=GROUPS,hubert_grid=SETTINGS,
               features={k:digest((CLEAN/k).read_bytes()) for k in ["hubert.npz","wav11.npz"]},
               versions={p:version(p) for p in ["numpy","torch","transformers","scikit-learn"]})
    (out/"config.json").write_text(json.dumps(cfg,indent=2))


if __name__=="__main__":
    with threadpool_limits(2):
        main(Path(sys.argv[1]))
