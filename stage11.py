"""Nested speaker-independent stacking. Each row in meta training excludes two speakers."""
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report,confusion_matrix
from egit import splits
from loso_train import check_data
from veri_hazirla import BASE,EMOTIONS,digest

LABELS=list(EMOTIONS)
PRIOR=BASE/"runs/20261222-195103-stage10"
VARIANTS=("stack","stack_frozen","stack_rbf","stack_small","small_frozen")


def columns(mode,x):
    # Hybrid 0:4, SVC/trees/three kernel models 4:24, tuned 24:28, frozen 28:32
    if mode=="stack_frozen":
        return np.column_stack([x[:,:24],x[:,28:]])
    if mode=="small_frozen":
        return np.column_stack([x[:,:4],x[:,28:]])
    if mode=="stack_small":
        return np.column_stack([x[:,:4],x[:,24:28]])
    return x[:,:28]


def read(out,groups,excluded):
    tag="_".join(sorted(excluded))
    b=np.flatnonzero(np.isin(groups,excluded))
    a=np.flatnonzero(~np.isin(groups,excluded))
    with np.load(out/f"hybrid_{tag}.npz") as h,np.load(out/f"expert_{tag}.npz") as e,np.load(out/f"tune_{tag}.npz") as t:
        for f in (h,e,t):
            np.testing.assert_array_equal(f["train"],a)
            np.testing.assert_array_equal(f["test"],b)
        z=np.column_stack([np.log(h["prob"].clip(1e-7,1)),e["z"],t["logits"],t["control"]])
    return b,z


def main(out):
    df,_=check_data()
    y=df.label.values
    groups=df.speaker.values
    zall=np.full((len(y),32),np.nan)
    results={k:np.full(len(y),-1) for k in VARIANTS}
    for k,a,b in [*splits(df,"speaker"),("full",np.arange(len(y)),None)]:
        excluded=[] if b is None else [groups[b[0]]]
        z=np.full_like(zall,np.nan)
        for other in sorted(set(groups[a])):
            ids,values=read(out,groups,excluded+[other])
            use=groups[ids]==other
            dst=ids[use]
            if np.isfinite(z[dst]).any() or not np.isin(dst,a).all():
                raise ValueError("Duplicate or outer test observation")
            z[dst]=values[use]
        if not np.isfinite(z[a]).all():
            raise ValueError("Missing meta features")
        if b is not None:
            ids,te=read(out,groups,excluded)
            np.testing.assert_array_equal(b,ids)
            if not np.isnan(z[b]).all() or not np.isnan(zall[b]).all():
                raise ValueError("Outer leakage")
            zall[b]=te
        else:
            np.testing.assert_array_equal(zall,z)
        models={}
        for mode in VARIANTS:
            clf=SVC(C=2,gamma="scale") if mode=="stack_rbf" else LogisticRegression(C=.03,max_iter=1500)
            models[mode]=make_pipeline(StandardScaler(),clf).fit(columns(mode,z[a]),y[a])
            if b is not None:
                results[mode][b]=models[mode].predict(columns(mode,te))
        joblib.dump(models,out/f"meta_{k}.joblib")
        np.savez(out/f"inner_{k}.npz",ids=a,z=z[a])
    for name,idx in [("hybrid",0),("svc",4),("trees",8),("tuned",24),("frozen",28)]:
        results[name]=zall[:,idx:idx+4].argmax(1)
    table=df[["name","speaker","speaker_fold","emotion"]].copy()
    prior=pd.read_csv(PRIOR/"predictions.csv")
    np.testing.assert_array_equal(prior.name,df.name)
    np.testing.assert_array_equal(prior.hybrid,np.array(LABELS)[results["hybrid"]])
    speakers=pd.DataFrame({"n":df.groupby("speaker").size()})
    metrics={}
    for name,p in results.items():
        if (p<0).any():
            raise ValueError(name)
        table[name]=np.array(LABELS)[p]
        speakers[name]=(df.emotion==table[name]).groupby(df.speaker).sum()
        r=classification_report(df.emotion,table[name],labels=LABELS,output_dict=True,zero_division=0)
        r["speaker_mean"]=(speakers[name]/speakers.n).mean()
        metrics[name]=r
        print(name,(p==y).sum(),r["accuracy"],r["macro avg"]["f1-score"])
        pd.DataFrame(confusion_matrix(df.emotion,table[name],labels=LABELS),index=LABELS,columns=LABELS).to_csv(out/f"cm_{name}.csv")
    print(speakers.to_string())
    speakers.to_csv(out/"speakers.csv")
    table.to_csv(out/"predictions.csv",index=False)
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    (out/"config.json").write_text(json.dumps(dict(prior=PRIOR.name,classes=LABELS,meta=list(VARIANTS),
        seed=42,epochs=8,rank=8,alpha=16,hashes={p.name:digest(p.read_bytes()) for p in BASE.glob("stage11*.py")}),indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
