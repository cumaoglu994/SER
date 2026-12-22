"""Train and choose utterance-level multi-view models using speaker-held-out validation."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.preprocessing import normalize
from sklearn.metrics import f1_score, confusion_matrix
from threadpoolctl import threadpool_limits

from egit import load_data, splits
from veri_hazirla import BASE,CLEAN,EMOTIONS
from loso_train import schedule

PRIOR = BASE/"runs/20261222-stage12"
LABELS = list(EMOTIONS)


def read(name,df):
    file = "emotion2vec" if name=="clean" else f"stage14_{name}"
    with np.load(CLEAN/(file+".npz")) as d:
        np.testing.assert_array_equal(d["ids"],df.pcm_hash.to_numpy(str))
        x=d["X"]
        if x.shape!=(len(df),1536) or not np.isfinite(x).all():
            raise ValueError(name)
        return x


def kernels(x):
    # Each vector is normalized independently, so no fit can see test statistics.
    for v in [x[:,:768],x]:
        u=normalize(v)
        yield np.maximum(1-u@u.T,0)


def fit_scores(df,x):
    y=df.label.to_numpy()
    jobs=list(schedule(df))
    scores={}
    for block,dist in zip(("mu","all"),kernels(x)):
        for gamma,ridge in [(1,.05),(4,.2),(.25,.25)]:
            k=np.exp(-dist.astype(float)*gamma)
            name=f"{block}_{gamma}"
            for tag,a,b in jobs:
                train=k[np.ix_(a,a)]
                train.flat[::len(a)+1]+=ridge
                alpha=solve(train,np.eye(4)[y[a]]-.25,assume_a="pos",check_finite=False)
                p=k[np.ix_(b,a)]@alpha
                scores.setdefault(tag,{})[name]=p
    return scores


def collect(df,results,tag,a,b):
    group=df.speaker.values
    outer=group[b[0]]
    y=df.label.values
    old=json.loads((PRIOR/f"choice_{tag}.json").read_text())["center"]
    valid={}
    for speaker in np.unique(group[a]):
        key="_".join(sorted([outer,speaker]))
        with np.load(PRIOR/f"inner_{key}.npz") as archive:
            idx=np.flatnonzero(np.isin(group,[outer,speaker]))
            np.testing.assert_array_equal(archive["held"],idx)
            np.testing.assert_array_equal(archive["train"],np.flatnonzero(~np.isin(group,[outer,speaker])))
            mask=group[idx]==speaker
            for name,p in {**results[key],"center":archive[old]}.items():
                valid.setdefault(name,np.full((len(df),4),np.nan))[idx[mask]]=p[mask]
    with np.load(PRIOR/f"outer_{tag}.npz") as archive:
        np.testing.assert_array_equal(archive["test"],b)
        test={**results[outer],"center":archive[old].mean(0)}
    candidates={}
    for name,p in valid.items():
        if not np.isfinite(p[a]).all() or np.isfinite(p[b]).any():
            raise ValueError(name)
        for w in ([0] if name=="center" else [.33,.67,1.]):
            q=(1-w)*valid["center"][a]+w*(p[a]+.25)
            candidates[(name,w)]=int((q.argmax(1)==y[a]).sum())
    name,w=max(candidates,key=candidates.get)
    test["selected"]=(1-w)*test["center"]+w*(test[name]+.25)
    return test,dict(name=name,weight=w,inner_correct=max(candidates.values()),n=len(a))


def evaluate(df,results,out):
    y=df.label.values
    pred=df[["name","speaker","speaker_fold","emotion"]].copy()
    scores={}
    choices={}
    for tag,a,b in splits(df,"speaker"):
        test,choices[tag]=collect(df,results,tag,a,b)
        for name,p in test.items():
            scores.setdefault(name,np.full((len(df),4),np.nan))[b]=p
    report={}
    for name,p in scores.items():
        if not np.isfinite(p).all():
            raise ValueError(name)
        z=p.argmax(1)
        pred[name]=np.array(LABELS)[z]
        report[name]=dict(correct=int((z==y).sum()),accuracy=float((z==y).mean()),
                          macro_f1=float(f1_score(y,z,average="macro")),cm=confusion_matrix(y,z).tolist())
    print(choices,{k:v["correct"] for k,v in report.items()},flush=True)
    out.mkdir(parents=True)
    pred.to_csv(out/"predictions.csv",index=False)
    np.savez(out/"scores.npz",**scores)
    (out/"report.json").write_text(json.dumps(dict(metrics=report,choices=choices),indent=2))


if __name__=="__main__":
    df=load_data()[0]
    names=sys.argv[2:]
    x=np.mean([read(n,df) for n in names],axis=0)
    with threadpool_limits(2):
        evaluate(df,fit_scores(df,x),Path(sys.argv[1]))
