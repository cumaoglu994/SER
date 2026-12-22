"""Evaluate fixed and inner-selected Base/HuBERT fusion, with isolated deployment refits."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from stage14 import read, LABELS, CLEAN, PRIOR, load_data, splits, schedule
from stage14_ridge import representation, gram, train, ranking

WEIGHTS=[0.,.1,.2,.3,.4,.5]
FIXED=WEIGHTS.index(.3)
GAMMA=.25
RIDGE=.25


def combine(base,hubert,weight):
    b=normalize(representation(base.astype(float),"center"))
    h=np.column_stack([normalize(x.astype(float)) for x in hubert.transpose(1,0,2)])
    return np.column_stack([np.sqrt(1-weight)*b,np.sqrt(weight/hubert.shape[1])*h])


def inputs(df,names):
    base=np.mean([read(name,df) for name in names],axis=0)
    with np.load(CLEAN/"hubert.npz") as f:
        np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
        np.testing.assert_array_equal(f["layers"],[2,4,6,9,12])
        return base,f["X"]


def run(out,names):
    df=load_data()[0]
    y=df.label.values
    base,hubert=inputs(df,names)
    folds=list(splits(df,"speaker"))
    jobs=list(schedule(df))
    scores=np.full((len(WEIGHTS),len(y),4),np.nan)
    valid=np.full((len(folds),*scores.shape),np.nan)
    for i,w in enumerate(WEIGHTS):
        x=combine(base,hubert,w)
        k=gram(x,x,GAMMA)
        for tag,a,b in jobs:
            z=k[np.ix_(b,a)]@train(k[np.ix_(a,a)],y[a],RIDGE)+.25
            if "_" not in tag:
                scores[i,b]=z
                continue
            for t,_,h in folds:
                if df.speaker.iloc[h[0]] in tag.split("_"):
                    take=df.speaker_fold.values[b]!=t
                    valid[t-1,i,b[take]]=z[take]
    selected=np.full((len(df),4),np.nan)
    choices={}
    for t,a,b in folds:
        v=valid[t-1]
        if np.isfinite(v[:,b]).any() or not np.isfinite(v[:,a]).all():
            raise ValueError("Inner validation indices")
        ranks=ranking(y[a],v[:,a])
        best=ranks[0][2]
        choices[t]=dict(weight=WEIGHTS[best],ranking=ranks,n=len(a))
        selected[b]=scores[best,b]
    if not np.isfinite(scores).all() or not np.isfinite(selected).all():
        raise ValueError("Missing predictions")
    out.mkdir(parents=True)
    pred=df[["name","speaker","speaker_fold","emotion"]].copy()
    prior=pd.read_csv(PRIOR/"predictions.csv")
    np.testing.assert_array_equal(pred.name,prior.name)
    pred["prior"]=prior.center
    old=(pred.prior==pred.emotion).to_numpy()
    results={}
    for name,z in [("nested",selected),("fixed",scores[FIXED]),*zip(map(str,WEIGHTS),scores)]:
        labels=z.argmax(1)
        pred[name]=np.array(LABELS)[labels]
        good=labels==y
        results[name]=dict(correct=int(good.sum()),accuracy=float(good.mean()),
            macro_f1=float(f1_score(y,labels,average="macro")),uar=float(balanced_accuracy_score(y,labels)),
            corrected=int((~old & good).sum()),regressed=int((old & ~good).sum()),
            speaker_mean=float(np.mean([good[b].mean() for _,_,b in folds])),
            speakers=[dict(speaker=df.speaker.iloc[b[0]],n=len(b),correct=int(good[b].sum()),
                      accuracy=float(good[b].mean())) for _,_,b in folds],
            cm=confusion_matrix(y,labels).tolist())
    pred.to_csv(out/"predictions.csv",index=False)
    np.savez(out/"scores.npz",fixed=scores[FIXED],nested=selected,grid=scores)
    deploy=WEIGHTS[ranking(y,scores)[0][2]]
    report=dict(views=names,labels=LABELS,weights=WEIGHTS,choices=choices,deploy=deploy,
                gamma=GAMMA,ridge=RIDGE,metrics=results)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print({k:v["correct"] for k,v in results.items()},[v["weight"] for v in choices.values()],flush=True)
    # Keep the original feature arrays only once, regardless of deployment choice.
    np.savez(out/"features.npz",base=base,hubert=hubert,ids=df.pcm_hash.to_numpy(str))
    for name,w in [("fixed",WEIGHTS[FIXED]),("nested",deploy)]:
        x=combine(base,hubert,w)
        np.savez(out/(name+".npz"),weight=w,alpha=train(gram(x,x,GAMMA),y,RIDGE),
                 gamma=GAMMA,names=names,labels=LABELS)


if __name__=="__main__":
    with threadpool_limits(2):
        run(Path(sys.argv[1]),sys.argv[2:] or ["clean","pad"])
