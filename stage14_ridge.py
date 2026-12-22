"""Nested LOSO kernel ridge. One prediction requires a single utterance."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.metrics import confusion_matrix, f1_score
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from stage14 import read, LABELS, load_data, splits, schedule, PRIOR

# Mean only or concatenation of mean and standard deviation.
PARAMS = [(dim, gamma, lam) for dim in (768,1536)
          for gamma,lam in ((.25,.25),(1.,.05),(.5,.1),(.1,.5))]


def gram(x, ref, gamma):
    return np.exp(-gamma*np.maximum(1-x@ref.T,0))


def train(k, y, lam, balance="none", groups=None):
    regularized=k.copy()
    labels={"none":np.zeros_like(y),"class":y,"speaker":groups,
            "both":4*groups+y if groups is not None else None}[balance]
    _,inverse,counts=np.unique(labels,return_inverse=True,return_counts=True)
    regularized.flat[::len(y)+1]+=lam*counts[inverse]*len(counts)/len(y)
    return solve(regularized,np.eye(4)[y]-.25,assume_a="pos",check_finite=False)


def ranking(y, p):
    truth=np.eye(4)[y]
    ranking=[]
    for i,z in enumerate(p):
        ranking.append((int((z.argmax(1)==y).sum()),-float(((z-truth)**2).mean()),i))
    return sorted(ranking,reverse=True)


def representation(x,mode):
    if mode=="raw":
        return x
    if mode=="power":
        return np.sign(x)*np.sqrt(np.abs(x))
    if mode=="split":
        return np.column_stack([normalize(x[:,:768]),normalize(x[:,768:])])
    if mode=="center":
        return x-x.mean(1,keepdims=True)
    raise ValueError(mode)


def run(out,names,mode="raw",balance="none"):
    df=load_data()[0]
    x=np.mean([read(n,df) for n in names],axis=0).astype(float)
    x=representation(x,mode)
    y=df.label.values
    groups=df.speaker_fold.values
    speakers=df.speaker.values
    jobs=list(schedule(df))
    outer=list(splits(df,"speaker"))
    valid=np.full((6,len(PARAMS),len(y),4),np.nan)
    scores=np.full((len(PARAMS),len(y),4),np.nan)
    for i,(dim,gamma,lam) in enumerate(PARAMS):
        u=normalize(x[:,:dim])
        k=gram(u,u,gamma)
        for tag,a,b in jobs:
            p=k[np.ix_(b,a)]@train(k[np.ix_(a,a)],y[a],lam,balance,groups[a])+.25
            if "_" not in tag:
                scores[i,b]=p
            else:
                for t,_,h in outer:
                    person=speakers[h[0]]
                    if person in tag.split("_"):
                        take=speakers[b]!=person
                        valid[t-1,i,b[take]]=p[take]
    pred=df[["name","speaker","speaker_fold","emotion"]].copy()
    selected=np.full((len(df),4),np.nan)
    choices={}
    # Full-data deployment selection uses all speaker-held-out scores, never for LOSO.
    for tag,a,b in [*outer,("full",np.arange(len(df)),None)]:
        if b is not None:
            v=valid[tag-1]
            if np.isfinite(v[:,b]).any() or not np.isfinite(v[:,a]).all():
                raise ValueError(tag)
            p=v[:,a]
        else:
            p=scores
        ranking_list=ranking(y[a],p)
        i=ranking_list[0][2]
        choices[tag]=dict(index=i,inner=ranking_list,train=len(a))
        if b is not None:
            selected[b]=scores[i,b]
    if not np.isfinite(selected).all():
        raise ValueError("Missing scores")
    prior=pd.read_csv(PRIOR/"predictions.csv")
    np.testing.assert_array_equal(prior.name,df.name)
    pred["prior"]=prior.center
    report={}
    for name,z in [("selected",selected),("mean",scores.mean(0)),*enumerate(scores)]:
        labels=z.argmax(1)
        pred[str(name)]=np.array(LABELS)[labels]
        report[name]=dict(correct=int((labels==y).sum()),accuracy=float((labels==y).mean()),
            macro_f1=float(f1_score(y,labels,average="macro")),cm=confusion_matrix(y,labels).tolist())
    out.mkdir(parents=True)
    (out/"report.json").write_text(json.dumps(dict(balance=balance,mode=mode,views=names,grid=PARAMS,choices=choices,metrics=report),indent=2))
    pred.to_csv(out/"predictions.csv",index=False)
    np.savez(out/"scores.npz",scores=scores,selected=selected)
    print(names,{key:item["correct"] for key,item in report.items()},flush=True)
    dim,gamma,lam=PARAMS[choices["full"]["index"]]
    ref=normalize(x[:,:dim])
    np.savez(out/"full.npz",names=names,mode=mode,labels=LABELS,ref=ref,gamma=gamma,
             alpha=train(gram(ref,ref,gamma),y,lam,balance,groups))


if __name__=="__main__":
    with threadpool_limits(2):
        args=sys.argv[2:]
        mode=args.pop(0)[2:] if args[0].startswith("--") else "raw"
        balance=args.pop(0)[2:] if args[0].startswith("--") else "none"
        run(Path(sys.argv[1]),args,mode,balance)
