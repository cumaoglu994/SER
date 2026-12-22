"""Separate loss selection for every outer speaker, then refit on that speaker's complement."""
import sys
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report,confusion_matrix
from stage12_train import GRID,SEEDS,fit,predict,prep,transform,dataset,Net
from stage10 import BASE,LABELS,splits

PRIOR=BASE/"runs/20261222-195103-stage10"
FAMILIES=["arc","center","focal","joint"]


def select(out,groups,y,excluded):
    people=[s for s in np.unique(groups) if s!=excluded]
    truth=[]
    scores={key:[] for key in GRID}
    # For deployment only, pool all four-speaker training runs.
    for i,g in enumerate(people):
        others=[excluded] if excluded else people[i+1:]
        for other in others:
            tag="_".join(sorted([g,other]))
            with np.load(out/f"inner_{tag}.npz") as f:
                mask=np.isin(groups,[g,other])
                np.testing.assert_array_equal(f["train"],np.flatnonzero(~mask))
                ids=np.flatnonzero(mask)
                np.testing.assert_array_equal(f["held"],ids)
                take=groups[ids]==g if excluded else np.ones(len(ids),dtype=bool)
                truth.extend(ids[take])
                for key in GRID:
                    scores[key].append(f[key][take])
    truth=np.array(truth)
    if excluded:
        np.testing.assert_array_equal(np.sort(truth),np.flatnonzero(groups!=excluded))
    yv=y[truth]
    trials=[]
    for key in GRID:
        p=np.concatenate(scores[key])
        trials.append(dict(candidate=key,correct=int((p.argmax(1)==yv).sum()),n=len(yv),
                           nll=float(-np.log(p[np.arange(len(yv)),yv].clip(1e-9)).mean())))
    ranked=sorted(trials,key=lambda r:(-r["correct"],r["nll"]))
    keys=[r["candidate"] for r in ranked]
    selected={fam:next(k for k in keys if k.startswith(fam)) for fam in FAMILIES}
    selected["selected"]=keys[0]
    selected["new_best"]=next(k for k in keys if k!="baseline")
    return selected,trials


def outer(out,worker,workers):
    df,data,y,g=dataset()
    groups=df.speaker.values
    old=np.load(PRIOR/"hybrid.npy")
    for tag,a,b in [*splits(df,"speaker"),("full",np.arange(len(df)),None)][worker::workers]:
        person=groups[b[0]] if b is not None else None
        chosen,trials=select(out,groups,y.numpy(),person)
        print(tag,chosen,flush=True)
        pd.DataFrame(trials).to_csv(out/f"search_{tag}.csv",index=False)
        (out/f"choice_{tag}.json").write_text(json.dumps(chosen,indent=2))
        train,params=prep(data,a)
        test=transform(*(v[b] for v in data),params) if b is not None else None
        scores={}
        if b is not None:
            with torch.no_grad():
                baseline=torch.load(PRIOR/f"hybrid_{tag}.pt",map_location="cpu",weights_only=True)
                np.testing.assert_array_equal(a,baseline["train"])
            scores["baseline"]=old[:,b]
        for fam in FAMILIES:
            key=chosen[fam]
            states=[]
            pred=[]
            for seed in SEEDS:
                model=fit(train,y[a],g[a],key,seed)
                states.append(model.state_dict())
                if b is not None:
                    pred.append(predict(model,test))
            torch.save(dict(key=key,config=GRID[key],states=states,stats=params,labels=LABELS,
                        train=a.tolist()),out/f"{fam}_{tag}.pt")
            if b is not None:
                scores[key]=np.stack(pred)
        if b is not None:
            np.savez(out/f"outer_{tag}.npz",test=b,**scores)
        print("done",tag,flush=True)


def evaluate(out):
    df,_,y,_=dataset()
    table=df[["name","speaker","speaker_fold","emotion"]].copy()
    old=pd.read_csv(PRIOR/"predictions.csv")
    np.testing.assert_array_equal(df.name,old.name)
    modes=["baseline",*FAMILIES,"selected","new_best","ensemble"]
    probs={k:np.full((3,len(df),4),np.nan) for k in modes}
    choices={}
    for tag,a,b in splits(df,"speaker"):
        chosen=json.loads((out/f"choice_{tag}.json").read_text())
        choices[tag]=chosen
        with np.load(out/f"outer_{tag}.npz") as p:
            np.testing.assert_array_equal(p["test"],b)
            for key in modes:
                if key=="ensemble":
                    probs[key][:,b]=np.mean([p[chosen[f]] for f in FAMILIES],axis=0)
                else:
                    probs[key][:,b]=p[chosen.get(key,key)]
    speakers=pd.DataFrame({"n":df.groupby("speaker").size()})
    metrics={}
    for key,p in probs.items():
        np.testing.assert_allclose(p.sum(2),1,atol=1e-6)
        table[key]=np.array(LABELS)[p.mean(0).argmax(1)]
        r=classification_report(df.emotion,table[key],labels=LABELS,output_dict=True,zero_division=0)
        speakers[key]=(df.emotion==table[key]).groupby(df.speaker).sum()
        r["speaker_mean"]=(speakers[key]/speakers.n).mean()
        r["per_seed"]=(p.argmax(2)==y.numpy()).mean(1).tolist()
        print(key,speakers[key].sum(),r["accuracy"],r["macro avg"]["f1-score"])
        metrics[key]=r
        pd.DataFrame(confusion_matrix(df.emotion,table[key],labels=LABELS),index=LABELS,columns=LABELS).to_csv(out/f"cm_{key}.csv")
    np.testing.assert_array_equal(table.baseline,old.hybrid)
    print(speakers.to_string())
    table.to_csv(out/"predictions.csv",index=False)
    speakers.to_csv(out/"speakers.csv")
    np.savez(out/"probabilities.npz",**probs)
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    (out/"config.json").write_text(json.dumps(dict(grid=GRID,seeds=SEEDS,inner_seed=42,
        outer_choices=choices,prior=PRIOR.name),indent=2))


if __name__=="__main__":
    torch.set_num_threads(2)
    if len(sys.argv)==2:
        evaluate(Path(sys.argv[1]))
    else:
        outer(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
