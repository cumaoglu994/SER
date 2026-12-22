"""Retrain the hybrid with utterance-level view averaging."""
import sys
import json
import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import confusion_matrix,f1_score
from stage12_train import dataset,fit,predict,transform,prep,GRID,SEEDS
from stage14 import PRIOR,read,LABELS,splits


def run(out,names):
    df,(e,h,_),y,g=dataset()
    x=torch.from_numpy(np.mean([read(n,df) for n in names],axis=0))
    data=(e,h,x)
    out.mkdir(parents=True)
    scores=np.full((len(df),4),np.nan)
    for k,a,b in [*splits(df,"speaker"),("full",np.arange(len(df)),None)]:
        key=json.loads((PRIOR/f"choice_{k}.json").read_text())["center"]
        train,params=prep(data,a)
        states=[]
        ps=[]
        for seed in SEEDS:
            model=fit(train,y[a],g[a],key,seed)
            states.append(model.state_dict())
            if b is not None:
                ps.append(predict(model,transform(*(v[b] for v in data),params)))
        torch.save(dict(key=key,config=GRID[key],states=states,stats=params,labels=LABELS,
                        train=a.tolist(),views=names),out/f"multiview_{k}.pt")
        if b is not None:
            scores[b]=np.mean(ps,axis=0)
            print(k,int((scores[b].argmax(1)==y[b].numpy()).sum()),flush=True)
    np.testing.assert_allclose(scores.sum(1),1,atol=1e-6)
    z=scores.argmax(1)
    pred=df[["name","speaker","speaker_fold","emotion"]].copy()
    pred["predicted"]=np.array(LABELS)[z]
    pred[LABELS]=scores
    pred.to_csv(out/"predictions.csv",index=False)
    report=dict(views=names,correct=int((z==y.numpy()).sum()),accuracy=float((z==y.numpy()).mean()),
                macro_f1=float(f1_score(y,z,average="macro")),cm=confusion_matrix(y,z).tolist())
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    run(Path(sys.argv[1]),sys.argv[2:])
