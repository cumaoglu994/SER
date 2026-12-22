"""Non-negative per-class gated stacking with training-only normalization."""
import sys
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report,confusion_matrix
import json
from stage11 import BASE,LABELS,read,splits,check_data

LOSODIR=BASE/"runs/20261222-190907-loso"


def read_all(out,groups,excluded):
    idx,z=read(out,groups,excluded)
    name="_".join(sorted(excluded))
    with np.load(LOSODIR/f"acoustic_{name}.npz") as f:
        np.testing.assert_array_equal(f["test"],idx)
        np.testing.assert_array_equal(f["train"],np.flatnonzero(~np.isin(groups,excluded)))
        acoustic=f["z"]
    # Four groups: hybrid, fine-tuned, frozen Base experts, non-Base acoustic scores.
    return idx,np.column_stack([z[:,:4],z[:,24:28],z[:,4:24],acoustic]).reshape(len(idx),-1,4)


def center(x):
    t=torch.as_tensor(x,dtype=torch.float32)
    return t-t.mean(2,keepdim=True)


def combine(z,weights,bias):
    grouped=[g.mean(1) for g in torch.split(z,[1,1,5,18],dim=1)]
    return (torch.stack(grouped,1)*weights.softmax(0)).sum(1)*3+bias


def fit(x,y):
    a=center(x)
    sd=a.square().mean((0,2),keepdim=True).sqrt().clamp_min(1e-6)
    a=a/sd
    weights=torch.zeros(4,4,requires_grad=True)
    bias=torch.zeros(4,requires_grad=True)
    opt=torch.optim.Adam([weights,bias],lr=.04)
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(combine(a,weights,bias),torch.tensor(y))
        (loss+.002*weights.square().sum()+.01*bias.square().sum()).backward()
        opt.step()
    return sd,weights.detach(),bias.detach()


def main(out):
    df,_=check_data()
    y=df.label.values
    groups=df.speaker.values
    results=np.full(len(y),-1)
    for k,a,b in [*splits(df,"speaker"),("full",np.arange(len(df)),None)]:
        exclude=[] if b is None else [groups[b[0]]]
        z=np.full((len(df),25,4),np.nan)
        for g in np.unique(groups[a]):
            idx,v=read_all(out,groups,exclude+[g])
            mask=groups[idx]==g
            z[idx[mask]]=v[mask]
        if not np.isfinite(z[a]).all() or (b is not None and np.isfinite(z[b]).any()):
            raise ValueError(k)
        sd,w,bias=fit(z[a],y[a])
        torch.save((sd,w,bias),out/f"weighted_{k}.pt")
        if b is not None:
            idx,v=read_all(out,groups,exclude)
            np.testing.assert_array_equal(idx,b)
            results[b]=combine(center(v)/sd,w,bias).argmax(1).numpy()
    if np.any(results<0):
        raise ValueError("Missing predictions")
    p=np.array(LABELS)[results]
    df[["name","speaker","emotion"]].assign(weighted=p).to_csv(out/"weighted.csv",index=False)
    r=classification_report(df.emotion,p,labels=LABELS,output_dict=True)
    (out/"weighted.json").write_text(json.dumps(r,indent=2))
    print(sum(y==results),r["accuracy"],r["macro avg"])
    print(confusion_matrix(df.emotion,p,labels=LABELS))


if __name__=="__main__":
    torch.set_num_threads(2)
    main(Path(sys.argv[1]))
