"""Source-only DANN. No target audio, batch statistics or labels during fitting."""
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import classification_report, confusion_matrix
from egit import splits
from loso_train import check_data
from veri_hazirla import BASE, CLEAN, EMOTIONS, digest

SEEDS=(42,43,44)
EPOCHS=20
LABELS=list(EMOTIONS)
REFERENCE=BASE/"runs/20261222-194015-stage8/predictions.csv"


class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,lam):
        ctx.lam=lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx,grad):
        return -ctx.lam*grad,None


class DANN(nn.Module):
    def __init__(self,width,n_domains):
        super().__init__()
        self.encoder=nn.Sequential(nn.Dropout(.35),nn.Linear(width,128),nn.LayerNorm(128),
            nn.GELU(),nn.Dropout(.25),nn.Linear(128,64),nn.LayerNorm(64),nn.GELU())
        self.emotion=nn.Linear(64,4)
        self.domain=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,n_domains))

    def forward(self,x,lam=0.):
        h=self.encoder(x)
        return self.emotion(h),self.domain(Reverse.apply(h,lam))


def features(source):
    df,smile=check_data()
    if source=="acoustic":
        parts=[smile.astype("float32")]
        for file in ["wav_base","hubert"]:
            with np.load(CLEAN/(file+".npz")) as f:
                np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
                parts.append(f["X"].mean(1))
    else:
        with np.load(CLEAN/(source+".npz")) as f:
            np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
            parts=[f["X"]]
    x=torch.from_numpy(np.column_stack(parts)).float()
    if not torch.isfinite(x).all():
        raise ValueError(source)
    return df,x


def fit(x,y,g,seed,lam):
    torch.manual_seed(seed)
    sd,mu=torch.std_mean(x,dim=0,correction=0)
    sd=sd.clamp_min(1e-5)
    z=((x-mu)/sd).clamp(-5,5)
    net=DANN(z.size(1),int(g.max())+1)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.03)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=.0001)
    ce=nn.CrossEntropyLoss(label_smoothing=.05)
    sp=nn.CrossEntropyLoss(weight=torch.bincount(g).float().reciprocal())
    history=[]
    for epoch in range(EPOCHS):
        strength=lam*math.tanh(3*epoch/(EPOCHS-1))
        sums=torch.zeros(2)
        for idx in torch.randperm(len(z)).split(128):
            logits,dom=net(z[idx],strength)
            a,b=ce(logits,y[idx]),sp(dom,g[idx])
            opt.zero_grad(set_to_none=True)
            (a+b).backward()
            opt.step()
            sums+=torch.stack([a.detach(),b.detach()])*len(idx)
        scheduler.step()
        history.append((sums/len(z)).tolist())
    return dict(weights=net.state_dict(),mean=mu,sd=sd,seed=seed,domains=int(g.max())+1,history=history)


@torch.no_grad()
def predict(state,x):
    model=DANN(len(state["mean"]),state["domains"])
    model.load_state_dict(state["weights"])
    model.eval()
    return model(((x-state["mean"])/state["sd"]).clamp(-5,5))[0].softmax(1)


def main(source):
    df,x=features(source)
    out=BASE/"runs"/(datetime.now().strftime("%Y%m%d-%H%M%S")+f"-dann-{source}")
    out.mkdir()
    print(out,flush=True)
    old=pd.read_csv(REFERENCE)
    np.testing.assert_array_equal(old.name,df.name)
    np.testing.assert_array_equal(old.emotion,df.emotion)
    table=df[["name","emotion","speaker","speaker_fold"]].copy()
    table["stage8"]=old.projection
    variants={"control":0.,"dann":.3}
    probs={k:np.full((len(SEEDS),len(df),4),np.nan) for k in variants}
    y=torch.tensor(df.label.values,dtype=torch.long)
    for tag,a,b in [*splits(df,"speaker"),("full",np.arange(len(df)),None)]:
        people,domains=np.unique(df.speaker.values[a],return_inverse=True)
        g=torch.tensor(domains,dtype=torch.long)
        for key,strength in variants.items():
            if tag=="full" and key=="control":
                continue
            states=[]
            for i,seed in enumerate(SEEDS):
                state=fit(x[a],y[a],g,seed,strength)
                if b is not None:
                    probs[key][i,b]=predict(state,x[b]).numpy()
                if key=="dann":
                    states.append(state)
            if states:
                torch.save(dict(states=states,source=source,labels=LABELS,train=a.tolist(),
                                speakers=people.tolist()),out/f"model_{tag}.pt")
            print(tag,key,flush=True)
    for k,p in probs.items():
        np.testing.assert_allclose(p.sum(2),1,atol=1e-6)
        table[k]=np.array(LABELS)[p.mean(0).argmax(1)]
    report={}
    speakers=pd.DataFrame({"n":df.groupby("speaker").size()})
    for k in ["stage8",*variants]:
        r=classification_report(df.emotion,table[k],labels=LABELS,output_dict=True)
        speakers[k]=(df.emotion==table[k]).groupby(df.speaker).sum()
        r["speaker_mean"]=(speakers[k]/speakers.n).mean()
        if k in probs:
            r["seed_accuracy"]=(probs[k].argmax(2)==df.label.values).mean(1).tolist()
        report[k]=r
        print(k,speakers[k].sum(),r["accuracy"],r["macro avg"],flush=True)
        pd.DataFrame(confusion_matrix(df.emotion,table[k],labels=LABELS),index=LABELS,
                     columns=LABELS).to_csv(out/f"confusion_{k}.csv")
    print(speakers)
    table.to_csv(out/"predictions.csv",index=False)
    speakers.to_csv(out/"speakers.csv")
    np.savez(out/"probabilities.npz",**probs)
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    (out/"config.json").write_text(json.dumps(dict(source=source,epochs=EPOCHS,seeds=SEEDS,
        max_lambda=variants,torch=torch.__version__,feature_hash=digest(x.numpy().tobytes())),indent=2))


if __name__=="__main__":
    torch.set_num_threads(3)
    main(sys.argv[1] if len(sys.argv)>1 else "acoustic")
