"""Single-record LOSO. Trainable frame and layer attention, supervised contrastive loss."""
from datetime import datetime
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch import nn
from torch.nn import functional as F

from egit import splits
from stage6_hubert import inputs as hubert_inputs
from veri_hazirla import BASE,CLEAN,EMOTIONS,digest

SEEDS=(42,43,44)
LABELS=list(EMOTIONS)
EPOCHS=16
PREVIOUS=BASE/"runs/20261222-194545-dann-emotion2vec"
MODES=("fusion","no_contrast","no_attention","large_only")


def segments(x):
    # Average within eight successive segments, preserving each segment's second moment.
    v=torch.as_tensor(x,dtype=torch.float32).T
    return F.adaptive_avg_pool1d(torch.cat([v,v.square()],0),8).T


def inputs():
    df,h=hubert_inputs()
    with np.load(CLEAN/"large_frames.npz") as d:
        np.testing.assert_array_equal(d["ids"],df.pcm_hash.to_numpy(str))
        if d["lengths"].sum()!=len(d["X"]) or min(d["lengths"])<8:
            raise ValueError("Frame counts")
        seq=np.split(d["X"],d["lengths"].cumsum()[:-1])
        e=torch.stack([segments(x) for x in seq])
    return df,e,torch.from_numpy(h)


def stats(e,h):
    x,x2=e.chunk(2,dim=2)
    mu=x.mean((0,1))
    sd=(x2.mean((0,1))-mu.square()).clamp_min(1e-8).sqrt()
    hs,hm=torch.std_mean(h,dim=0,correction=0)
    return mu,sd,hm,hs.clamp_min(1e-5)


def scale(e,h,params):
    mu,sd,hm,hs=params
    x,x2=e.chunk(2,dim=2)
    z=((x-mu)/sd).clamp(-6,6)
    z2=((x2-x.square()).clamp_min(0)/sd.square()+z.square()).clamp_max(64)
    return z,z2,((h-hm)/hs).clamp(-5,5)


def supcon(embedding,y,tau=.12):
    z=F.normalize(embedding,dim=-1)
    sim=z@z.T/tau
    eye=torch.eye(len(y),dtype=torch.bool,device=y.device)
    positives=(y[:,None]==y[None,:]) & ~eye
    valid=positives.any(1)
    if not valid.any():
        return sim.sum()*0
    logp=F.log_softmax(sim.masked_fill(eye,-1e9),dim=1)
    return -((logp*positives).sum(1)/positives.sum(1).clamp_min(1))[valid].mean()


class Pool(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.score=nn.Sequential(nn.Linear(n,32),nn.Tanh(),nn.Linear(32,1,bias=False))
    def forward(self,x,enabled):
        if not enabled:
            return x.new_full((*x.shape[:2],1),1/x.shape[1])
        return self.score(x).softmax(dim=1)


class Fusion(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.time=Pool(1024)
        self.layers=Pool(1536)
        def branch(width):
            return nn.Sequential(nn.Dropout(.3),nn.Linear(width,128),nn.LayerNorm(128),nn.GELU())
        self.large=branch(2048)
        self.hubert=branch(1536)
        self.gate=nn.Linear(256,128)
        nn.init.constant_(self.gate.bias,-1.5)
        self.classifier=nn.Sequential(nn.Dropout(.2),nn.Linear(128,4))
        self.project=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,32))

    def forward(self,x,x2,h):
        use=self.mode!="no_attention"
        wt=self.time(x,use)
        mean=(wt*x).sum(1)
        std=((wt*x2).sum(1)-mean.square()).clamp_min(1e-6).sqrt()
        a=self.large(torch.cat([mean,std],1))
        b=self.hubert((self.layers(h,use)*h).sum(1))
        g=self.gate(torch.cat([a,b],1)).sigmoid()
        z=a if self.mode=="large_only" else a+g*b
        return self.classifier(z),self.project(z)


def fit(train,y,mode,seed):
    torch.manual_seed(seed)
    model=Fusion(mode)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.025)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.0001)
    alpha=0 if mode=="no_contrast" else .15
    for epoch in range(EPOCHS):
        for ids in torch.randperm(len(y)).split(128):
            logits,z=model(*(x[ids] for x in train))
            loss=F.cross_entropy(logits,y[ids],label_smoothing=.04)+alpha*supcon(z,y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        sched.step()
    return model.eval()


@torch.no_grad()
def predict(bundle,e,h):
    features=scale(e,h,bundle["stats"])
    model=Fusion(bundle["mode"]).eval()
    scores=[]
    for state in bundle["states"]:
        model.load_state_dict(state)
        scores.append(model(*features)[0].softmax(1))
    return torch.stack(scores)


def run(mode,out):
    df,e,h=inputs()
    y=torch.tensor(df.label.values,dtype=torch.long)
    prob=np.full((len(SEEDS),len(df),4),np.nan)
    for k,a,b in [*splits(df,"speaker"),("full",np.arange(len(df)),None)]:
        params=stats(e[a],h[a])
        train=scale(e[a],h[a],params)
        states=[fit(train,y[a],mode,seed).state_dict() for seed in SEEDS]
        bundle=dict(mode=mode,states=states,stats=params,train=a.tolist(),labels=LABELS)
        if b is not None:
            prob[:,b]=predict(bundle,e[b],h[b]).numpy()
        if mode=="fusion" or b is None:
            torch.save(bundle,out/f"{mode}_{k}.pt")
        print(mode,k,flush=True)
    np.testing.assert_allclose(prob.sum(2),1,atol=1e-6)
    np.save(out/f"{mode}.npy",prob)
    print(mode,(prob.mean(0).argmax(1)==y.numpy()).mean(),flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    out=BASE/"runs"/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-stage10")
    out.mkdir()
    print(out,flush=True)
    for mode in MODES:
        run(mode,out)
