"""Additional exploratory Base + Large + HuBERT, cross-speaker supervised contrast."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from stage10 import Pool,stats,scale,inputs,splits,SEEDS,LABELS,CLEAN


def base_features(df):
    with np.load(CLEAN/"emotion2vec.npz") as f:
        np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
        return torch.from_numpy(f["X"]).float()


class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=Pool(1024)
        self.layers=Pool(1536)
        def branch(n):
            return nn.Sequential(nn.Dropout(.35),nn.Linear(n,128),nn.LayerNorm(128),nn.GELU())
        self.base=branch(1536)
        self.large=branch(2048)
        self.hub=branch(1536)
        self.head=nn.Sequential(nn.Dropout(.2),nn.Linear(128,4))
        self.proj=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Linear(64,32))

    def forward(self,x,x2,h,b):
        w=self.time(x,True)
        mu=(w*x).sum(1)
        sd=((w*x2).sum(1)-mu.square()).clamp_min(1e-6).sqrt()
        feature=self.base(b)+.25*self.large(torch.cat([mu,sd],1))+.10*self.hub((self.layers(h,True)*h).sum(1))
        return self.head(feature),self.proj(feature)


def contrast(z,y,g):
    z=F.normalize(z,dim=-1)
    sim=z@z.T/.15
    cross=g[:,None]!=g[None,:]
    pos=cross & (y[:,None]==y[None,:])
    keep=pos.any(1)
    if not keep.any():
        return sim.sum()*0
    logp=F.log_softmax(sim.masked_fill(~cross,-1e9),dim=1)
    return -((logp*pos).sum(1)/pos.sum(1).clamp_min(1))[keep].mean()


def transform(e,h,b,params):
    st,mu,sd=params
    return (*scale(e,h,st),((b-mu)/sd).clamp(-5,5))


def fit(x,y,g,seed):
    torch.manual_seed(seed)
    model=Hybrid()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.03)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,16,eta_min=.0001)
    for _ in range(16):
        for ids in torch.randperm(len(y)).split(128):
            logits,z=model(*(v[ids] for v in x))
            loss=F.cross_entropy(logits,y[ids],label_smoothing=.05)+.15*contrast(z,y[ids],g[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return model.state_dict()


@torch.no_grad()
def predict_hybrid(bundle,e,h,b):
    x=transform(e,h,b,bundle["stats"])
    model=Hybrid().eval()
    p=[]
    for state in bundle["states"]:
        model.load_state_dict(state)
        p.append(model(*x)[0].softmax(1))
    return torch.stack(p)


def main(out):
    df,e,h=inputs()
    base=base_features(df)
    y=torch.tensor(df.label.values,dtype=torch.long)
    g=torch.tensor(df.speaker_fold.values)
    prob=np.full((3,len(df),4),np.nan)
    for k,a,b in [*splits(df,"speaker"),("full",np.arange(len(df)),None)]:
        sd,mu=torch.std_mean(base[a],dim=0,correction=0)
        params=(stats(e[a],h[a]),mu,sd.clamp_min(1e-5))
        x=transform(e[a],h[a],base[a],params)
        states=[fit(x,y[a],g[a],seed) for seed in SEEDS]
        bundle=dict(labels=LABELS,mode="hybrid",states=states,stats=params,train=a.tolist())
        torch.save(bundle,out/f"hybrid_{k}.pt")
        if b is not None:
            prob[:,b]=predict_hybrid(bundle,e[b],h[b],base[b]).numpy()
        print(k,flush=True)
    np.testing.assert_allclose(prob.sum(2),1,atol=1e-6)
    np.save(out/"hybrid.npy",prob)
    print((prob.mean(0).argmax(1)==y.numpy()).mean())


if __name__=="__main__":
    torch.set_num_threads(3)
    main(Path(sys.argv[1]))
