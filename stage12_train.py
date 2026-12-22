"""Stage 10 hybrid backbone with angular margin, class centers and focal loss."""
from pathlib import Path
import sys
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from stage10_hybrid import Hybrid,base_features,inputs,transform,stats,contrast,SEEDS
from loso_train import schedule

# angular margin (radians), center weight, focal gamma, learning rate
GRID={
    "baseline": (0.,0.,0.,.0015),
    "arc1": (.12,0.,0.,.0015), "arc2": (.32,0.,0.,.001),
    "center1": (0.,.05,0.,.0015), "center2": (0.,.25,0.,.001),
    "focal1": (0.,0.,1.,.0015), "focal2": (0.,0.,2.,.001),
    "joint1": (.12,.05,1.,.0015), "joint2": (.25,.15,2.,.001),
}
EPOCHS=16
SCALE=16.


class Net(Hybrid):
    def __init__(self,arc):
        super().__init__()
        self.arc=arc

    def forward(self,x,x2,h,b):
        w=self.time(x,True)
        mu=(w*x).sum(1)
        sd=((w*x2).sum(1)-mu.square()).clamp_min(1e-6).sqrt()
        f=self.base(b)+.25*self.large(torch.cat([mu,sd],1))+.10*self.hub((self.layers(h,True)*h).sum(1))
        if self.arc:
            logits=SCALE*F.linear(F.normalize(self.head[0](f)),F.normalize(self.head[1].weight))
        else:
            logits=self.head(f)
        return logits,f,self.proj(f)


def arcface(logits,y,margin):
    cos=(logits.gather(1,y[:,None])/SCALE).clamp(-1+1e-6,1-1e-6)
    phi=cos*math.cos(margin)-(1-cos.square()).sqrt()*math.sin(margin)
    phi=torch.where(cos>math.cos(math.pi-margin),phi,cos-margin*math.sin(margin))
    return logits.scatter(1,y[:,None],SCALE*phi)


def focal(logits,y,gamma):
    ce=F.cross_entropy(logits,y,reduction="none")
    return ((1-torch.exp(-ce)).pow(gamma)*ce).mean()


def center_loss(f,y,centers):
    return .5*(f-centers[y]).square().mean()


@torch.no_grad()
def update_centers(centers,f,y):
    n=torch.bincount(y,minlength=4)[:,None]
    total=torch.zeros_like(centers).index_add_(0,y,f.detach())
    centers.add_(.5*(total-centers*n)/(1+n))


def dataset():
    df,e,h=inputs()
    return df,(e,h,base_features(df)),torch.tensor(df.label.values),torch.tensor(df.speaker_fold.values)


def prep(data,a):
    e,h,b=(v[a] for v in data)
    sd,mu=torch.std_mean(b,dim=0,correction=0)
    params=(stats(e,h),mu,sd.clamp_min(1e-5))
    return transform(e,h,b,params),params


def fit(x,y,g,key,seed):
    margin,beta,gamma,lr=GRID[key]
    torch.manual_seed(seed)
    model=Net(bool(margin))
    centers=torch.zeros(4,128)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.03)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.0001)
    for _ in range(EPOCHS):
        for ids in torch.randperm(len(y)).split(128):
            target=y[ids]
            logits,f,z=model(*(v[ids] for v in x))
            if margin:
                logits=arcface(logits,target,margin)
            if gamma:
                loss=focal(logits,target,gamma)
            else:
                loss=F.cross_entropy(logits,target,label_smoothing=0 if margin else .05)
            loss=loss+.15*contrast(z,target,g[ids])
            if beta:
                loss=loss+beta*center_loss(f,target,centers)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if beta:
                update_centers(centers,f,target)
        sched.step()
    return model.eval()


@torch.no_grad()
def predict(model,x):
    return model(*x)[0].softmax(1).numpy()


def inner(out,worker,workers):
    df,data,y,g=dataset()
    jobs=[row for row in schedule(df) if "_" in row[0]]
    for tag,a,b in jobs[worker::workers]:
        train,params=prep(data,a)
        valid=transform(*(v[b] for v in data),params)
        result={}
        for key in GRID:
            model=fit(train,y[a],g[a],key,SEEDS[0])
            result[key]=predict(model,valid)
            np.testing.assert_allclose(result[key].sum(1),1,atol=1e-6)
        np.savez(out/f"inner_{tag}.npz",train=a,held=b,**result)
        print(tag,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    inner(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
