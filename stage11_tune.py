"""Train the Base final LayerNorm + LoRA on the last FC2, using frozen prefix caches."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from egit import load_data
from loso_train import schedule
from veri_hazirla import CLEAN,SEED

RANK,ALPHA,EPOCHS=8,16,8


class BaseTail(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.Linear(3072,RANK,bias=False)
        self.b=nn.Linear(RANK,768,bias=False)
        nn.init.zeros_(self.b.weight)
        self.norm=nn.LayerNorm(768,eps=1e-5)
        self.head=nn.Sequential(nn.Dropout(.35),nn.Linear(1536,96),nn.LayerNorm(96),nn.GELU(),
                                nn.Dropout(.2),nn.Linear(96,4))

    def pool(self,act,res,lengths,adapt=True):
        if adapt:
            res=res+(ALPHA/RANK)*self.b(self.a(act))
        h=self.norm(res)
        mean=torch.segment_reduce(h,"mean",lengths=lengths)
        second=torch.segment_reduce(h.square(),"mean",lengths=lengths)
        return torch.cat([mean,(second-mean.square()).clamp_min(1e-10).sqrt()],1)

    def forward(self,act,res,lengths,mu,sd):
        return self.head(((self.pool(act,res,lengths)-mu)/sd).clamp(-5,5))


def inputs():
    df=load_data()[0]
    with np.load(CLEAN/"base_ffn.npz") as f:
        np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
        data={k:torch.from_numpy(f[k]) for k in ["act","residual","lengths","stats","blocks.7.norm2.weight","blocks.7.norm2.bias"]}
    data["offsets"]=np.r_[0,np.cumsum(data["lengths"].numpy())]
    return df,data


def batch(data,ids):
    offsets=data["offsets"]
    idx=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in ids])
    return data["act"][idx],data["residual"][idx],data["lengths"][ids]


def init(data):
    torch.manual_seed(SEED)
    net=BaseTail()
    with torch.no_grad():
        for key in ["weight","bias"]:
            getattr(net.norm,key).copy_(data["blocks.7.norm2."+key])
    return net


def fit(data,a,b,y):
    net=init(data)
    frozen=data["stats"][:,2]
    sd,mu=torch.std_mean(frozen[a],0,correction=0)
    sd=sd.clamp_min(1e-5)
    import copy
    control=copy.deepcopy(net.head)
    x=((frozen-mu)/sd).clamp(-5,5)
    opt=torch.optim.AdamW([dict(params=net.a.parameters(),lr=.0005),
                           dict(params=net.b.parameters(),lr=.0005),
                           dict(params=net.norm.parameters(),lr=.0001),
                           dict(params=net.head.parameters(),lr=.0015),
                           dict(params=control.parameters(),lr=.0015)],weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00005)
    loss=nn.CrossEntropyLoss(label_smoothing=.04)
    history=[]
    for epoch in range(EPOCHS):
        total=0.
        for ids in np.array_split(np.random.default_rng(SEED+epoch).permutation(a),int(np.ceil(len(a)/96))):
            opt.zero_grad(set_to_none=True)
            rng=torch.get_rng_state()
            l=loss(net(*batch(data,ids),mu,sd),y[ids])
            torch.set_rng_state(rng)
            c=loss(control(x[ids]),y[ids])
            (l+c).backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            total+=l.item()*len(ids)
        history.append(total/len(a))
        scheduler.step()
    net.eval()
    control.eval()
    state=dict(weights=net.state_dict(),mu=mu,sd=sd,train=a.tolist(),history=history,
               rank=RANK,alpha=ALPHA,control=control.state_dict())
    if not len(b):
        return state,None,None
    with torch.no_grad():
        logits=torch.cat([net(*batch(data,b[i:i+64]),mu,sd) for i in range(0,len(b),64)])
        return state,logits.numpy(),control(x[b]).numpy()


def main(out):
    df,data=inputs()
    y=torch.tensor(df.label.values,dtype=torch.long)
    with torch.no_grad():
        rec=init(data).pool(*batch(data,np.arange(32)))
        print("initial error",float((rec-data["stats"][:32,2]).abs().max()))
        torch.testing.assert_close(rec,data["stats"][:32,2],atol=1e-4,rtol=1e-4)
    for tag,a,b in [*schedule(df),("full",np.arange(len(df)),np.array([],dtype=int))]:
        state,logits,control=fit(data,a,b,y)
        if "_" not in tag:
            torch.save(state,out/f"base_{tag}.pt")
        if len(b):
            np.savez(out/f"tune_{tag}.npz",train=a,test=b,logits=logits,control=control)
        print(tag,state["history"][-1],flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    main(Path(sys.argv[1]))
