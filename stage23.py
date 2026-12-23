"""Nested speaker-disjoint experiments on TurEV-DB. No speaker enrollment."""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from stage22 import BASE, CACHE as PREV, CLEAN, REF, LABELS, manifest, folds, result

CACHE = BASE/'runs/stage23'
DEST = BASE/'tez_asama23'
SEEDS = (23, 73)
EPOCHS = 14
METHODS = ('equal','attention','contrast','moe','frozen','lora','combined')
BRANCHES = ['Base','Large','HuBERT','WavLM','XLS-R']


def inputs(d):
    with np.load(REF/'features.npz') as f:
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
        base,hub = f['base'],f['hubert']
    with np.load(CLEAN/'large_frames.npz') as f:
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
        parts = np.split(f['X'],np.cumsum(f['lengths'])[:-1])
        large = np.stack([np.r_[x.mean(0),x.std(0)] for x in parts])
    with np.load(PREV/'large_original.npz') as f:
        np.testing.assert_array_equal(f['ids'],d.source_hash)
        large = .5*(large+f['X'])
    def pooled(x):
        return F.normalize(torch.from_numpy(x).float(),dim=-1).mean(1)
    features = [torch.from_numpy(base).float(),torch.from_numpy(large).float(),pooled(hub)]
    for name in ('wavlm','xlsr'):
        with np.load(PREV/(name+'.npz')) as f:
            np.testing.assert_array_equal(f['ids'],d.pcm_hash)
            features.append(pooled(f['X']))
    return features


def adaptation(d):
    features = []
    for name in ('wavlm','xlsr'):
        with np.load(CACHE/(name+'.npz')) as f:
            np.testing.assert_array_equal(f['ids'],d.pcm_hash)
            assert max(f['errors'])<.001
            features += [torch.from_numpy(f[k]) for k in ('x','z')]
    return features


def normalize(features,idx):
    # The four FFN tensors retain a single scale per tensor, preserving
    # equivalence to a low-rank change in the frozen projection.
    out = []
    for j,x in enumerate(features):
        centered = x-x[idx].mean(0)
        if j<5:
            scaled = centered/centered[idx].std(0,correction=0).clamp_min(1e-7)
            out.append(scaled.clamp(-5,5))
        else:
            out.append(centered/centered[idx].square().mean().sqrt().clamp_min(1e-7))
    return out


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4096,8,bias=False)
        self.b = nn.Linear(8,1024,bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self,x,z):
        return z+2*self.b(self.a(x))


class Network(nn.Module):
    def __init__(self,dims,method):
        super().__init__()
        self.method = method
        self.extra = method in ('frozen','lora','combined')
        self.attention = method!='equal'
        self.moe = method in ('moe','combined')
        self.use_contrast = method in ('contrast','combined')
        dims = dims[:5]+([1024,1024] if self.extra else [])
        self.encoders = nn.ModuleList(nn.Sequential(nn.Dropout(.3),nn.Linear(n,64),
                                      nn.LayerNorm(64),nn.GELU()) for n in dims)
        self.gate = nn.Sequential(nn.Linear(64,32),nn.Tanh(),nn.Linear(32,1))
        self.bias = nn.Parameter(torch.zeros(len(dims)))
        self.head = nn.Sequential(nn.Dropout(.2),nn.Linear(64,4))
        self.project = nn.Linear(64,32)
        if self.moe:
            self.router = nn.Linear(64,4)
            self.experts = nn.ModuleList(nn.Sequential(nn.Linear(64,32),nn.GELU(),
                                         nn.Dropout(.15),nn.Linear(32,4)) for _ in range(4))
        if self.extra:
            self.adapters = nn.ModuleList([Adapter(),Adapter()])
            if method=='frozen':
                self.adapters.requires_grad_(False)

    def forward(self,x):
        v = x[:5]
        if self.extra:
            v = v+[self.adapters[i](x[5+2*i],x[6+2*i]) for i in range(2)]
        h = torch.stack([branch(value) for branch,value in zip(self.encoders,v)],1)
        if self.attention:
            weights = (self.gate(h).squeeze(-1)+self.bias).softmax(1)
        else:
            weights = h.new_full(h.shape[:2],1/h.shape[1])
        u = (weights[:,:,None]*h).sum(1)
        logits = self.head(u)
        route,expert = None,None
        if self.moe:
            route = self.router(u)
            expert = torch.stack([e(u) for e in self.experts],1)
            logits = logits+(expert*route.softmax(1)[:,:,None]).sum(1)
        return logits,self.project(u),weights,route,expert


def contrastive(z,y,g):
    z = F.normalize(z,dim=1)
    cross = g[:,None]!=g[None,:]
    positive = cross & (y[:,None]==y[None,:])
    count = positive.sum(1)
    if not count.any():
        return z.sum()*0
    logp = F.log_softmax((z@z.T/.15).masked_fill(~cross,-1e9),1)
    return -((positive*logp).sum(1)/count.clamp_min(1))[count>0].mean()


def fit(x,y,g,a,b,method,seed):
    torch.manual_seed(seed)
    model = Network([t.shape[1] for t in x],method)
    opt = torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.0001)
    features = x if model.extra else x[:5]
    train = torch.as_tensor(a)
    for _ in range(EPOCHS):
        for idx in train[torch.randperm(len(train))].split(128):
            logits,z,_,route,expert = model([t[idx] for t in features])
            labels = y[idx]
            loss = F.cross_entropy(logits,labels,label_smoothing=.05)
            if model.use_contrast:
                loss = loss+.15*contrastive(z,labels,g[idx])
            if model.moe:
                # Each expert has an auxiliary one-versus-rest task.
                aux = expert.diagonal(dim1=1,dim2=2)
                loss = loss+.2*F.cross_entropy(route,labels)+.25*F.binary_cross_entropy_with_logits(
                    aux,F.one_hot(labels,4).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
    model.eval()
    with torch.inference_mode():
        logits,_,weights,route,_ = model([t[b] for t in features])
        assert torch.isfinite(logits).all()
        delta = [float(m.b.weight.norm()) for m in model.adapters] if model.extra else []
        if delta:
            assert all(v==0 if method=='frozen' else v>0 for v in delta)
        return logits.softmax(1).numpy(),weights.numpy(),delta


def train(methods):
    d = manifest()
    CACHE.mkdir(parents=True,exist_ok=True)
    y = torch.from_numpy(d.label.to_numpy()).long()
    g = torch.from_numpy(d.speaker.to_numpy()).long()
    data = inputs(d)
    if set(methods)&{'frozen','lora','combined'}:
        data += adaptation(d)
    for held,a,b in folds(g.numpy()):
        assert not set(g[a].tolist())&set(g[b].tolist())
        tag = '-'.join(map(str,held))
        x = normalize(data,a)
        for method in methods:
            path = CACHE/f'{method}-{tag}.npz'
            if path.exists():
                continue
            records = [fit(x,y,g,a,b,method,seed) for seed in SEEDS]
            p,w,delta = map(np.stack,zip(*records))
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp,train=a,test=b,ids=d.pcm_hash.to_numpy(str)[b],scores=p,
                     attention=w,delta=delta,seeds=SEEDS,epochs=EPOCHS)
            tmp.replace(path)
        print(tag,'finished',flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):
        train(sys.argv[1:] or METHODS)
