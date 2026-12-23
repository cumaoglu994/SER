"""A second mixture, trained solely on cross-fitted scores from the five inner speakers."""
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from stage23 import METHODS,SEEDS,LABELS,PREV,manifest
from stage23_eval import read_method


def collect(d):
    # Every inner row comes from an estimator that held out both that row's
    # speaker and the entire outer speaker. Do not train a gate on outer scores.
    outer,inner,names = [],[],[]
    for key,suffix in [('scores','_weak'),('tune','_0.04'),('original','_0.04')]:
        with np.load(PREV/(key+'.npz')) as f:
            np.testing.assert_array_equal(f['ids'],d.pcm_hash)
            idx = [i for i,s in enumerate(f['names']) if s.endswith(suffix) and not s.startswith('uniform')]
            names.extend(f['names'][idx].tolist())
            outer.append(f['outer'][idx,:,:4])
            inner.append(f['inner'][idx,:,:,:4])
    for method in METHODS:
        a,b,_ = read_method(d,method)
        outer.append(a[None])
        inner.append(b[None])
        names.append(method)
    return names,np.moveaxis(np.concatenate(outer),0,-2),np.moveaxis(np.concatenate(inner),0,-2)


class ClassGate(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n,4))
        self.slope = nn.Parameter(torch.zeros(n,4))
        self.correction = nn.Linear(4*n,4,bias=False)
        nn.init.zeros_(self.correction.weight)

    def forward(self,z):
        prob = (z*5).softmax(-1)
        gate = (self.weight+self.slope*(prob-.25)).softmax(1)
        mix = (z*gate).sum(1)
        return 5*mix+self.correction((z-.25).flatten(1)),gate


def fit_gate(x,y,test):
    torch.manual_seed(SEEDS[0])
    net = ClassGate(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(),lr=.035,weight_decay=.03)
    for _ in range(70):
        logits,_ = net(x)
        loss = F.cross_entropy(logits,y,label_smoothing=.03)
        loss = loss+.012*net.correction.weight.square().sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        logits,w = net(test)
    return logits.softmax(1).numpy(),w.mean(0).numpy()


def crossfit_gate(d):
    names,outer,inner = collect(d)
    y = torch.tensor(d.label.to_numpy(),dtype=torch.long)
    result = np.full((len(d),4),np.nan)
    weights = []
    for i,s in enumerate(sorted(d.speaker.unique())):
        held = d.speaker.to_numpy()==s
        assert np.isnan(inner[i,held]).all() and np.isfinite(inner[i,~held]).all()
        z,w = fit_gate(torch.tensor(inner[i,~held],dtype=torch.float32),y[~held],
                       torch.tensor(outer[held],dtype=torch.float32))
        result[held] = z
        weights.extend(dict(speaker=s,expert=name,**dict(zip(LABELS,v))) for name,v in zip(names,w))
    return result,pd.DataFrame(weights)
