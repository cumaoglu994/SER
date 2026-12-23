import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import stage23 as s
from stage23_eval import select


class Stage23Tests(unittest.TestCase):
    def test_normalization_excludes_test(self):
        torch.manual_seed(5)
        vec = [torch.randn(20,8) for _ in range(9)]
        idx = np.arange(16)
        ref = s.normalize(vec,idx)
        for x in vec:
            x[16:] += 1000
        for a,b in zip(ref,s.normalize(vec,idx)):
            torch.testing.assert_close(a[:16],b[:16])

    def test_lora_mean_and_gradient(self):
        torch.manual_seed(6)
        adapter = s.Adapter()
        x = torch.randn(3,25,4096)
        z = torch.randn(3,25,1024)
        torch.testing.assert_close(adapter(x,z),z)
        with torch.no_grad():
            adapter.b.weight.normal_(std=.02)
        framewise = adapter(x,z).mean(1)
        pooled = adapter(x.mean(1),z.mean(1))
        torch.testing.assert_close(pooled,framewise)
        ga = torch.autograd.grad(framewise.square().mean(),tuple(adapter.parameters()))
        gb = torch.autograd.grad(pooled.square().mean(),tuple(adapter.parameters()))
        for a,b in zip(ga,gb):
            torch.testing.assert_close(a,b)

    def test_contrast(self):
        y = torch.tensor([0,0,1,1])
        z = torch.tensor([[1.,0.],[1.,0.],[0.,1.],[0.,1.]])
        self.assertEqual(float(s.contrastive(z,y,torch.zeros(4))),0.)
        g = torch.tensor([1,2,1,2])
        self.assertLess(s.contrastive(z,y,g),s.contrastive(z.flip(0),y.roll(1),g))

    def test_frozen_and_expert(self):
        torch.manual_seed(3)
        x = [torch.randn(12,n) for n in [8]*5+[4096,1024]*2]
        for method in s.METHODS:
            model = s.Network([t.shape[1] for t in x],method)
            preds,_,weights,route,expert = model(x)
            torch.testing.assert_close(weights.sum(1),torch.ones(12))
            if method=='equal':
                torch.testing.assert_close(weights,torch.full_like(weights,.2))
            loss = F.cross_entropy(preds,torch.arange(12)%4)
            loss.backward()
            if model.extra:
                for m in model.adapters:
                    if method=='frozen':
                        self.assertIsNone(m.b.weight.grad)
                    else:
                        self.assertGreater(float(m.b.weight.grad.norm()),0.)
            if model.moe:
                self.assertEqual(tuple(expert.shape),(12,4,4))
                self.assertGreater(float(model.router.weight.grad.norm()),0.)

    def test_gate_weights(self):
        from stage23_gate import fit_gate
        rng = torch.Generator().manual_seed(23)
        x = torch.rand(48,9,4,generator=rng)
        y = torch.arange(48)%4
        z,w = fit_gate(x[:40],y[:40],x[40:])
        np.testing.assert_allclose(z.sum(1),1,atol=1e-6)
        np.testing.assert_allclose(w.sum(0),1,atol=1e-6)

    def test_selection_ignores_held_labels(self):
        rng = np.random.default_rng(23)
        d = pd.DataFrame({'speaker':np.repeat(np.arange(6),12),'label':np.arange(72)%4})
        outer = {key:rng.random((72,4)) for key in ('a','b')}
        inner = {key:rng.random((6,72,4)) for key in outer}
        for i in range(6):
            for val in inner.values():
                val[i,d.speaker==i] = np.nan
        p,choices,_ = select(d,outer,inner)
        for i in range(6):
            mask = d.speaker==i
            new = d.copy()
            new.loc[mask,'label'] = (new.loc[mask,'label']+1)%4
            pp,cc,_ = select(new,outer,inner)
            np.testing.assert_array_equal(p[mask],pp[mask])
            pd.testing.assert_series_equal(choices.iloc[i],cc.iloc[i])

    def test_fit_ignores_held_labels(self):
        torch.manual_seed(6)
        x = [torch.randn(32,n) for n in [8]*5+[4096,1024]*2]
        a,b = np.arange(24),np.arange(24,32)
        g = torch.arange(32)//8
        y = torch.arange(32)%4
        with patch.object(s,'EPOCHS',2):
            orig = s.fit(x,y,g,a,b,'combined',23)
            y[b] = (y[b]+1)%4
            alt = s.fit(x,y,g,a,b,'combined',23)
        for u,v in zip(orig,alt):
            np.testing.assert_allclose(u,v)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main()
