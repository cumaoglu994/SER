import unittest
import numpy as np
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from stage24 import (aligned, gate, search, evaluate, expert, PAIRS, FIXED,
                     matrices, initial, decode)
from stage24_kernels import branch


class Stage24Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(24)
        cls.g = np.repeat(np.arange(6),16)
        cls.y = np.arange(len(cls.g))%4
        cls.bank = [branch(*[normalize(rng.normal(size=(96,14))) for _ in range(2)],
                           [normalize(rng.normal(size=(96,14)))]) for _ in range(5)]

    def test_kernel_symmetry_and_positivity(self):
        for q in (0,.3,1):
            k,v = matrices(self.bank,np.ones(5)/5,q,q,0)
            np.testing.assert_allclose(k,v,atol=1e-7)
            np.testing.assert_allclose(k,k.T,atol=1e-7)
            self.assertGreater(np.linalg.eigvalsh(k).min(),-1e-6)

    def test_tta_is_score_average(self):
        a,b = np.arange(80),np.arange(80,96)
        weights = np.ones(5)/5
        scores = [evaluate(self.bank,(weights,.04,0,r,s),self.y,self.g,a,b)
                  for r,s in [(0,0),(1,0),(0,1),(.5,.4)]]
        np.testing.assert_allclose(scores[3],.3*scores[0]+.3*scores[1]+.4*scores[2],atol=1e-6)

    def test_gate(self):
        x = np.array([[1,2,4,0],[3,1,0,4],[3,1,4,0],[0,4,1,3]])
        np.testing.assert_array_equal(gate(x,(1,2)),[1,0,0,0])
        np.testing.assert_array_equal(gate(x,(0,3)),[0,1,0,0])

    def test_initial_design(self):
        for x,v in zip(initial(),FIXED.values()):
            w,*rest = decode(x)
            np.testing.assert_allclose(w,v[0])
            np.testing.assert_allclose(rest,v[1:])

    def test_outer_labels_irrelevant(self):
        a,b = np.arange(80),np.arange(80,96)
        y2 = self.y.copy()
        y2[b] = (y2[b]+1)%4
        def run(y):
            w = aligned(self.bank,y,a)
            pick,records,hist = search(self.bank,y,self.g,a,24,trials=14)
            _,_,params,val = records[pick]
            test = evaluate(self.bank,params,y,self.g,a,b)
            experts = [expert(self.bank,params,y,self.g,a,b,val,test,p) for p in PAIRS.values()]
            return w,hist,test,*[e[3] for e in experts]
        for orig,alt in zip(run(self.y),run(y2)):
            np.testing.assert_allclose(orig,alt)

    def test_inner_validation_excludes_its_speaker(self):
        a = np.arange(80)
        for speaker in range(5):
            y = self.y.copy()
            y[self.g==speaker] = 0
            z1,z2 = [evaluate(self.bank,FIXED['tta_both'],v,self.g,a) for v in (self.y,y)]
            mask = self.g[a]==speaker
            np.testing.assert_allclose(z1[mask],z2[mask])


if __name__=='__main__':
    with threadpool_limits(2):
        unittest.main()
