"""Numerical equivalence and speaker isolation tests."""
import unittest

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from stage21_full import (condition, ridge_predict, select, crossfit, turkish,
                          kernel, inventory, foreign_weights, PENALTIES, OUT)


class ExtensionTest(unittest.TestCase):
    def test_weighted_solve(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=(110,29))
        k = x@x.T/29
        y = np.arange(len(x))%4
        w = rng.uniform(.01,1,50)
        a = np.arange(39)
        b = np.arange(39,60)
        tr,offset = condition(k,60,np.eye(4)[y[60:]]-.25,w)
        for lam,balanced,calm in PENALTIES.values():
            pred = ridge_predict(tr,offset,y,a,b,(lam,balanced,calm))
            weights = np.ones(len(a))
            if balanced:
                for c in range(4):
                    weights[y[a]==c] = len(a)/(4*(y[a]==c).sum())
            weights[y[a]==2] *= calm
            idx = np.r_[a,60:110]
            direct = k[np.ix_(idx,idx)] + np.diag(np.r_[lam/weights,.25/w])
            coef = np.linalg.solve(direct,np.eye(4)[y[idx]]-.25)
            np.testing.assert_allclose(pred,k[np.ix_(b,idx)]@coef+.25,atol=1e-10)

    def test_outer_labels_cannot_affect_choice_or_scores(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(96,17))
        k = x@x.T
        d = pd.DataFrame({'speaker':np.repeat(range(6),16),'label':np.arange(96)%4})
        def predictions(tr):
            outer,inner = {},{}
            for key,params in PENALTIES.items():
                outer[key],inner[key] = crossfit(k,np.zeros((len(d),4)),tr,params)
            return select(tr,outer,inner)
        scores,picks,_ = predictions(d)
        for s in range(6):
            alt = d.copy()
            mask = d.speaker==s
            alt.loc[mask,'label'] = (alt.loc[mask,'label']+1)%4
            z,p,_ = predictions(alt)
            np.testing.assert_array_equal(scores[mask],z[mask])
            self.assertEqual(picks.selected.iloc[s],p.selected.iloc[s])

    def test_group_deletion(self):
        from stage21_transfer import block_loo
        rng = np.random.default_rng(21)
        x = rng.normal(size=(100,17))
        k = x@x.T
        y = rng.normal(size=(100,3))
        speakers = np.arange(100)%9
        pred = block_loo(k,y,speakers)
        for actor in range(9):
            test = speakers==actor
            expected = k[np.ix_(test,~test)]@np.linalg.solve(
                k[np.ix_(~test,~test)]+.25*np.eye(sum(~test)),y[~test])
            np.testing.assert_allclose(pred[test],expected,atol=1e-9)

    def test_reference_separation(self):
        from stage21_calibration import groups, personalize
        tr,x = turkish()
        fake = np.full((len(tr),4),.25)
        z = personalize(tr,fake,x)
        for _,_,ref,test in groups(tr):
            assert len(ref)==32 and not set(test)&set(ref)
            assert not set(tr.word_group.iloc[ref]) & set(tr.word_group.iloc[test])
        # One held-out group may change its own labels without changing its predictions.
        _,_,_,test = next(groups(tr))
        tr.loc[test,'label'] = (tr.loc[test,'label']+1)%4
        np.testing.assert_array_equal(z[test],personalize(tr,fake,x)[test])

    def test_control(self):
        d,x = turkish()
        k = kernel(x,.5)
        out,_ = crossfit(k,np.zeros((len(x),4)),d,PENALTIES['standard'])
        ref = pd.read_csv(OUT/'predictions.csv')
        np.testing.assert_array_equal(ref['0.5'],np.array(['Happy','Sad','Calm','Angry'])[out.argmax(1)])

    def test_inventory(self):
        d = inventory()
        self.assertTrue(d.pcm.is_unique)
        self.assertEqual(d.sentence.eq('IEO').sum(),819)
        self.assertEqual(d.emotion.value_counts().to_dict(),{'Happy':1270,'Angry':1270,'Sad':1269})
        w = foreign_weights(d)
        self.assertTrue(((w>=.2)&(w<=1)).all())


if __name__=='__main__':
    with threadpool_limits(2):
        unittest.main()
