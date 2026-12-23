import unittest
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from stage22 import (route, folds, crossfit, select, manifest, representations,
                     gram, REF, LABELS, RIDGES)


class Stage22Test(unittest.TestCase):
    def test_routing(self):
        a = np.array([[.01,.6,.38,.01],[.6,.3,.1,0],[.4,.1,.45,.05],[.1,.24,.26,.4]])
        pred,mask = route(a,np.tile([0,1],(4,1)))
        np.testing.assert_array_equal(pred,[2,0,2,3])
        np.testing.assert_array_equal(mask,[True,False,False,False])

    def test_group_exclusion(self):
        d = manifest()
        g = d.speaker.to_numpy()
        splits = list(folds(g))
        self.assertEqual(len(splits),21)
        for held,a,b in splits:
            self.assertFalse(set(g[a]) & set(g[b]))
            self.assertEqual(len(set(g[b])),len(held))
            self.assertEqual(len(a)+len(b),len(d))

    def test_held_labels_do_not_affect_predictions(self):
        rng = np.random.default_rng(22)
        d = pd.DataFrame(dict(speaker=np.repeat(range(6),16),label=np.arange(96)%4))
        x = rng.normal(size=(len(d),16))
        k = x@x.T
        def train(data):
            z = [crossfit(k,data.label.to_numpy(),data.speaker.to_numpy(),l) for l in RIDGES.values()]
            a,b = map(np.stack,zip(*z))
            return select(data,list(RIDGES),a,b)
        scores,pred,rows,_ = train(d)
        for s in range(6):
            idx = d.speaker==s
            changed = d.copy()
            changed.loc[idx,'label'] = (changed.loc[idx,'label']+1)%4
            other,p,f,_ = train(changed)
            np.testing.assert_array_equal(scores[idx],other[idx])
            np.testing.assert_array_equal(pred[idx],p[idx])
            pd.testing.assert_series_equal(rows.iloc[s],f.iloc[s])

    def test_reference(self):
        d = manifest()
        _,sim = next(representations(d))
        z,_ = crossfit(gram(sim),d.label.to_numpy(),d.speaker.to_numpy(),.25)
        p = np.array(LABELS)[z[:,:4].argmax(1)]
        np.testing.assert_array_equal(p,pd.read_csv(REF/'predictions.csv')['0.5'])


if __name__=='__main__':
    with threadpool_limits(2):
        unittest.main()
