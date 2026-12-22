import json
import unittest
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,confusion_matrix
from stage8 import BASE, LABELS, check_data, splits, partition, transform, blocks
from stage8_predict import predict


class TestStage8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = sorted((BASE/"runs").glob("*-stage8/metrics.json"))[-1].parent
        cls.df,cls.smile = check_data()
        cls.table = pd.read_csv(cls.out/"predictions.csv",dtype={"speaker":str})

    def test_split(self):
        seen = []
        for fold,a,b in splits(self.df,"speaker"):
            with np.load(self.out/f"fold_{fold}.npz") as f:
                np.testing.assert_array_equal(f["train"],a)
                np.testing.assert_array_equal(f["test"],b)
                np.testing.assert_array_equal(f["augmented_sources"],np.repeat(a,2))
                self.assertFalse(set(b)&set(f["augmented_sources"]))
            self.assertEqual(self.df.speaker.iloc[b].nunique(),1)
            self.assertFalse(set(self.df.speaker.iloc[b])&set(self.df.speaker.iloc[a]))
            seen.extend(b)
        np.testing.assert_array_equal(sorted(seen),np.arange(len(self.df)))

    def test_normalization(self):
        g = self.df.speaker.values
        halves = partition(g)
        np.testing.assert_array_equal(halves,self.table.calibration_half)
        x = self.smile[:,:60].copy()
        for _,a,b in splits(self.df,"speaker"):
            other = x.copy()
            other[b[1:]] += 500.
            for mode in ["projection","calibrated"]:
                one = transform([x],a,mode,g,halves)[0][0]
                two = transform([other],a,mode,g,halves)[0][0]
                np.testing.assert_allclose(one[a],two[a])
                if mode=="projection":
                    np.testing.assert_allclose(one[b[0]],two[b[0]])
                else:
                    ref = b[halves[b]!=halves[b[0]]]
                    self.assertNotIn(b[0],ref)
                    self.assertGreaterEqual(len(ref),75)

    def test_scores(self):
        report = json.loads((self.out/"metrics.json").read_text())
        np.testing.assert_array_equal(self.table.name,self.df.name)
        with np.load(self.out/"scores.npz") as f:
            for key in f.files:
                p = np.array(LABELS)[f[key].argmax(1)]
                np.testing.assert_array_equal(p,self.table[key])
                y = self.df.emotion
                self.assertAlmostEqual(report[key]["accuracy"],np.mean(y==p))
                self.assertAlmostEqual(report[key]["macro avg"]["f1-score"],f1_score(y,p,average="macro"))
                np.testing.assert_array_equal(confusion_matrix(y,p,labels=LABELS),
                    pd.read_csv(self.out/f"cm_{key}.csv",index_col=0).values)

    def test_reload(self):
        data = {k:v[0][:10] for k,w,v in blocks(self.df,self.smile)}
        one = {k:v[:1] for k,v in data.items()}
        ref = {k:v[1:] for k,v in data.items()}
        for mode in ["projection","calibrated"]:
            m = joblib.load(self.out/f"{mode}.joblib")
            if mode=="calibrated":
                with self.assertRaises(ValueError):
                    predict(m,one)
            self.assertIn(predict(m,one,ref)[0],LABELS)

    def test_mix(self):
        p = pd.read_csv(self.out/"mix_predictions.csv")
        np.testing.assert_array_equal(p.name,self.df.name)
        for fold,a,b in splits(self.df,"speaker"):
            with np.load(self.out/f"mix_{fold}.npz") as data:
                np.testing.assert_array_equal(data["a"],a)
                np.testing.assert_array_equal(data["b"],b)
                other = data["other"]
                self.assertFalse(set(other)&set(b))
                self.assertTrue((self.df.speaker.values[a]!=self.df.speaker.values[other]).all())
                np.testing.assert_array_equal(self.df.label.values[a],self.df.label.values[other])
        self.assertTrue(p.calibrated_mix.isin(LABELS).all())
