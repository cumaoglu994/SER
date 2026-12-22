import json
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from loso_train import check_data, schedule, PREVIOUS
from veri_hazirla import BASE, EMOTIONS


class TestLOSO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = BASE/"runs/20261222-190907-loso"
        cls.df = check_data()[0]
        cls.p = pd.read_csv(cls.out/"predictions.csv",dtype={"speaker":str})
        cls.r = json.loads((cls.out/"metrics.json").read_text())

    def test_splits(self):
        jobs = list(schedule(self.df))
        self.assertEqual(len(jobs),21)
        for tag,a,b in jobs:
            self.assertEqual(set(self.df.speaker.iloc[b]),set(tag.split("_")))
            np.testing.assert_array_equal(np.sort(np.r_[a,b]),np.arange(len(self.df)))
            for col in ["speaker","source_hash","pcm_hash"]:
                self.assertFalse(set(self.df[col].iloc[a]) & set(self.df[col].iloc[b]))
            for source in ["acoustic","lora"]:
                with np.load(self.out/f"{source}_{tag}.npz") as data:
                    np.testing.assert_array_equal(data["train"],a)
                    np.testing.assert_array_equal(data["test"],b)

    def test_reconstruct(self):
        for person in self.df.speaker.unique():
            ids = np.flatnonzero(self.df.speaker.values==person)
            z = np.full((len(self.df),76),np.nan)
            for other in self.df.speaker.unique():
                tag = "_".join(sorted({person,other}))
                for component,cols in [("lora",slice(72,76)),("acoustic",slice(72))]:
                    with np.load(self.out/f"{component}_{tag}.npz") as d:
                        self.assertFalse(set(ids)&set(d["train"]))
                        keep = self.df.speaker.values[d["test"]]==other
                        z[d["test"][keep],cols] = d["z"][keep]
            self.assertTrue(np.isfinite(z).all())
            train = self.df.speaker.values!=person
            scaler = StandardScaler().fit(z[train])
            model = SVC(C=2,gamma="scale").fit(scaler.transform(z[train]),self.df.label.values[train])
            pred = model.predict(scaler.transform(z[ids]))
            np.testing.assert_array_equal(np.array(list(EMOTIONS))[pred],self.p.loso.values[ids])

    def test_metrics(self):
        for k in ["name","speaker","emotion"]:
            np.testing.assert_array_equal(self.df[k],self.p[k])
        self.assertEqual(self.p.name.nunique(),1735)
        np.testing.assert_array_equal(self.p.record,pd.read_csv(PREVIOUS/"rbf_predictions.csv").rbf)
        y,p = self.df.emotion,self.p.loso
        r = self.r["report"]
        self.assertAlmostEqual(r["accuracy"],(y==p).mean())
        self.assertAlmostEqual(self.r["mean_speaker_accuracy"],(y==p).groupby(self.p.speaker).mean().mean())
        self.assertAlmostEqual(r["macro avg"]["f1-score"],f1_score(y,p,average="macro"))
        self.assertAlmostEqual(r["macro avg"]["recall"],balanced_accuracy_score(y,p))
        np.testing.assert_array_equal(confusion_matrix(y,p,labels=list(EMOTIONS)),
                                      pd.read_csv(self.out/"confusion.csv",index_col=0).values)
