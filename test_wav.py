import json
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from egit import splits
from veri_hazirla import BASE, EMOTIONS, SEED
from wav_fusion import inputs, predict as early_predict
from wav_stack import predict, features, train_audio, audio_predict


class TestWav(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df,cls.blocks,cls.columns,_,_ = inputs()
        cls.out = sorted((BASE/"runs").glob("*-wav-stack/full_model.joblib"))[-1].parent
        cls.p = pd.read_csv(cls.out/"predictions.csv")

    def test_metrics(self):
        p = self.p
        for col in ["name","record_fold","emotion"]:
            pd.testing.assert_series_equal(p[col],self.df[col])
        report = json.loads((self.out/"metrics.json").read_text())
        self.assertAlmostEqual((p.emotion==p.prediction).mean(),report["accuracy"])
        self.assertAlmostEqual(f1_score(p.emotion,p.prediction,average="macro"),report["macro avg"]["f1-score"])
        np.testing.assert_array_equal(confusion_matrix(p.emotion,p.prediction,labels=list(EMOTIONS)),
                                      pd.read_csv(self.out/"confusion.csv",index_col=0).values)

    def test_replay(self):
        y = self.df.label.to_numpy()
        blocks = features(*self.blocks[:2])
        for fold,a,b in splits(self.df,"record"):
            with np.load(self.out/f"inner_{fold}.npz") as tr, np.load(self.out/f"outer_{fold}.npz") as te:
                np.testing.assert_array_equal(tr["ids"],a)
                np.testing.assert_array_equal(te["ids"],b)
                inner = StratifiedKFold(3,shuffle=True,random_state=SEED)
                for k,(fit,test) in enumerate(inner.split(a,y[a]),1):
                    np.testing.assert_array_equal(test,np.flatnonzero(tr["fold"]==k))
                    if k == 1:
                        audio = train_audio(blocks,a[fit],y)
                        scores = audio_predict(audio,[x[a[test]] for x in blocks])
                        np.testing.assert_allclose(scores,tr["z"][test,16:],atol=1e-5)
                model = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1500))
                prob = model.fit(tr["z"],y[a]).predict_proba(te["z"])
                np.testing.assert_allclose(prob,self.p.iloc[b][["p_"+l for l in EMOTIONS]],atol=1e-6)
                np.testing.assert_array_equal(np.array(list(EMOTIONS))[prob.argmax(1)],self.p.prediction.iloc[b])

    def test_reload(self):
        bundle = joblib.load(self.out/"full_model.joblib")
        np.testing.assert_array_equal(bundle["columns"],self.columns)
        p = predict(bundle,self.blocks[0][:8],self.blocks[1][:8])
        self.assertEqual(p.shape,(8,4))
        np.testing.assert_allclose(p.sum(1),1)

    def test_early(self):
        for protocol in ["record","speaker"]:
            out = sorted((BASE/"runs").glob(f"*-wav-{protocol}/full_model.joblib"))[-1].parent
            d = pd.read_csv(out/"predictions.csv")
            np.testing.assert_array_equal(d.name,self.df.name)
            scores = json.loads((out/"metrics.json").read_text())
            for key,r in scores.items():
                self.assertAlmostEqual((d[key]==self.df.emotion).mean(),r["accuracy"])
            for fold,a,b in splits(self.df,protocol):
                self.assertTrue((d[protocol+"_fold"].iloc[b]==fold).all())
            model = joblib.load(out/"full_model.joblib")
            self.assertTrue(np.isfinite(early_predict(model,[x[:3] for x in self.blocks])).all())


if __name__=="__main__":
    with threadpool_limits(3):
        unittest.main()
