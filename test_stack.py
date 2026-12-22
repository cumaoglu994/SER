import json
import unittest
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression

from egit import load_data, splits
from stack_models import predict, NAMES
from veri_hazirla import BASE, SEED, EMOTIONS


class TestStack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = sorted((BASE/"runs").glob("*-stack-record/log_meta.joblib"))
        if not files:
            raise unittest.SkipTest("Tamamlanmış çift üst model deneyi yok")
        cls.out = files[-1].parent
        cls.df, cls.X, cls.columns, cls.audit = load_data()

    def test_folds(self):
        cfg = json.loads((self.out/"config.json").read_text())
        self.assertEqual(cfg["files"], self.audit["files"])
        for fold,a,b in splits(self.df,"record"):
            with np.load(self.out/f"inner_{fold}.npz") as inner, np.load(self.out/f"outer_{fold}.npz") as outer:
                np.testing.assert_array_equal(inner["ids"],a)
                np.testing.assert_array_equal(outer["ids"],b)
                np.testing.assert_array_equal(inner["y"],self.df.label.iloc[a])
                cv = StratifiedKFold(3,shuffle=True,random_state=SEED)
                for k,(i,j) in enumerate(cv.split(a,inner["y"]),1):
                    np.testing.assert_array_equal(np.flatnonzero(inner["fold"]==k),j)
                    self.assertFalse(set(a[i]) & set(a[j]))
                z = inner["oof"]
                self.assertEqual(z.shape,(1388,16))
                np.testing.assert_allclose(z.reshape(-1,4).sum(1),1,atol=1e-5)
                meta = LogisticRegression(C=1.,max_iter=1500).fit(z,inner["y"])
                inputs = np.column_stack([outer[key] for key in NAMES])
                np.testing.assert_allclose(meta.predict_proba(inputs),outer["stacking"],atol=1e-6)

    def test_metrics(self):
        metrics = json.loads((self.out/"metrics.json").read_text())
        metrics["log"] = json.loads((self.out/"log_metrics.json").read_text())
        for k,r in metrics.items():
            d = pd.read_csv(self.out/("log_predictions.csv" if k=="log" else "predictions.csv"))
            np.testing.assert_array_equal(d.name,self.df.name)
            y = self.df.emotion
            p = d["log_stack" if k=="log" else k]
            self.assertAlmostEqual(r["accuracy"],(p==y).mean())
            self.assertAlmostEqual(r["macro avg"]["f1-score"],f1_score(y,p,average="macro"))
            np.testing.assert_array_equal(confusion_matrix(y,p,labels=list(EMOTIONS)),
                                          pd.read_csv(self.out/f"confusion_{k}.csv",index_col=0).values)

    def test_reload(self):
        bundle = joblib.load(self.out/"full_model.joblib")
        np.testing.assert_array_equal(bundle["columns"],self.columns)
        for meta in [bundle["meta"], joblib.load(self.out/"log_meta.joblib")]:
            p = predict(bundle["base"],meta,self.X[:12])
            self.assertEqual(p["stacking"].shape,(12,4))
            np.testing.assert_allclose(p["stacking"].sum(1),1)
