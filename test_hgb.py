"""Son tamamlanan HGB deneyinin seçim ve tahmin kayıtlarını denetle."""
import json
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
from threadpoolctl import threadpool_limits

from egit import load_data, splits
from veri_hazirla import BASE, EMOTIONS


class TestHGB(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runs = sorted((BASE / "runs").glob("*-hgb-opt-record/metrics.json"))
        if not runs:
            raise unittest.SkipTest("Tamamlanmış HGB optimizasyonu yok")
        cls.directory = runs[-1].parent
        cls.metrics = json.loads(runs[-1].read_text())
        cls.df, cls.X, cls.columns, cls.audit = load_data()

    def test_inner(self):
        self.assertEqual(self.metrics["files"], self.audit["files"])
        for tag in [1,2,3,4,5,"full"]:
            frame = pd.read_csv(self.directory / f"inner_{tag}.csv")
            g = frame.groupby(["candidate","steps"])
            self.assertEqual(len(g), 19)
            self.assertTrue((g.inner.nunique() == 3).all())
            n = len(self.df) if tag == "full" else len(self.df[self.df.record_fold != tag])
            self.assertTrue((g.n.sum() == n).all())
            selected = self.metrics["full"] if tag == "full" else self.metrics["folds"][tag-1]
            self.assertEqual(list(g.correct.sum().idxmax()), selected)

    def test_predictions(self):
        p = pd.read_csv(self.directory / "predictions.csv")
        for col in ["name","record_fold","emotion"]:
            pd.testing.assert_series_equal(p[col],self.df[col])
        prob = p[["p_" + c for c in EMOTIONS]].values
        np.testing.assert_allclose(prob.sum(axis=1),1)
        np.testing.assert_array_equal(np.array(list(EMOTIONS))[prob.argmax(axis=1)],p.prediction)
        for key in ["prediction","single"]:
            stats = self.metrics[key]
            self.assertAlmostEqual((p[key] == p.emotion).mean(),stats["accuracy"])
            self.assertAlmostEqual(f1_score(p.emotion,p[key],average="macro"), stats["macro avg"]["f1-score"])
            matrix = pd.read_csv(self.directory / f"confusion_{key}.csv",index_col=0)
            np.testing.assert_array_equal(matrix.values,confusion_matrix(p.emotion,p[key],labels=list(EMOTIONS)))
            for fold, _, test in splits(self.df,"record"):
                self.assertAlmostEqual((p[key].iloc[test] == p.emotion.iloc[test]).mean(),
                                       stats["fold_accuracy"][fold-1])

    def test_model(self):
        bundle = joblib.load(self.directory / "full_model.joblib")
        np.testing.assert_array_equal(self.columns,bundle["columns"])
        with threadpool_limits(2):
            prob = bundle["model"].predict_proba(self.X[:12])
        self.assertEqual(prob.shape,(12,4))
        np.testing.assert_allclose(prob.sum(axis=1),1)
