from pathlib import Path
import json
import unittest
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, confusion_matrix

from veri_hazirla import BASE, EMOTIONS, CLEAN, digest
from multimodal import MODES, SEEDS, CrossGate, load_inputs, scale
from mm_predict import Predictor


class TestMultimodal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        cls.out = sorted((BASE/"runs").glob("*-mm/metrics.json"))[-1].parent
        cls.df,cls.data,cls.cols,audit = load_inputs()
        cfg = json.loads((cls.out/"config.json").read_text())
        np.testing.assert_equal(cfg["files"],audit["files"])
        np.testing.assert_equal(cfg["mm_hash"],digest((CLEAN/"mm.npz").read_bytes()))

    def test_inputs(self):
        d = pd.read_csv(CLEAN/"mm_texts.csv")
        np.testing.assert_array_equal(d.name,self.df.name)
        self.assertEqual(d.reference.nunique(),82)
        self.assertEqual(self.data["frames"].shape,(1735,12,1536))
        for key in ["asr","reference"]:
            self.assertEqual(self.data[key].shape,(1735,768))
            for idx in d.groupby(key).indices.values():
                if len(idx)>1:
                    self.assertTrue(torch.equal(self.data[key][idx[0]],self.data[key][idx[-1]]))

    def test_attention(self):
        torch.manual_seed(42)
        net = CrossGate().eval()
        x = [self.data[k][:6].clone().requires_grad_() for k in ("frames","reference","smile","pooled")]
        pred = net(*x)
        pred[:,0].sum().backward()
        for var in [*x,net.cross.in_proj_weight,net.gates.weight]:
            self.assertTrue(torch.isfinite(var.grad).all() and var.grad.abs().sum()>0)
        self.assertFalse(torch.allclose(pred,net(x[0],x[1].roll(1,0),*x[2:])))

    def test_folds(self):
        for k in range(1,6):
            with np.load(self.out/f"fold_{k}.npz") as data:
                np.testing.assert_array_equal(data["ids"],np.flatnonzero(self.df.record_fold==k))
                for mode in MODES:
                    self.assertEqual(data[mode].shape,(len(SEEDS),347,4))
                    self.assertTrue(np.isfinite(data[mode]).all())
        idx = np.flatnonzero(self.df.record_fold!=1)
        stats,z = scale(self.data,torch.from_numpy(idx))
        self.assertEqual(z["no_text"].count_nonzero(),0)
        for key,(mu,sd) in stats.items():
            np.testing.assert_allclose(mu.numpy(),self.data[key][idx].flatten(0,-2).double().mean(0).numpy(),atol=1e-5,rtol=1e-5)

    def test_metrics(self):
        d = pd.read_csv(self.out/"predictions.csv")
        np.testing.assert_array_equal(self.df.name,d.name)
        report = json.loads((self.out/"metrics.json").read_text())
        with np.load(self.out/"probabilities.npz") as p:
            for k,r in report.items():
                pred = np.array(list(EMOTIONS))[p[k].argmax(1)]
                np.testing.assert_array_equal(pred,d[k])
                np.testing.assert_allclose(p[k].sum(1),1)
                self.assertAlmostEqual((self.df.emotion==pred).mean(),r["accuracy"])
                self.assertAlmostEqual(f1_score(self.df.emotion,pred,average="macro"),r["macro avg"]["f1-score"])
                np.testing.assert_array_equal(confusion_matrix(self.df.emotion,pred,labels=list(EMOTIONS)),
                                              pd.read_csv(self.out/f"confusion_{k}.csv",index_col=0).values)

    def test_reload(self):
        data = {k:v[:8] for k,v in self.data.items()}
        for mode in MODES:
            model = Predictor(self.out/f"{mode}.pt",with_stack=True)
            np.testing.assert_array_equal(model.columns,self.cols)
            probs = model.predict(data)
            self.assertEqual(probs.shape,(8,4))
            np.testing.assert_allclose(probs.sum(1),1)

    def test_adaptive(self):
        from mm_adaptive import learn,center
        from multimodal import PREVIOUS
        y = torch.tensor(self.df.label.values,dtype=torch.long)
        p = pd.read_csv(self.out/"adaptive_predictions.csv")
        for tag in range(1,6):
            a = np.flatnonzero(self.df.record_fold!=tag)
            b = np.flatnonzero(self.df.record_fold==tag)
            with np.load(self.out/f"adaptive_inner_{tag}.npz") as inner:
                np.testing.assert_array_equal(inner["ids"],a)
                model,sd = learn(inner["x"],y[a])
            with np.load(PREVIOUS/f"outer_{tag}.npz") as old,np.load(self.out/f"fold_{tag}.npz") as new:
                z = np.column_stack([old["z"],new["asr"].mean(0)])
                probs = model(center(z)/sd).softmax(1).detach().numpy()
                np.testing.assert_allclose(probs,p.iloc[b][["p_"+k for k in EMOTIONS]],atol=1e-6)
        m = Predictor(self.out/"asr.pt",with_stack=True)
        np.testing.assert_allclose(m.predict({k:v[:5] for k,v in self.data.items()},adaptive=True).sum(1),1,atol=1e-6)
