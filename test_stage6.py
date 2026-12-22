import json
import unittest
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score
from egit import load_data,splits
from stage6_lora import inputs,load_encoder,batch
from stage6_predict import Predictor,restore
from stage6_stack import read
from veri_hazirla import BASE,CLEAN,EMOTIONS


class TestStage6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.out = sorted((BASE/"runs").glob("*-stage6/metrics.json"))[-1].parent
        cls.df,cls.frames,cls.x = inputs()

    @torch.inference_mode()
    def test_adapter(self):
        block = load_encoder(True).encoder.layers[-1]
        for tag,a,b in splits(self.df,"record"):
            net = restore(block,self.out/f"lora_{tag}.pt")
            self.assertEqual(sum(p.numel() for p in net.block.parameters() if p.requires_grad),24576)
            for adapter in (net.block.attention.q_proj,net.block.attention.v_proj):
                self.assertGreater(adapter.B.weight.norm().item(),0.)
                self.assertFalse(adapter.frozen.weight.requires_grad)
            torch.testing.assert_close(net.mu,self.x[a].mean(0),atol=1e-5,rtol=1e-5)
            with np.load(self.out/f"lora_{tag}.npz") as f:
                np.testing.assert_allclose(net(*batch(self.frames,b[:40])).numpy(),f["logits"][:40],atol=1e-4)

    def test_splits(self):
        for tag,a,b in splits(self.df,"record"):
            tr,te = read(self.out,tag,a,True),read(self.out,tag,b,False)
            self.assertEqual(tr["lora"].shape,(1388,4))
            self.assertEqual(te["hub"].shape,(347,32))
            for x in [*tr.values(),*te.values()]:
                self.assertTrue(np.isfinite(x).all())

    def test_metrics(self):
        t = pd.read_csv(self.out/"predictions.csv")
        np.testing.assert_array_equal(t.name,self.df.name)
        r = json.loads((self.out/"metrics.json").read_text())
        with np.load(self.out/"probabilities.npz") as probs:
            for k,s in r.items():
                np.testing.assert_allclose(probs[k].sum(1),1)
                pred = np.array(list(EMOTIONS))[probs[k].argmax(1)]
                np.testing.assert_array_equal(pred,t[k])
                self.assertAlmostEqual(s["accuracy"],(pred==self.df.emotion).mean())
                self.assertAlmostEqual(s["macro avg"]["f1-score"],f1_score(self.df.emotion,pred,average="macro"))
                np.testing.assert_array_equal(confusion_matrix(self.df.emotion,pred,labels=list(EMOTIONS)),
                    pd.read_csv(self.out/f"confusion_{k}.csv",index_col=0).values)

    def test_inference(self):
        predictor = Predictor(self.out)
        with np.load(CLEAN/"hubert.npz") as h,np.load(CLEAN/"wav_base.npz") as w:
            args = self.frames[:6],h["X"][:6],load_data()[1][:6],w["X"][:6].reshape(6,-1)
            labels = predictor.predict(*args)
            self.assertTrue(np.isin(labels,np.arange(4)).all())
            p = predictor.predict(*args,kind="combined")
        self.assertEqual(p.shape,(6,4))
        np.testing.assert_allclose(p.sum(1),1)

    def test_rbf(self):
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler
        from stage6_hubert import PRIOR
        p = pd.read_csv(self.out/"rbf_predictions.csv")
        np.testing.assert_array_equal(p.name,self.df.name)
        r = json.loads((self.out/"rbf_metrics.json").read_text())
        self.assertAlmostEqual((p.rbf==self.df.emotion).mean(),r["accuracy"])
        self.assertAlmostEqual(f1_score(self.df.emotion,p.rbf,average="macro"),r["macro avg"]["f1-score"])
        np.testing.assert_array_equal(confusion_matrix(self.df.emotion,p.rbf,labels=list(EMOTIONS)),
                                      pd.read_csv(self.out/"confusion_rbf.csv",index_col=0).values)
        for k,a,b in splits(self.df,"record"):
            datasets = []
            for mode,idx in [("inner",a),("outer",b)]:
                suf = f"inner_{k}" if mode=="inner" else str(k)
                with np.load(PRIOR/f"{mode}_{k}.npz") as old,np.load(self.out/f"hubert_{suf}.npz") as h,np.load(self.out/f"lora_{suf}.npz") as l:
                    for source in (old,h,l):
                        np.testing.assert_array_equal(source["ids"],idx)
                    datasets.append(np.column_stack([old["z"],h["z"],l["logits"]]))
            scaler = StandardScaler().fit(datasets[0])
            clf = SVC(C=2).fit(scaler.transform(datasets[0]),self.df.label.values[a])
            pred = np.array(list(EMOTIONS))[clf.predict(scaler.transform(datasets[1]))]
            np.testing.assert_array_equal(pred,p.rbf.values[b])
