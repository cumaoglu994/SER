import json
import unittest
import torch
import soundfile as sf
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,confusion_matrix
from dann import Reverse, features, splits, BASE, CLEAN, LABELS, predict
from dann_predict import single,encoder


class TestDANN(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        cls.paths={k:sorted((BASE/"runs").glob(f"*-dann-{k}/metrics.json"))[-1].parent
                   for k in ["acoustic","emotion2vec"]}

    def test_reverse(self):
        for lam in [0.,.3,1.]:
            x=torch.randn(3,5,requires_grad=True)
            g=torch.randn_like(x)
            out=Reverse.apply(x,lam)
            torch.testing.assert_close(out,x)
            out.backward(g)
            torch.testing.assert_close(x.grad,-lam*g)

    def test_replay(self):
        for key,path in self.paths.items():
            df,x=features(key)
            seen=[]
            with np.load(path/"probabilities.npz") as probs:
                for k,a,b in splits(df,"speaker"):
                    model=torch.load(path/f"model_{k}.pt",weights_only=True,map_location="cpu")
                    np.testing.assert_array_equal(model["train"],a)
                    self.assertFalse(set(model["speakers"]) & set(df.speaker.iloc[b]))
                    self.assertEqual(len(model["speakers"]),5)
                    sd,mu=torch.std_mean(x[a],dim=0,correction=0)
                    for i,state in enumerate(model["states"]):
                        torch.testing.assert_close(state["mean"],mu)
                        torch.testing.assert_close(state["sd"],sd.clamp_min(1e-5))
                        p=predict(state,x[b])
                        np.testing.assert_allclose(p,probs["dann"][i,b],atol=2e-6)
                        torch.testing.assert_close(p[:1],predict(state,x[b[:1]]),atol=2e-6,rtol=1e-5)
                    seen.extend(b)
            np.testing.assert_array_equal(sorted(seen),np.arange(len(df)))

    def test_metrics(self):
        for key,path in self.paths.items():
            d=pd.read_csv(path/"predictions.csv")
            metrics=json.loads((path/"metrics.json").read_text())
            with np.load(path/"probabilities.npz") as data:
                for k,p in data.items():
                    y=np.array(LABELS)[p.mean(0).argmax(1)]
                    np.testing.assert_array_equal(y,d[k])
                    self.assertAlmostEqual(metrics[k]["accuracy"],(y==d.emotion).mean())
                    self.assertAlmostEqual(metrics[k]["macro avg"]["f1-score"],f1_score(d.emotion,y,average="macro"))
                    np.testing.assert_array_equal(confusion_matrix(d.emotion,y,labels=LABELS),
                        pd.read_csv(path/f"confusion_{k}.csv",index_col=0).values)

    def test_single_audio(self):
        df,_=features("emotion2vec")
        path=self.paths["emotion2vec"]
        model=torch.load(path/"model_1.pt",weights_only=True,map_location="cpu")
        i=np.flatnonzero(df.speaker_fold==1)[0]
        audio,_=sf.read(CLEAN/df.audio.iloc[i],dtype="int16")
        p=single(model,encoder(),audio)
        with np.load(path/"probabilities.npz") as data:
            np.testing.assert_allclose(p,data["dann"][:,i].mean(0),atol=3e-6)
