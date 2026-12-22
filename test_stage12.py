import json
import unittest
import numpy as np
import pandas as pd
import torch
import soundfile as sf
from sklearn.metrics import confusion_matrix,f1_score
from stage12 import BASE,FAMILIES,splits,LABELS,dataset,select,prep,GRID
from stage12_train import arcface,focal,center_loss,update_centers,SCALE
from stage12_predict import score,single
from veri_hazirla import CLEAN


class TestStage12(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        cls.df,cls.data,cls.y,_=dataset()
        cls.out=BASE/"runs/20261222-stage12"

    def test_loss(self):
        target=torch.tensor([0,1])
        z=torch.tensor([[.2,.1,.3,-.1],[.3,.6,.2,-.1]],requires_grad=True)
        q=arcface(z*SCALE,target,.2)
        expected=torch.cos(torch.acos(z.detach().diag())+.2)*SCALE
        torch.testing.assert_close(q.diag(),expected)
        torch.testing.assert_close(q[:,2:],SCALE*z[:,2:])
        torch.testing.assert_close(focal(z,target,0.),torch.nn.functional.cross_entropy(z,target))
        centers=torch.zeros(4,4)
        (focal(q,target,2)+center_loss(z,target,centers)).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        update_centers(centers,z,target)
        self.assertTrue(centers[:2].abs().sum()>0)
        self.assertFalse(centers[2:].any())

    def test_selection(self):
        g=self.df.speaker.values
        for tag,a,b in splits(self.df,"speaker"):
            chosen,trials=select(self.out,g,self.y.numpy(),g[b[0]])
            self.assertEqual(chosen,json.loads((self.out/f"choice_{tag}.json").read_text()))
            self.assertTrue(all(t["n"]==len(a) for t in trials))
            # Changing every outer label must leave both the scores and choices identical.
            changed=self.y.numpy().copy()
            changed[b]=(changed[b]+1)%4
            self.assertEqual((chosen,trials),select(self.out,g,changed,g[b[0]]))
            self.assertEqual(max(t["correct"] for t in trials),next(t["correct"] for t in trials if t["candidate"]==chosen["selected"]))

    def test_replay(self):
        with np.load(self.out/"probabilities.npz") as p:
            for tag,a,b in splits(self.df,"speaker"):
                params=prep(self.data,a)[1]
                for fam in FAMILIES:
                    model=torch.load(self.out/f"{fam}_{tag}.pt",map_location="cpu",weights_only=True)
                    np.testing.assert_array_equal(model["train"],a)
                    self.assertEqual(model["config"],GRID[model["key"]])
                    torch.testing.assert_close(model["stats"],params)
                    prob=score(model,*(v[b] for v in self.data))
                    np.testing.assert_allclose(prob,p[fam][:,b],atol=3e-6)

    def test_metrics(self):
        table=pd.read_csv(self.out/"predictions.csv")
        np.testing.assert_array_equal(table.name,self.df.name)
        r=json.loads((self.out/"metrics.json").read_text())
        with np.load(self.out/"probabilities.npz") as p:
            for key in p.files:
                pred=np.array(LABELS)[p[key].mean(0).argmax(1)]
                np.testing.assert_array_equal(pred,table[key])
                self.assertAlmostEqual(r[key]["accuracy"],(pred==self.df.emotion).mean())
                self.assertAlmostEqual(r[key]["macro avg"]["f1-score"],f1_score(self.df.emotion,pred,average="macro"))
                np.testing.assert_array_equal(confusion_matrix(self.df.emotion,pred,labels=LABELS),
                     pd.read_csv(self.out/f"cm_{key}.csv",index_col=0).values)

    def test_audio(self):
        i=np.flatnonzero(self.df.speaker_fold==1)[0]
        bundle=torch.load(self.out/"joint_1.pt",map_location="cpu",weights_only=True)
        pcm,_=sf.read(CLEAN/self.df.audio.iloc[i],dtype="int16")
        with np.load(self.out/"probabilities.npz") as p:
            np.testing.assert_allclose(single(bundle,pcm),p["joint"][:,i].mean(0),atol=3e-5)
