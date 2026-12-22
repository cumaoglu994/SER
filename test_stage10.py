import json
import unittest
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.metrics import confusion_matrix,f1_score
from stage10 import BASE,CLEAN,LABELS,MODES,inputs,stats,splits,Fusion,predict,supcon
from stage10_predict import single


class TestStage10(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        cls.out=sorted((BASE/"runs").glob("*-stage10/fusion_full.pt"))[-1].parent
        cls.df,cls.e,cls.h=inputs()

    def test_replay(self):
        scores=np.load(self.out/"fusion.npy")
        seen=[]
        for k,a,b in splits(self.df,"speaker"):
            bundle=torch.load(self.out/f"fusion_{k}.pt",map_location="cpu",weights_only=True)
            np.testing.assert_array_equal(bundle["train"],a)
            self.assertFalse(set(self.df.speaker.iloc[a]) & set(self.df.speaker.iloc[b]))
            for saved,actual in zip(bundle["stats"],stats(self.e[a],self.h[a])):
                torch.testing.assert_close(saved,actual)
            p=predict(bundle,self.e[b],self.h[b])
            np.testing.assert_allclose(p,scores[:,b],atol=2e-6)
            torch.testing.assert_close(p[:,:1],predict(bundle,self.e[b[:1]],self.h[b[:1]]),atol=3e-6,rtol=1e-5)
            seen.extend(b)
        np.testing.assert_array_equal(sorted(seen),np.arange(len(self.df)))

    def test_loss_attention(self):
        net=Fusion("fusion")
        x=torch.randn(8,8,1024)
        h=torch.randn(8,5,1536)
        for w in (net.time(x,True),net.layers(h,True)):
            torch.testing.assert_close(w.sum(1),torch.ones(8,1))
        _,z=net(x,x.square()+1,h)
        y=torch.arange(4).repeat(2)
        loss=supcon(z,y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for layer in [net.time,net.layers,net.hubert,net.large]:
            self.assertGreater(sum(p.grad.abs().sum().item() for p in layer.parameters()),0)
        self.assertLess(supcon(torch.eye(4).repeat(2,1),y),supcon(torch.ones(8,4),y))

    def test_metrics(self):
        table=pd.read_csv(self.out/"predictions.csv")
        r=json.loads((self.out/"metrics.json").read_text())
        np.testing.assert_array_equal(table.name,self.df.name)
        for mode in MODES:
            probs=np.load(self.out/f"{mode}.npy")
            np.testing.assert_allclose(probs.sum(2),1,atol=1e-6)
            pred=np.array(LABELS)[probs.mean(0).argmax(1)]
            np.testing.assert_array_equal(pred,table[mode])
            self.assertAlmostEqual(r[mode]["accuracy"],(pred==self.df.emotion).mean())
            self.assertAlmostEqual(r[mode]["macro avg"]["f1-score"],f1_score(self.df.emotion,pred,average="macro"))
            np.testing.assert_array_equal(confusion_matrix(self.df.emotion,pred,labels=LABELS),
                     pd.read_csv(self.out/f"cm_{mode}.csv",index_col=0).values)

    def test_audio(self):
        i=np.flatnonzero(self.df.speaker_fold==1)[0]
        bundle=torch.load(self.out/"fusion_1.pt",map_location="cpu",weights_only=True)
        pcm,sr=sf.read(CLEAN/self.df.audio.iloc[i],dtype="int16")
        self.assertEqual(sr,16000)
        np.testing.assert_allclose(single(bundle,pcm),np.load(self.out/"fusion.npy")[:,i].mean(0),atol=2e-5)

    def test_hybrid(self):
        from stage10_hybrid import base_features,predict_hybrid
        probs=np.load(self.out/"hybrid.npy")
        base=base_features(self.df)
        for k,a,b in splits(self.df,"speaker"):
            model=torch.load(self.out/f"hybrid_{k}.pt",weights_only=True,map_location="cpu")
            np.testing.assert_array_equal(model["train"],a)
            pred=predict_hybrid(model,self.e[b],self.h[b],base[b])
            np.testing.assert_allclose(pred,probs[:,b],atol=2e-6)
        np.testing.assert_allclose(probs.sum(2),1,atol=1e-6)
        pred=np.array(LABELS)[probs.mean(0).argmax(1)]
        self.assertAlmostEqual((pred==self.df.emotion).mean(),json.loads((self.out/"metrics.json").read_text())["hybrid"]["accuracy"])
