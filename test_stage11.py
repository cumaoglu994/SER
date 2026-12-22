import unittest
import json
import torch
import numpy as np
import pandas as pd
import soundfile as sf
import joblib
from sklearn.metrics import f1_score,confusion_matrix
from stage11 import BASE,LABELS,read,splits,columns,VARIANTS
from stage11_tune import inputs,init,BaseTail,batch,CLEAN
from stage11_predict import predict
from loso_train import schedule


class TestStage11(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        cls.df,cls.data=inputs()
        cls.out=BASE/"runs/20261222-stage11"
        cls.table=pd.read_csv(cls.out/"predictions.csv")

    def test_partitions(self):
        self.assertEqual(len(list(schedule(self.df))),21)
        people=self.df.speaker.values
        for k,a,b in splits(self.df,"speaker"):
            person=people[b[0]]
            with np.load(self.out/f"inner_{k}.npz") as inner:
                np.testing.assert_array_equal(inner["ids"],a)
                for g in np.unique(people[a]):
                    idx,z=read(self.out,people,[person,g])
                    self.assertFalse(set(people[a][people[a]==g]) & set(people[b]))
                    np.testing.assert_array_equal(inner["z"][people[a]==g],z[people[idx]==g])
            models=joblib.load(self.out/f"meta_{k}.joblib")
            idx,z=read(self.out,people,[person])
            np.testing.assert_array_equal(idx,b)
            for key in VARIANTS:
                p=models[key].predict(columns(key,z))
                np.testing.assert_array_equal(np.array(LABELS)[p],self.table[key].values[b])

    @torch.no_grad()
    def test_tune(self):
        original=init(self.data)
        torch.testing.assert_close(original.pool(*batch(self.data,range(20))),self.data["stats"][:20,2],
                                   atol=1e-4,rtol=1e-4)
        for k,a,b in splits(self.df,"speaker"):
            g=self.df.speaker.iloc[b[0]]
            s=torch.load(self.out/f"base_{g}.pt",weights_only=True,map_location="cpu")
            np.testing.assert_array_equal(s["train"],a)
            model=BaseTail()
            model.load_state_dict(s["weights"])
            model.eval()
            self.assertGreater(model.b.weight.norm().item(),0.)
            self.assertFalse(torch.equal(model.norm.weight,original.norm.weight))
            with np.load(self.out/f"tune_{g}.npz") as f:
                z=model(*batch(self.data,b[:64]),s["mu"],s["sd"])
                np.testing.assert_allclose(f["logits"][:64],z.numpy(),atol=2e-4)

    def test_metrics(self):
        np.testing.assert_array_equal(self.df.name,self.table.name)
        report=json.loads((self.out/"metrics.json").read_text())
        for k,r in report.items():
            p=self.table[k]
            self.assertAlmostEqual(r["accuracy"],(p==self.df.emotion).mean())
            self.assertAlmostEqual(r["macro avg"]["f1-score"],f1_score(self.df.emotion,p,average="macro"))
            np.testing.assert_array_equal(confusion_matrix(self.df.emotion,p,labels=LABELS),
                pd.read_csv(self.out/f"cm_{k}.csv",index_col=0).values)

    def test_audio(self):
        i=0
        pcm,_=sf.read(CLEAN/self.df.audio.iloc[i],dtype="int16")
        p=predict(self.out,pcm,self.df.speaker.iloc[i])
        self.assertEqual(LABELS[p.argmax()],self.table.stack_small.iloc[i])
        self.assertAlmostEqual(p.sum(),1.)
