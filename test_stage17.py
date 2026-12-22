"""Run locally without microphone access or a web server."""
import io
import unittest
from statistics import median
import numpy as np
import pandas as pd
import soundfile as sf
from stage17 import Recognizer,SAMPLES,BASE,LABELS,OUT
from stage14_audio import encode,predict


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Recognizer()

    def test_example_predictions(self):
        df=pd.read_csv(BASE/'runs/stage14-selection/predictions.csv').set_index('name')
        self.assertEqual(len(self.model.examples),8)
        times=[]
        for key,path in SAMPLES.items():
            r=self.model.sample(key)
            self.assertEqual(df.loc[path.name,'speaker'],1984)
            self.assertEqual(LABELS[r['winner']],df.loc[path.name,'predicted'])
            self.assertTrue(r['heldout'])
            times.append(r['ms'])
        print('Sekiz örnek, medyan model süresi (ms)',median(times))

    def test_file_equivalence(self):
        path=SAMPLES['sevgi-0']
        a=encode(path,self.model.names,*self.model.encoders)
        expected=predict(OUT,'nested',a)
        x,sr=sf.read(io.BytesIO(path.read_bytes()))
        result=self.model.analyze(x,sr)
        np.testing.assert_allclose(result['scores'],expected,atol=1e-6)
        self.assertFalse(result['heldout'])

    def test_invalid(self):
        for x in (np.zeros(16000),np.zeros(200),np.ones(96001),np.full(16000,np.nan)):
            with self.assertRaises(ValueError):
                self.model.analyze(x,16000)


if __name__=='__main__': unittest.main()
