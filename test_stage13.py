"""Exercise the auxiliary branch with a separate TurEV speaker, never as ITUDB evidence."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from stage13 import dataset, prep, fit, transform, predict
from stage13_itudb import extend, read_audio, mapped
from veri_hazirla import RAW, digest, preprocess


class Integration(unittest.TestCase):
    def test_labels(self):
        for word in ["olağan", "nötr", "bıkkınlık", "korku", "tiksinme"]:
            self.assertIsNone(mapped(word))
        self.assertEqual(mapped("ÖFKE"), "Angry")
        self.assertEqual(mapped("ÜZÜNTÜ"), "Sad")
        self.assertEqual(mapped("mutluluk"), "Happy")
        with self.assertRaises(ValueError):
            mapped("Calm")

    def test_auxiliary(self):
        torch.set_num_threads(3)
        df, data, y, g = dataset()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "manifest.csv"
            rows = []
            for row in df[df.speaker_fold == 6].groupby("emotion").head(1).itertuples():
                x, sr = sf.read(RAW / "Sound Source" / row.emotion / row.name)
                pcm = preprocess(x, sr)
                self.assertEqual(digest(pcm.tobytes()), row.pcm_hash)
                sf.write(root / row.name, pcm, 16000)
                rows.append(dict(audio=row.name, speaker="example",
                                 emotion="neutral" if row.emotion == "Calm" else row.emotion))
            pd.DataFrame(rows).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Tekrarlanan"):
                read_audio(path, df)
            a = np.flatnonzero((g != 6) & (g != 1))
            b = np.flatnonzero(g == 1)
            xx, yy, gg = extend(path, df.iloc[a], tuple(x[a] for x in data), y[a], g[a], root)
            self.assertEqual(len(yy), len(a)+3)
            self.assertFalse(torch.isin(gg[-3:], g[a]).any())
            self.assertEqual(set(yy[-3:].tolist()), {0, 1, 3})
            train, stats = prep(xx, np.arange(len(yy)))
            model = fit(train, yy, gg, "center2", 42)
            probs = predict(model, transform(*(x[b] for x in data), stats))
            np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
