import unittest

import numpy as np
import soundfile as sf

from egit import load_data, splits
from veri_hazirla import CLEAN, RAW, digest, preprocess, EMOTIONS


class TestTez(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.X, cls.columns, _ = load_data()

    def test_features(self):
        self.assertEqual(self.X.shape, (1735, 1582))
        self.assertTrue(np.isfinite(self.X).all())
        self.assertFalse(set(self.columns) & {"id", "name", "class", "emotion", "label", "speaker"})

    def test_audio(self):
        self.assertEqual(len(list((CLEAN / "audio").glob("*.wav"))), 1735)
        for row in self.df.itertuples():
            original, rate = sf.read(RAW / "Sound Source" / row.emotion / row.name)
            self.assertEqual(rate, 44100)
            self.assertEqual(digest(original.tobytes()), row.source_hash)
            self.assertEqual(list(EMOTIONS)[row.label], row.emotion)
            y, sr = sf.read(CLEAN / row.audio, dtype="int16")
            self.assertEqual((sr, y.shape), (16000, (row.samples,)))
            self.assertEqual(digest(y.tobytes()), row.pcm_hash)
            self.assertTrue(0 < abs(y.astype(int)).max() < 32767)

    def test_folds(self):
        for protocol in ("record", "speaker"):
            seen = []
            for _, train, test in splits(self.df, protocol):
                self.assertEqual(len(train) + len(test), 1735)
                self.assertEqual(set(self.df.emotion.iloc[train]), set(EMOTIONS))
                if protocol == "record":
                    self.assertEqual(len(test), 347)
                else:
                    self.assertEqual(self.df.speaker.iloc[test].nunique(), 1)
                seen.extend(test)
            self.assertEqual(sorted(seen), list(range(1735)))

    def test_leak_detection(self):
        corrupt = self.df.copy()
        corrupt.loc[corrupt.speaker_fold == 2, "speaker"] = corrupt.speaker.iloc[0]
        with self.assertRaises(ValueError):
            list(splits(corrupt, "speaker"))

    def test_silence(self):
        with self.assertRaises(ValueError):
            preprocess(np.zeros(44100))
