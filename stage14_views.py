"""Single utterance views for frozen emotion2vec+ Base."""
import sys
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from dann_features import encoder, embed
from egit import load_data
from veri_hazirla import CLEAN, RAW, digest

VIEWS = ("pad", "slow", "fast", "original", "repeat")


def view(name, pcm, raw=None):
    if name == "short":
        return np.pad(pcm, 800)
    if name == "original":
        return np.rint(resample_poly(raw,160,441)*32767).clip(-32768,32767).astype("int16")
    if name == "repeat":
        return np.tile(np.pad(pcm, 640), 2)
    if name != "pad":
        pcm = resample_poly(pcm.astype(float), 100, {"slow":90, "fast":110}[name])
    return np.pad(pcm, 2400)


def generate(names):
    df = load_data()[0]
    session = encoder()
    for name in names:
        rows = []
        for row in df.itertuples():
            pcm, sr = sf.read(CLEAN/row.audio, dtype="int16")
            if sr != 16000 or digest(pcm.tobytes()) != row.pcm_hash:
                raise ValueError(row.name)
            raw = None
            if name == "original":
                raw, sr = sf.read(RAW/"Sound Source"/row.emotion/row.name)
                if sr != 44100 or digest(raw.tobytes()) != row.source_hash:
                    raise ValueError(row.name)
            rows.append(embed(session, view(name, pcm, raw)))
        np.savez(CLEAN/f"stage14_{name}.npz", X=np.stack(rows), ids=df.pcm_hash.to_numpy(str))
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    generate(sys.argv[1:] or VIEWS)
