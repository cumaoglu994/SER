"""TurEV-DB için doğrulanmış sesler, hazır öznitelikler ve sabit dış katlar."""
from pathlib import Path
import hashlib
import json
import tempfile

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedKFold

BASE = Path(__file__).resolve().parent
RAW = BASE / "data/raw/TurEV-DB"
CLEAN = BASE / "data/clean"
EMOTIONS = {"Happy": "mt", "Sad": "hl", "Calm": "sk", "Angry": "kz"}
SEED = 42


def digest(data):
    return hashlib.sha256(data).hexdigest()


def preprocess(x, sample_rate=44100):
    if not len(x) or not np.isfinite(x).all() or np.ptp(x) == 0:
        raise ValueError("Boş, sabit veya geçersiz ses")
    y = resample_poly(x, 16000, sample_rate)
    # 20 ms çerçeve, 10 ms adım. En yüksek RMS değerinin 40 dB altı.
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, 160), 320)[::160]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = np.flatnonzero(rms > rms.max() * 0.01)
    y = y[max(0, active[0]*160 - 160):active[-1]*160 + 160]
    gain = min(0.1 / np.sqrt(np.mean(y*y)), 0.99 / np.max(np.abs(y)))
    return np.rint(y * gain * 32767).astype("int16")


def features(df):
    tables = []
    for emotion in EMOTIONS:
        table = pd.read_csv(RAW / "Extracted CSV" / (emotion.lower() + ".csv"))
        table["emotion"] = emotion
        tables.append(table)
    data = pd.concat(tables).drop(columns=["id", "class"])
    joined = df[["name", "emotion"]].merge(data, how="left", validate="one_to_one")
    X = joined.drop(columns=["name", "emotion"])
    if len(data) != len(df) or X.shape != (1735, 1582) or not np.isfinite(X.values).all() or X.duplicated().any():
        raise ValueError("Hazır özellik eşleşmesi veya benzersizlik kontrolü başarısız")
    return X


def prepare(out):
    (out / "audio").mkdir()
    rows = []
    for path in sorted((RAW / "Sound Source").glob("*/*.wav")):
        speaker, code, word = path.stem.split("_", 2)
        emotion = path.parent.name
        if code != EMOTIONS[emotion] or not speaker.isdigit():
            raise ValueError(path)
        x, sr = sf.read(path)
        if sr != 44100 or x.ndim != 1:
            raise ValueError(path)
        y = preprocess(x)
        key = digest(x.tobytes())
        audio = "audio/" + key + ".wav"
        sf.write(out / audio, y, 16000, subtype="PCM_16")
        rows.append(dict(name=path.name, speaker=speaker, word_raw=word,
                         word_group="ogul" if word == "ogul1" else word,
                         emotion=emotion, label=list(EMOTIONS).index(emotion),
                         source_hash=key, pcm_hash=digest(y.tobytes()), audio=audio,
                         samples=len(y)))
    df = pd.DataFrame(rows)
    for column in ["name", "source_hash", "pcm_hash"]:
        if len(df) != 1735 or not df[column].is_unique:
            raise ValueError(f"Kayıt sayısı veya tekrar hatası: {column}")
    if df.speaker.nunique() != 6 or df.word_group.nunique() != 82:
        raise ValueError("Beklenmeyen konuşmacı veya sözcük grubu")
    df["speaker_fold"] = pd.factorize(df.speaker, sort=True)[0] + 1
    df["record_fold"] = 0
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for fold, (_, test) in enumerate(cv.split(df, df.emotion), 1):
        df.loc[test, "record_fold"] = fold
    X = features(df)
    np.savez_compressed(out / "opensmile.npz", X=X.values, columns=X.columns.to_numpy(str),
                        ids=df.source_hash.to_numpy(str))
    df.to_csv(out / "manifest.csv", index=False)
    report = dict(records=len(df), counts=df.emotion.value_counts().to_dict(),
                  seed=SEED, features=X.shape[1], raw_words=df.word_raw.nunique(),
                  word_groups=df.word_group.nunique(), speaker_counts=pd.crosstab(
                      df.speaker, df.emotion).to_dict("index"),
                  files={f: digest((out / f).read_bytes()) for f in ["manifest.csv", "opensmile.npz"]})
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    if CLEAN.exists():
        raise SystemExit("data/clean zaten var. Yeniden üretmeden önce dizini arşivleyin.")
    with tempfile.TemporaryDirectory(dir=CLEAN.parent) as temp:
        out = Path(temp) / "clean"
        out.mkdir()
        prepare(out)
        out.rename(CLEAN)
