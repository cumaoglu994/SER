"""Training-only ITUDB records, aligned by an explicit CSV manifest."""
import unicodedata
import numpy as np
import pandas as pd
import soundfile as sf
import torch

from stage10 import LABELS
from veri_hazirla import digest, preprocess

WORDS = {
    "Happy": "mutluluk mutlu sevinç happy happiness joy",
    "Angry": "öfke öfkeli kızgınlık kızgın angry anger",
    "Sad": "üzüntü üzgün sad sadness",
    None: "olağan nötr neutral normal bıkkınlık boredom bored korku fear tiksinme disgust",
}


def mapped(text):
    key = unicodedata.normalize("NFC", text.strip()).replace("İ", "i").replace("I", "ı").lower()
    for label, words in WORDS.items():
        if key in words.split():
            return label
    raise ValueError(f"Bilinmeyen ITUDB etiketi: {text}")


def read_audio(path, df):
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    for field in ["audio", "speaker", "emotion"]:
        rows[field] = rows[field].str.strip()
        if (rows[field] == "").any():
            raise ValueError(f"Eksik alan: {field}")
    if rows.audio.duplicated().any():
        raise ValueError("Yinelenen ses yolu")
    rows["target"] = rows.emotion.map(mapped)
    if set(rows.target.dropna()) != {"Happy", "Sad", "Angry"}:
        raise ValueError("Ortak üç sınıf da gerekli")
    seen = set(df.source_hash) | set(df.pcm_hash)
    clips = []
    root = path.resolve().parent
    for i, row in rows.dropna(subset=["target"]).iterrows():
        audio = (root / row.audio).resolve()
        if not audio.is_relative_to(root):
            raise ValueError(row.audio)
        x, sr = sf.read(audio, always_2d=True)
        mono = x.mean(axis=1)
        pcm = preprocess(mono, sr)
        if len(pcm) < 3200 or np.ptp(pcm.astype(float)) == 0:
            raise ValueError(row.audio)
        hashes = {digest(mono.tobytes()), digest(pcm.tobytes())}
        if sr == 16000:
            hashes.add(digest(np.rint(mono*32768).clip(-32768,32767).astype("int16").tobytes()))
        if hashes & seen:
            raise ValueError(f"Tekrarlanan kayıt: {row.audio}")
        seen.update(hashes)
        rows.loc[i, "pcm_hash"] = digest(pcm.tobytes())
        clips.append(pcm)
    return rows, clips


def extend(path, df, data, y, g, out):
    rows, clips = read_audio(path, df)
    used = rows.dropna(subset=["target"]).copy()
    used["group"] = pd.factorize(used.speaker, sort=True)[0] + int(g.max()) + 1
    rows["group"] = used.group
    rows.to_csv(out / "itudb_audit.csv", index=False)
    print("ITUDB", used.target.value_counts().to_dict(), used.speaker.nunique(), flush=True)
    from stage12_predict import encode_pcm, encoder, load_encoder, base_encoder
    encoders = encoder(), load_encoder(False), base_encoder()
    features = [encode_pcm(pcm, *encoders) for pcm in clips]
    combined = tuple(torch.cat([original, *items]) for original, items in zip(data, zip(*features)))
    if not all(torch.isfinite(x).all() and len(x) == len(df)+len(used) for x in combined):
        raise ValueError("Geçersiz özellik")
    return (combined, torch.cat([y, torch.tensor(used.target.map(LABELS.index).values)]),
            torch.cat([g, torch.tensor(used.group.values)]))
