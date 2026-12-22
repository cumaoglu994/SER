"""Wav2Vec 2.0 ile sıfır dolgusu olmadan katman istatistikleri."""
from pathlib import Path
import os
import time

import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2Model

from egit import load_data
from veri_hazirla import CLEAN, digest

SOURCES = {
    "superb": ("superb/wav2vec2-base-superb-er", "441a7599c3b22107314dcbd9166621c5c83f2cc5"),
    "base": ("facebook/wav2vec2-base", "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8"),
}
LAYERS = [2, 6, 9, 12]


@torch.inference_mode()
def extract(key, df):
    repo, rev = SOURCES[key]
    start = time.monotonic()
    model, info = Wav2Vec2Model.from_pretrained(repo, revision=rev, local_files_only=True,
        use_safetensors=False, output_loading_info=True)
    if info["missing_keys"] or info.get("mismatched_keys"):
        raise ValueError(info)
    model.eval()
    z = np.empty((len(df),len(LAYERS),1536), dtype=np.float32)
    count = 0
    for length, group in df.groupby("samples"):
        for offset in range(0,len(group),24):
            block = group.iloc[offset:offset+24]
            samples = []
            for row in block.itertuples():
                audio,sr = sf.read(CLEAN/row.audio,dtype="int16")
                if sr != 16000 or len(audio) != length or digest(audio.tobytes()) != row.pcm_hash:
                    raise ValueError(row.audio)
                x = audio.astype(np.float32)/32768
                samples.append((x-x.mean())/np.sqrt(x.var()+1e-7))
            h = model(torch.from_numpy(np.stack(samples)),output_hidden_states=True).hidden_states
            for j,k in enumerate(LAYERS):
                z[block.index,j] = torch.cat([h[k].mean(1),h[k].std(1,correction=0)],1).numpy()
            if count//250 != (count+len(block))//250:
                print(key,count+len(block),round(time.monotonic()-start),flush=True)
            count += len(block)
    if count != len(df) or not np.isfinite(z).all():
        raise ValueError("Eksik temsil")
    path = CLEAN/f"wav_{key}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp,X=z,ids=df.pcm_hash.to_numpy(str),layers=LAYERS,repo=repo,revision=rev)
    os.replace(tmp,path)
    print(key,count,round(time.monotonic()-start),flush=True)


if __name__ == "__main__":
    torch.set_num_threads(5)
    data = load_data()[0]
    for name in SOURCES:
        extract(name,data)
