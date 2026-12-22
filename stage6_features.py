"""Wav2Vec 11. blok çıktıları ve HuBERT katman özetleri."""
import sys
import numpy as np
import soundfile as sf
import torch
from transformers import HubertModel, Wav2Vec2Model
from egit import load_data
from veri_hazirla import CLEAN, digest
from wav_features import SOURCES

HUBERT = ("facebook/hubert-base-ls960","dba3bb02fda4248b6e082697eee756de8fe8aa8a")
WAV = SOURCES["base"]
LAYERS = [2,4,6,9,12]


def load_encoder(wav):
    cls = Wav2Vec2Model if wav else HubertModel
    name,rev = WAV if wav else HUBERT
    m,info = cls.from_pretrained(name,revision=rev,local_files_only=True,use_safetensors=False,
                                 output_loading_info=True,attn_implementation="sdpa")
    if info["missing_keys"] or info.get("mismatched_keys"):
        raise RuntimeError(info)
    return m.eval().requires_grad_(False)


@torch.inference_mode()
def extract(wav):
    df = load_data()[0]
    m = load_encoder(wav)
    result = [None]*len(df)
    n = 0
    for length,g in df.groupby("samples"):
        for i in range(0,len(g),24):
            b = g.iloc[i:i+24]
            xs = []
            for row in b.itertuples():
                x,sr = sf.read(CLEAN/row.audio,dtype="int16")
                if sr!=16000 or len(x)!=length or digest(x.tobytes())!=row.pcm_hash:
                    raise ValueError(row.audio)
                x = x.astype(np.float32)/32768
                xs.append((x-x.mean())/np.sqrt(x.var()+1e-7))
            h = m(torch.from_numpy(np.stack(xs)),output_hidden_states=True).hidden_states
            if wav:
                values = h[11].numpy()
            else:
                values = torch.stack([torch.cat((h[k].mean(1),h[k].std(1,correction=0)),1)
                                      for k in LAYERS],1).numpy()
            for idx,v in zip(b.index,values):
                result[idx] = v.copy()
            if n//400!=(n+len(b))//400:
                print("wav" if wav else "hubert",n+len(b),flush=True)
            n += len(b)
    ids = df.pcm_hash.to_numpy(str)
    if wav:
        np.savez(CLEAN/"wav11.npz",frames=np.concatenate(result),lengths=list(map(len,result)),ids=ids,source=WAV)
    else:
        np.savez(CLEAN/"hubert.npz",X=np.stack(result),layers=LAYERS,ids=ids,source=HUBERT)


if __name__=="__main__":
    torch.set_num_threads(5)
    for name in sys.argv[1:] or ["wav","hubert"]:
        extract(name=="wav")
