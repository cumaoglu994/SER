"""Her orijinal için iki sabit dönüşüm. Kat ayrımı her zaman kaynak kayda göre."""
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from egit import load_data
from veri_hazirla import CLEAN, digest, SEED
from stage6_features import load_encoder, LAYERS

FACTORS = [94,106]


@torch.inference_mode()
def extract(df,wav):
    model = load_encoder(wav)
    layers = [2,6,9,12] if wav else LAYERS
    tag = "wav" if wav else "hubert"
    for speed in FACTORS:
        result = np.empty((len(df),len(layers),1536),dtype=np.float32)
        count = 0
        for length,group in df.groupby("samples"):
            for start in range(0,len(group),24):
                block = group.iloc[start:start+24]
                xs = []
                for i,row in block.iterrows():
                    x,sr = sf.read(CLEAN/row.audio,dtype="int16")
                    if sr!=16000 or digest(x.tobytes())!=row.pcm_hash:
                        raise ValueError(row.audio)
                    x = resample_poly(x.astype(np.float32)/32768,100,speed)
                    rng = np.random.default_rng([SEED,speed,i])
                    noise = rng.standard_normal(len(x)).astype(np.float32)
                    x += noise * (np.linalg.norm(x)/np.linalg.norm(noise)*10**(-30/20))
                    xs.append((x-x.mean())/np.sqrt(x.var()+1e-7))
                h = model(torch.from_numpy(np.stack(xs)),output_hidden_states=True).hidden_states
                for j,k in enumerate(layers):
                    result[block.index,j] = torch.cat([h[k].mean(1),h[k].std(1,correction=0)],1).numpy()
                count += len(block)
        if count!=len(df) or not np.isfinite(result).all():
            raise ValueError(tag)
        np.savez(CLEAN/f"aug_{tag}_{speed}.npz",X=result,ids=df.pcm_hash.to_numpy(str),layers=layers,speed=speed)
        print(tag,speed,count,flush=True)


if __name__=="__main__":
    torch.set_num_threads(5)
    df = load_data()[0]
    for wav in [True,False]:
        extract(df,wav)
