"""Single-record inference with the same fixed encoders and fold-specific normalization."""
import sys
import numpy as np
import soundfile as sf
import torch
from stage12_train import Net,transform
from stage10 import segments
from stage6_features import LAYERS,load_encoder
from large_features import frames,encoder
from dann_features import embed,encoder as base_encoder


@torch.inference_mode()
def score(bundle,e,h,b):
    model=Net(bool(bundle["config"][0])).eval()
    x=transform(e,h,b,bundle["stats"])
    preds=[]
    for state in bundle["states"]:
        model.load_state_dict(state)
        # No label-dependent angular margin during prediction.
        preds.append(model(*x)[0].softmax(1))
    return torch.stack(preds)


@torch.inference_mode()
def encode_pcm(pcm,large,hubert,base):
    e=segments(frames(large,pcm)).unsqueeze(0)
    x=pcm.astype(np.float32)/32768
    x=(x-x.mean())/np.sqrt(x.var()+1e-7)
    hidden=hubert(torch.from_numpy(x[None,:]),output_hidden_states=True).hidden_states
    h=torch.stack([torch.cat([hidden[k].mean(1),hidden[k].std(1,correction=0)],1) for k in LAYERS],1)
    b=torch.from_numpy(embed(base,pcm))[None,:]
    return e,h,b


@torch.inference_mode()
def single(bundle,pcm):
    e,h,b=encode_pcm(pcm,encoder(),load_encoder(False),base_encoder())
    return score(bundle,e,h,b).mean(0)[0]


if __name__=="__main__":
    torch.set_num_threads(3)
    bundle=torch.load(sys.argv[1],map_location="cpu",weights_only=True)
    pcm,sr=sf.read(sys.argv[2],dtype="int16")
    if sr!=16000 or pcm.ndim!=1 or len(pcm)<3200 or np.ptp(pcm.astype(float))==0:
        raise ValueError("16 kHz mono konuşma kaydı gerekli")
    print(dict(zip(bundle["labels"],single(bundle,pcm).tolist())))
