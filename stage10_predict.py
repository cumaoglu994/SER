"""Single-record prediction for 16 kHz mono speech."""
import sys
import numpy as np
import soundfile as sf
import torch
from large_features import encoder,frames
from stage6_features import LAYERS,load_encoder
from stage10 import segments,predict


@torch.inference_mode()
def single(bundle,pcm):
    e=segments(frames(encoder(),pcm)).unsqueeze(0)
    x=pcm.astype(np.float32)/32768
    x=(x-x.mean())/np.sqrt(x.var()+1e-7)
    hidden=load_encoder(False)(torch.from_numpy(x[None,:]),output_hidden_states=True).hidden_states
    h=torch.stack([torch.cat([hidden[k].mean(1),hidden[k].std(1,correction=0)],dim=1)
                   for k in LAYERS],dim=1)
    if bundle["mode"]=="hybrid":
        from dann_features import embed,encoder as base_encoder
        from stage10_hybrid import predict_hybrid
        b=torch.from_numpy(embed(base_encoder(),pcm))[None,:]
        return predict_hybrid(bundle,e,h,b).mean(0)[0]
    return predict(bundle,e,h).mean(0)[0]


if __name__=="__main__":
    torch.set_num_threads(3)
    bundle=torch.load(sys.argv[1],map_location="cpu",weights_only=True)
    pcm,sr=sf.read(sys.argv[2],dtype="int16")
    if sr!=16000 or pcm.ndim!=1 or len(pcm)<3200 or np.ptp(pcm.astype(float))==0:
        raise ValueError("16 kHz mono konuşma kaydı gerekli")
    p=single(bundle,pcm)
    print(dict(zip(bundle["labels"],p.tolist())))
