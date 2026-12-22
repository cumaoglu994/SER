"""Tek kayıttan tahmin için Base kuyruğu ve önceki hibrit model."""
import sys
from pathlib import Path
import joblib
import numpy as np
import soundfile as sf
import torch
from stage11 import LABELS,PRIOR
from stage11_features import encoder,extract
from stage11_tune import BaseTail
from stage10_predict import single


@torch.inference_mode()
def predict(out,pcm,speaker=None):
    if speaker is None:
        tag=person="full"
    else:
        from egit import load_data
        person=str(speaker)
        df=load_data()[0]
        k,=df.loc[df.speaker==person,"speaker_fold"].unique()
        tag=str(k)
    state=torch.load(out/f"base_{person}.pt",map_location="cpu",weights_only=True)
    hybrid=torch.load(PRIOR/f"hybrid_{tag}.pt",map_location="cpu",weights_only=True)
    if state["train"]!=hybrid["train"]:
        raise ValueError("Fold mismatch")
    model=BaseTail()
    model.load_state_dict(state["weights"])
    model.eval()
    session,_=encoder()
    act,res,_=extract(session,pcm)
    del session
    z=model(torch.from_numpy(act),torch.from_numpy(res),torch.tensor([len(act)]),
            state["mu"],state["sd"]).numpy()
    p=single(hybrid,pcm).numpy()
    features=np.column_stack([np.log(p[None,:].clip(1e-7,1)),z])
    return joblib.load(out/f"meta_{tag}.joblib")["stack_small"].predict_proba(features)[0]


if __name__=="__main__":
    torch.set_num_threads(3)
    pcm,sr=sf.read(sys.argv[2],dtype="int16")
    if sr!=16000 or pcm.ndim!=1 or len(pcm)<3200 or np.ptp(pcm.astype(float))==0:
        raise ValueError("16 kHz mono konuşma kaydı bekleniyor")
    print(dict(zip(LABELS,predict(Path(sys.argv[1]),pcm))))
