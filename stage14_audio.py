"""Single raw WAV inference and fold-level verification of stage14_final."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from threadpoolctl import threadpool_limits
from sklearn.metrics import f1_score, confusion_matrix

from stage14_final import combine, gram, train, splits, load_data, LABELS
from stage14_predict import waveform_features, encoder
from stage6_features import load_encoder, LAYERS
from veri_hazirla import preprocess, RAW


@torch.inference_mode()
def encode(path,names,base,hubert):
    x,sr=sf.read(path,always_2d=True)
    return encode_waveform(x.mean(1),sr,names,base,hubert)


@torch.inference_mode()
def encode_waveform(raw,sr,names,base,hubert):
    b=waveform_features(raw,sr,names,base)
    x=preprocess(raw,sr).astype(np.float32)/32768
    x=(x-x.mean())/np.sqrt(x.var()+1e-7)
    h=hubert(torch.from_numpy(x[None]),output_hidden_states=True).hidden_states
    pooled=torch.stack([torch.cat([h[i].mean(1),h[i].std(1,correction=0)],1) for i in LAYERS],1)
    return b[None],pooled.numpy()


def predict(out,model,inputs):
    with np.load(out/"features.npz") as f,np.load(out/(model+".npz")) as m:
        ref=combine(f["base"],f["hubert"],m["weight"])
        query=combine(*inputs,m["weight"])
        return (gram(query,ref,m["gamma"])@m["alpha"]+.25)[0]


def verify(out,encoders):
    report=json.loads((out/"report.json").read_text())
    df=load_data()[0]
    y=df.label.values
    with np.load(out/"features.npz") as f:
        np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
        base,hubert=f["base"],f["hubert"]
    pred=pd.read_csv(out/"predictions.csv")
    np.testing.assert_array_equal(pred.name,df.name)
    np.testing.assert_array_equal(pred.emotion,df.emotion)
    counts=np.zeros(len(df),dtype=int)
    with np.load(out/"scores.npz") as f:
        for t,a,b in splits(df,"speaker"):
            counts[b]+=1
            r=df.iloc[b[0]]
            raw=encode(RAW/"Sound Source"/r.emotion/r["name"],report["views"],*encoders)
            pick=report["choices"][str(t)]
            assert pick["n"]==len(a) and report["weights"][pick["ranking"][0][2]]==pick["weight"]
            for name,w in [("nested",pick["weight"]),("fixed",.3),("0.5",.5)]:
                ref=combine(base[a],hubert[a],w)
                alpha=train(gram(ref,ref,report["gamma"]),y[a],report["ridge"])
                test=combine(base[b],hubert[b],w)
                z=gram(test,ref,report["gamma"])@alpha+.25
                saved=f[name] if name!="0.5" else f["grid"][-1]
                np.testing.assert_allclose(z,saved[b],atol=1e-7)
                np.testing.assert_allclose(gram(combine(*raw,w),ref,report["gamma"])@alpha+.25,z[:1],atol=1e-5)
                np.testing.assert_array_equal(np.array(LABELS)[z.argmax(1)],pred[name].values[b])
            print("Verified",t,flush=True)
    np.testing.assert_array_equal(counts,1)
    for name in ["nested","fixed","0.5"]:
        z=pred[name].map(LABELS.index).values
        m=report["metrics"][name]
        assert m["correct"]==int((z==y).sum())
        np.testing.assert_allclose(m["macro_f1"],f1_score(y,z,average="macro"))
        np.testing.assert_array_equal(m["cm"],confusion_matrix(y,z))
    assert np.isfinite(predict(out,"nested",raw)).all()
    print("Verified records",len(y))


if __name__=="__main__":
    torch.set_num_threads(3)
    out=Path(sys.argv[1])
    with threadpool_limits(2):
        encoders=encoder(),load_encoder(False)
        if sys.argv[2]=="--verify":
            verify(out,encoders)
        else:
            with np.load(out/"nested.npz") as m:
                inputs=encode(sys.argv[2],m["names"],*encoders)
            print(LABELS[predict(out,"nested",inputs).argmax()])
