"""Yerel 16 kHz kayıtlardan bağımsız emotion2vec+ Base temsilleri."""
import numpy as np
import onnxruntime as ort
import soundfile as sf
from huggingface_hub import hf_hub_download
from egit import load_data
from veri_hazirla import CLEAN,digest

REPO="pankotaro/emotion2vec-plus-base-onnx"
REV="334d4376993c381f059cc36d2c6ed05cbfec5ca1"


def encoder():
    path=hf_hub_download(REPO,"emotion2vec_plus_base.onnx",revision=REV,local_files_only=True)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    opts.inter_op_num_threads=1
    return ort.InferenceSession(path,sess_options=opts,providers=["CPUExecutionProvider"])


def embed(session,pcm):
    x=pcm.astype(np.float32).reshape(1,-1)/32768
    h=session.run(None,{session.get_inputs()[0].name:x})[0][0]
    if h.ndim!=2 or h.shape[-1]!=768 or not np.isfinite(h).all():
        raise ValueError(h.shape)
    return np.r_[h.mean(0),h.std(0)]


if __name__=="__main__":
    df=load_data()[0]
    session=encoder()
    X=[]
    for row in df.itertuples():
        pcm,sr=sf.read(CLEAN/row.audio,dtype="int16")
        if sr!=16000 or digest(pcm.tobytes())!=row.pcm_hash:
            raise ValueError(row.audio)
        X.append(embed(session,pcm))
        if len(X)%300==0:
            print(len(X),flush=True)
    np.savez(CLEAN/"emotion2vec.npz",X=np.stack(X),ids=df.pcm_hash.to_numpy(str),repo=REPO,revision=REV)
