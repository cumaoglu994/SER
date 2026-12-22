"""Extract time sequences from the frozen emotion2vec+ Large encoder."""
from pathlib import Path
import time
import gc
import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
from huggingface_hub import hf_hub_download
from egit import load_data
from veri_hazirla import CLEAN,digest

REPO="Voldorn/emotion2vec-plus-large-onnx"
REV="cdcbc0964e2fa3092f79937287d4222056bc12fc"


def encoder():
    path=hf_hub_download(REPO,"emotion2vec_plus_large.onnx",revision=REV,local_files_only=True)
    model=onnx.load(path)
    nodes=model.graph.node
    mean=next(n for n in reversed(nodes) if n.op_type=="ReduceMean")
    model.graph.output.append(onnx.helper.make_tensor_value_info(mean.input[0],onnx.TensorProto.FLOAT,[1,None,None]))
    payload=model.SerializeToString()
    del model,nodes,mean
    gc.collect()
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=5
    opts.inter_op_num_threads=1
    return ort.InferenceSession(payload,sess_options=opts,providers=["CPUExecutionProvider"])


def frames(session,pcm):
    x=pcm.astype(np.float32).reshape(1,-1)/32768
    probs,h=session.run(None,{session.get_inputs()[0].name:x})
    if h.ndim!=3 or h.shape[0]!=1 or h.shape[2]!=1024 or not np.isfinite(h).all():
        raise ValueError(h.shape)
    return h[0].astype("float32")


def main():
    df=load_data()[0]
    session=encoder()
    start=time.monotonic()
    values=[]
    for row in df.itertuples():
        x,sr=sf.read(CLEAN/row.audio,dtype="int16")
        if sr!=16000 or digest(x.tobytes())!=row.pcm_hash:
            raise ValueError(row.audio)
        values.append(frames(session,x))
        if len(values) in [1,20] or len(values)%200==0:
            print(len(values),values[-1].shape,round(time.monotonic()-start,2),flush=True)
    np.savez(CLEAN/"large_frames.npz",X=np.concatenate(values),lengths=list(map(len,values)),
             ids=df.pcm_hash.to_numpy(str),repo=REPO,revision=REV)


if __name__=="__main__":
    main()
