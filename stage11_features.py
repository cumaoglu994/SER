"""Frozen prefix activations for exact fine-tuning of the last Base FFN projection."""
import gc
import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
from huggingface_hub import hf_hub_download
from dann_features import REPO,REV
from egit import load_data
from veri_hazirla import CLEAN,digest

TAPS=["/blocks.7/mlp/act/Mul_1_output_0","/blocks.7/Add_1_output_0",
      "/blocks.5/norm2/Add_1_output_0","/blocks.3/norm2/Add_1_output_0"]


def encoder():
    m=onnx.load(hf_hub_download(REPO,"emotion2vec_plus_base.onnx",revision=REV,local_files_only=True))
    params={t.name:onnx.numpy_helper.to_array(t).copy() for t in m.graph.initializer
            if t.name in ["blocks.7.norm2.weight","blocks.7.norm2.bias","onnx::MatMul_3643","blocks.7.mlp.fc2.bias"]}
    for tap in TAPS:
        if not any(tap in node.output for node in m.graph.node):
            raise ValueError(tap)
        m.graph.output.append(onnx.helper.make_tensor_value_info(tap,onnx.TensorProto.FLOAT,[1,None,None]))
    payload=m.SerializeToString()
    del m
    gc.collect()
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    return ort.InferenceSession(payload,sess_options=opts,providers=["CPUExecutionProvider"]),params


def extract(session,x):
    h,act,res,l6,l4=session.run(None,{session.get_inputs()[0].name:x.astype(np.float32)[None]/32768})
    if h.shape[1]+10!=act.shape[1]:
        raise ValueError(act.shape)
    def summary(t):
        return np.r_[t.mean(0),t.std(0)]
    return act[0,10:].copy(),res[0,10:].copy(),np.stack([summary(v[0,10:]) for v in (l4,l6)]+[summary(h[0])])


def main():
    df=load_data()[0]
    model,params=encoder()
    data=[]
    for row in df.itertuples():
        x,sr=sf.read(CLEAN/row.audio,dtype="int16")
        if sr!=16000 or digest(x.tobytes())!=row.pcm_hash:
            raise ValueError(row.audio)
        data.append(extract(model,x))
        if len(data)%250==0: print(len(data),flush=True)
    acts,res,stats=zip(*data)
    with np.load(CLEAN/"emotion2vec.npz") as f:
        np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
        np.testing.assert_allclose(np.stack(stats)[:,2],f["X"],atol=2e-5)
    np.savez(CLEAN/"base_ffn.npz",ids=df.pcm_hash.to_numpy(str),act=np.concatenate(acts),
        residual=np.concatenate(res),lengths=list(map(len,acts)),stats=np.stack(stats),**params)


if __name__=="__main__":
    main()
