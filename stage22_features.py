"""Frozen WavLM Large / XLS-R 300M layer statistics on the verified 16 kHz inputs."""
import hashlib
import os
import sys
from time import monotonic

os.environ['HF_HUB_OFFLINE'] = '1'
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from transformers import WavLMModel, Wav2Vec2Model
from veri_hazirla import BASE, CLEAN, digest

CACHE = BASE/'runs/stage22'
LAYERS = (3,6,9,12,15,18,21,24)
MODELS = {
    'wavlm': (WavLMModel,'fdee460e529396ddb2f8c8e8ce0ad74cfb747b726bc6f612e666c7c1e1963c9d'),
    'xlsr': (Wav2Vec2Model,'d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0'),
}


def encoder(name):
    cls,sha = MODELS[name]
    with (CACHE/name/'pytorch_model.bin').open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
            raise ValueError('Model checksum mismatch: '+name)
    m,info = cls.from_pretrained(CACHE/name,local_files_only=True,use_safetensors=False,
                                  output_loading_info=True,attn_implementation='eager')
    for k in ('missing_keys','mismatched_keys','error_msgs'):
        if info.get(k):
            raise RuntimeError(info)
    print('Unused checkpoint entries:',info.get('unexpected_keys'),flush=True)
    return m.eval().requires_grad_(False)


def waveform(row):
    raw,sr = sf.read(CLEAN/row.audio,dtype='int16')
    assert sr==16000 and len(raw)==row.samples and digest(raw.tobytes())==row.pcm_hash
    x = raw.astype(np.float32)/32768
    return (x-x.mean())/np.sqrt(x.var()+1e-7)


@torch.inference_mode()
def encode(model,batch):
    out = model(torch.from_numpy(batch),output_hidden_states=True)
    h = out.hidden_states
    assert len(h)==25 and h[-1].shape[-1]==1024
    stats = torch.stack([torch.cat([h[i].mean(1),h[i].std(1,correction=0)],1) for i in LAYERS],1)
    return stats.numpy()


def extract(name):
    d = pd.read_csv(CLEAN/'manifest.csv')
    assert len(d)==1735 and d.pcm_hash.is_unique
    model = encoder(name)
    begin = monotonic()
    x = np.full((len(d),len(LAYERS),2048),np.nan,dtype=np.float32)
    count = 0
    # No padding or attention across recordings. Each batch has one duration.
    for length,g in d.groupby('samples'):
        for i in range(0,len(g),24):
            group = g.iloc[i:i+24]
            batch = np.stack([waveform(r) for r in group.itertuples()])
            x[group.index] = encode(model,batch)
            if count//250!=(count+len(group))//250:
                print(name,count+len(group),round(monotonic()-begin,1),flush=True)
            count += len(group)
    assert count==len(d) and np.isfinite(x).all()
    # Compare several independently encoded utterances against their batch results.
    checks = []
    for _,g in d.groupby('speaker'):
        idx = g[g.samples.isin(d.samples.value_counts().head(10).index)].index[0]
        single = encode(model,waveform(d.iloc[idx])[None])[0]
        cos = np.sum(single*x[idx],1)/(np.linalg.norm(single,axis=1)*np.linalg.norm(x[idx],axis=1))
        checks.append(float(cos.min()))
    assert min(checks)>.999, checks
    tmp = CACHE/(name+'.tmp.npz')
    np.savez(tmp,X=x,ids=d.pcm_hash.to_numpy(str),layers=LAYERS,sha=MODELS[name][1],checks=checks)
    tmp.replace(CACHE/(name+'.npz'))
    print(name,count,'minimum cosine',min(checks),flush=True)


if __name__=='__main__':
    torch.set_num_threads(5)
    for name in sys.argv[1:] or MODELS:
        extract(name)
