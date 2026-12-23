"""Untrimmed WavLM and XLS-R utterances. Persist only pairwise cosines."""
from collections import defaultdict
import gc
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from stage22_features import encoder, encode, LAYERS, MODELS
from stage22 import manifest, CACHE as PREV, BASE
from veri_hazirla import RAW, digest

CACHE = BASE/'runs/stage24'


def original(row):
    x,sr = sf.read(RAW/'Sound Source'/row.emotion/row.name)
    assert digest(x.tobytes())==row.source_hash and sr==44100
    x = resample_poly(x,160,441).astype('float32')
    x = np.pad(x,(0,(-len(x))%320))
    return (x-x.mean())/np.sqrt(x.var()+1e-7)


def run(key):
    d = manifest()
    model = encoder(key)
    batches = defaultdict(list)
    for row in d.itertuples():
        x = original(row)
        batches[len(x)].append((row.Index,x))
    data = np.full((len(d),len(LAYERS),2048),np.nan,np.float32)
    count = 0
    for length,items in sorted(batches.items()):
        for i in range(0,len(items),20):
            ids,wavs = zip(*items[i:i+20])
            data[list(ids)] = encode(model,np.stack(wavs))
            if count//300!=(count+len(ids))//300:
                print(key,count+len(ids),flush=True)
            count += len(ids)
    assert np.isfinite(data).all() and count==len(d)
    checks = []
    for _,g in d.groupby('speaker'):
        idx = g.index[0]
        z = encode(model,original(next(g.itertuples()))[None])[0]
        checks.append(float((normalize(z)*normalize(data[idx])).sum(1).min()))
    assert min(checks)>.999
    del model,batches
    gc.collect()
    with np.load(PREV/(key+'.npz')) as f:
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
        np.testing.assert_array_equal(f['layers'],LAYERS)
        assert str(f['sha'])==MODELS[key][1]
        clean = f['X']
    raw = np.zeros((len(d),len(d)))
    cross = np.zeros_like(raw)
    for i in range(len(LAYERS)):
        r = normalize(data[:,i].astype(float))
        c = normalize(clean[:,i].astype(float))
        raw += r@r.T/len(LAYERS)
        cross += r@c.T/len(LAYERS)
    tmp = CACHE/(key+'.tmp.npz')
    np.savez(tmp,ids=d.pcm_hash.to_numpy(str),source=d.source_hash.to_numpy(str),
             checks=checks,raw=raw.astype('float32'),cross=cross.astype('float32'))
    tmp.replace(CACHE/(key+'.npz'))
    print(key,count,min(checks),flush=True)


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(5)
    with threadpool_limits(5):
        for key in ('xlsr','wavlm'):
            if not (CACHE/(key+'.npz')).exists():
                run(key)
                gc.collect()
