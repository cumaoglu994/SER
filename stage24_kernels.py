"""Per-encoder feature maps for single-utterance multi-kernel ridge."""
from dataclasses import dataclass
import numpy as np
from sklearn.preprocessing import normalize
from stage22 import BASE, CLEAN, REF, CACHE as PREV

CACHE = BASE/'runs/stage24'
OUT = BASE/'tez_asama24'
ENCODERS = ('Base','Large','HuBERT','WavLM','XLSR')


def center(x):
    x = x.astype(float)
    return normalize(x-x.mean(1,keepdims=True))


def layers(x):
    return np.column_stack([normalize(v.astype(float)) for v in x.transpose(1,0,2)])/np.sqrt(x.shape[1])


def rbf(cos):
    return np.exp(-.25*np.maximum(1-cos,0)).astype('float32')


def read(d,path,field='X',idcol='pcm_hash'):
    with np.load(path) as f:
        np.testing.assert_array_equal(f['ids'],d[idcol].to_numpy(str))
        return f[field]


@dataclass
class Branch:
    clean: np.ndarray
    alt: np.ndarray
    cross: np.ndarray
    speed: np.ndarray


def branch(x,raw=None,extra=()):
    k = rbf(x@x.T)
    if raw is None:
        alt = cross = k
    else:
        alt,cross = rbf(raw@raw.T),rbf(raw@x.T)
    speed = sum(rbf(v@x.T) for v in extra)/len(extra) if extra else k
    return Branch(k,alt,cross,speed)


def build(d):
    base = center(read(d,REF/'features.npz','base'))
    def bview(key):
        return center(read(d,CLEAN/f'stage14_{key}.npz'))
    bank = [branch(base,bview('original'),[bview(s) for s in ('fast','slow','short','repeat')])]
    with np.load(CLEAN/'large_frames.npz') as f:
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
        parts = np.split(f['X'],np.cumsum(f['lengths'])[:-1])
        large = center(np.stack([np.r_[a.mean(0),a.std(0)] for a in parts]))
    raw = center(read(d,PREV/'large_original.npz',idcol='source_hash'))
    bank.append(branch(large,raw))
    hub = layers(read(d,REF/'features.npz','hubert'))
    bank.append(branch(hub,extra=[layers(read(d,CLEAN/f'aug_hubert_{s}.npz')) for s in (94,106)]))
    del hub
    for model in ('wavlm','xlsr'):
        x = layers(read(d,PREV/f'{model}.npz'))
        clean = rbf(x@x.T)
        del x
        with np.load(CACHE/f'{model}.npz') as f:
            np.testing.assert_array_equal(f['ids'],d.pcm_hash)
            np.testing.assert_array_equal(f['source'],d.source_hash)
            assert min(f['checks'])>.999
            bank.append(Branch(clean,rbf(f['raw']),rbf(f['cross']),clean))
    return bank


def weighted(bank,w,key):
    out = np.zeros_like(bank[0].clean,dtype=float)
    for b,coef in zip(bank,w):
        out += getattr(b,key)*float(coef)
    return out


def matrices(bank,weights,q,r,speed):
    """Train with clean fraction 1-q, query with 1-r. Fast/slow views use clean support."""
    assert len(weights)==len(bank) and np.isclose(sum(weights),1) and min(weights)>=0
    assert 0<=q<=1 and 0<=r<=1 and 0<=speed<=1 and not (q and speed)
    c = weighted(bank,weights,'clean')
    if not q and not r and not speed:
        return c,c
    cross = weighted(bank,weights,'cross')
    if q:
        alt = weighted(bank,weights,'alt')
        k = (1-q)**2*c+q*(1-q)*(cross+cross.T)+q*q*alt
        query = (1-r)*((1-q)*c+q*cross.T)+r*((1-q)*cross+q*alt)
    else:
        k = c
        query = (1-r)*c+r*cross
        if speed:
            query = (1-speed)*query+speed*weighted(bank,weights,'speed')
    return k,query
