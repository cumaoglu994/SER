"""Build the 12-statement CREMA-D feature cache without modifying the pilot."""
import hashlib
import sys
import numpy as np
import pandas as pd
import soundfile as sf
from threadpoolctl import threadpool_limits
from stage21_data import CACHE, MAP
from stage17 import Recognizer, encode_waveform, combine

EXTRA = CACHE/'expanded'
EXTRA.mkdir(exist_ok=True)


def inventory():
    d = pd.read_csv(CACHE/'manifest.csv')
    assert len(d)==7442 and d.name.is_unique
    valid = d.valid & ~d.pcm.duplicated(False)
    en = d[valid & d.code.isin(MAP)].copy().sort_values('name').reset_index(drop=True)
    en['emotion'] = en.code.map(MAP)
    assert len(en)==3809 and en.speaker.nunique()==91 and en.sentence.nunique()==12
    return en


def blocks(d):
    for actor,g in d.groupby('speaker'):
        ieo = g.sentence.eq('IEO')
        yield CACHE/f'IEO-{actor}.npz',g[ieo]
        yield EXTRA/f'additional-{actor}.npz',g[~ieo]


def extract(shard,parts):
    model = None
    for path,g in blocks(inventory()):
        if g.speaker.iloc[0]%parts!=shard:
            continue
        if not path.exists():
            assert path.parent==EXTRA
            if model is None:
                model = Recognizer(include_examples=False)
                assert model.names==['pad','original'] and model.weight==.5
            rows = []
            for r in g.itertuples():
                file = CACHE/'AudioWAV'/(r.name+'.wav')
                assert hashlib.sha256(file.read_bytes()).hexdigest()==r.sha256
                raw,sr = sf.read(file,always_2d=True)
                b,h = encode_waveform(raw.mean(axis=1),sr,model.names,*model.encoders)
                rows.append(combine(b,h,model.weight))
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp,x=np.vstack(rows),ids=g.sha256.to_numpy(str))
            tmp.replace(path)
            print(path.name,flush=True)
        with np.load(path) as f:
            np.testing.assert_array_equal(f['ids'],g.sha256)
            assert np.isfinite(f['x']).all()


def load(d):
    rows = []
    for path,g in blocks(d):
        with np.load(path) as f:
            np.testing.assert_array_equal(f['ids'],g.sha256)
            if not rows:
                x = np.empty((len(d),f['x'].shape[1]))
            x[g.index] = f['x']
            rows.extend(g.index)
    assert sorted(rows)==list(range(len(d))) and np.isfinite(x).all()
    return x


if __name__=='__main__':
    with threadpool_limits(2):
        extract(*map(int,sys.argv[1:]) if len(sys.argv)>1 else (0,1))
