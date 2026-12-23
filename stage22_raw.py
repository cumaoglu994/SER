"""Pool untrimmed Emotion2Vec+ Large alongside the cached cleaned version."""
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from stage22 import CACHE,manifest
from veri_hazirla import RAW,digest
from large_features import encoder,frames,REV


def run():
    d = manifest()
    session = encoder()
    blocks = []
    for start in range(0,len(d),100):
        part = CACHE/f'raw-{start}.npz'
        rows = d.iloc[start:start+100]
        if not part.exists():
            pooled = []
            for row in rows.itertuples():
                x,sr = sf.read(RAW/'Sound Source'/row.emotion/row.name)
                assert sr==44100 and digest(x.tobytes())==row.source_hash
                pcm = np.rint(resample_poly(x,16000,sr)*32767).clip(-32768,32767).astype('int16')
                h = frames(session,pcm)
                pooled.append(np.r_[h.mean(0),h.std(0)])
            tmp = part.with_suffix('.tmp.npz')
            np.savez(tmp,X=np.stack(pooled),ids=rows.source_hash.to_numpy(str),revision=REV)
            tmp.replace(part)
        with np.load(part) as f:
            np.testing.assert_array_equal(f['ids'],rows.source_hash)
            assert str(f['revision'])==REV
            blocks.append(f['X'])
        print(start+len(rows),flush=True)
    x = np.vstack(blocks)
    assert x.shape==(1735,2048) and np.isfinite(x).all()
    np.savez(CACHE/'large_original.npz',X=x,ids=d.source_hash.to_numpy(str),revision=REV)


if __name__=='__main__':
    run()
