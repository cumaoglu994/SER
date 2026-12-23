"""Exploratory second pass: nonuniform encoder weights, pooling and ridge."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from stage22 import (CACHE, OUT, LABELS, REF, manifest, representations, cosine, gram, crossfit,
                     select, result, route)

PENALTIES = (.04,.015,.005,.10)
WEIGHTS = {
    'uniform': (1,1,1,1,1),
    'both_emotion': (2,2,1,1,1),
    'base2': (2,1,1,1,1),
    'large2': (1,2,1,1,1),
    'xlsr2': (1,1,1,1,2),
    'xlsr4': (1,1,1,1,4),
    'wavlm2': (1,1,1,2,1),
    'hubert2': (1,1,2,1,1),
    'no_hubert': (1,1,0,1,1),
    'no_wavlm': (1,1,1,0,1),
    'no_xlsr': (1,1,1,1,0),
    'ssl': (1,1,2,2,2),
    'balanced': (2,1,1,1,2)
}


def mixtures(d):
    with np.load(REF/'features.npz') as f:
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
        base = f['base'].astype(float)
    b = cosine(base-base.mean(1,keepdims=True))
    keep = {'large','hubert','wavlm','xlsr'}
    keep.update(m+'_'+s for m in ['wavlm','xlsr'] for s in ['early','middle','late','std'])
    sims = {name:x for name,x in representations(d) if name in keep}
    l,h,w,r = [sims[k] for k in ('large','hubert','wavlm','xlsr')]
    for key,weights in WEIGHTS.items():
        yield key,sum(a*c for a,c in zip(weights,[b,l,h,w,r]))/sum(weights)
    for part in ('early','middle','late','std'):
        wm,xm = sims['wavlm_'+part],sims['xlsr_'+part]
        yield 'both_'+part, (b+l+h+wm+xm)/5
        yield 'xl_'+part, (b+l+h+w+xm)/5
    for key,v in [('mu',base[:,:768]),('sigma',base[:,768:])]:
        yield key, (cosine(v-v.mean(1,keepdims=True))+l+h+w+r)/5


def original_mixtures(d):
    from veri_hazirla import CLEAN
    with np.load(CACHE/'large_original.npz') as f:
        np.testing.assert_array_equal(f['ids'],d.source_hash)
        raw = f['X'].astype(float)
    with np.load(CLEAN/'large_frames.npz') as f:
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
        parts = np.split(f['X'],np.cumsum(f['lengths'])[:-1])
        cleaned = np.stack([np.r_[v.mean(0),v.std(0)] for v in parts])
    with np.load(REF/'features.npz') as f:
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
        base = f['base'].astype(float)
    b = cosine(base-base.mean(1,keepdims=True))
    sims = {name:x for name,x in representations(d) if name in ('hubert','wavlm','xlsr','large')}
    h,w,r = [sims[k] for k in ('hubert','wavlm','xlsr')]
    yield 'uniform',(b+sims['large']+h+w+r)/5
    for tag,v in [('original',raw),('mean',(raw+cleaned)/2)]:
        l = cosine(v-v.mean(1,keepdims=True))
        yield tag+'_large',l
        yield tag+'_triple',(l+h+w)/3
        yield tag+'_all',(b+l+h+w+r)/5
        yield tag+'_ssl',(b+l+2*h+2*w+2*r)/8
        yield tag+'_xl2',(b+l+h+w+2*r)/6
        yield tag+'_base2',(2*b+l+h+w+r)/6
        yield tag+'_emotion',(2*b+2*l+h+w+r)/7


def run(source=mixtures,prefix='tune'):
    d = manifest()
    y,g = d.label.to_numpy(),d.speaker.to_numpy()
    names,outer,inner = [],[],[]
    for key,sim in source(d):
        k = gram(sim)
        for lam in PENALTIES:
            a,b = crossfit(k,y,g,lam)
            outer.append(a)
            inner.append(b)
            names.append(f'{key}_{lam}')
        print('Fitted',key,flush=True)
    outer,inner = np.stack(outer),np.stack(inner)
    z,p,fold,valid = select(d,names,outer,inner)
    frame = d[['name','speaker','emotion']].copy()
    metrics = {}
    for name,pred in [(key,a[:,:4].argmax(1)) for key,a in zip(names,outer)]+[
            ('main',z[:,:4].argmax(1)),('always',route(z[:,:4],z[:,4:])[0]),('selected',p)]:
        frame[name] = np.array(LABELS)[pred]
        metrics[name] = result(y,pred)
    ref = pd.read_csv(OUT/'predictions.csv')
    np.testing.assert_array_equal(frame['uniform_0.04'],ref.all_weak)
    valid.to_csv(OUT/f'{prefix}_inner.csv',index=False)
    frame.to_csv(OUT/f'{prefix}_predictions.csv',index=False)
    fold.to_csv(OUT/f'{prefix}_speakers.csv',index=False)
    (OUT/f'{prefix}.json').write_text(json.dumps(metrics,indent=2)+'\n')
    np.savez(CACHE/f'{prefix}.npz',names=names,outer=outer,inner=inner,ids=d.pcm_hash.to_numpy(str))
    print(fold.to_string(index=False))
    print(metrics['selected'],sorted([(m['correct'],key) for key,m in metrics.items()],reverse=True)[:8])


if __name__=='__main__':
    with threadpool_limits(4):
        import sys
        if '--original' in sys.argv:
            run(original_mixtures,'original')
        else:
            run()
