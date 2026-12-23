"""Audit both exploratory follow-up searches using saved scores."""
import json
import numpy as np
import pandas as pd
from stage22 import CACHE,OUT,manifest,LABELS
from verify_stage22 import reroute


def verify(prefix):
    d = manifest()
    y = d.label.to_numpy()
    pred = pd.read_csv(OUT/f'{prefix}_predictions.csv')
    valid = pd.read_csv(OUT/f'{prefix}_inner.csv')
    choices = pd.read_csv(OUT/f'{prefix}_speakers.csv')
    metrics = json.loads((OUT/f'{prefix}.json').read_text())
    assert pred[['name','speaker','emotion']].equals(d[['name','speaker','emotion']])
    assert choices.speaker.tolist()==sorted(d.speaker.unique())
    with np.load(CACHE/f'{prefix}.npz') as f:
        names = f['names'].tolist()
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
        a,b = f['outer'],f['inner']
    assert len(names)==len(set(names))==(92 if prefix=='tune' else 60)
    for j,key in enumerate(names):
        np.testing.assert_array_equal(pred[key],np.array(LABELS)[a[j,:,:4].argmax(1)])
    for i,r in enumerate(choices.itertuples()):
        test = d.speaker.to_numpy()==r.speaker
        assert np.isnan(b[:,i,test]).all() and np.isfinite(b[:,i,~test]).all()
        val = b[:,i][:,~test]
        saved = valid[valid.speaker==r.speaker].set_index('name').loc[names]
        n = np.array([sum(z[:,:4].argmax(1)==y[~test]) for z in val])
        err = np.array([np.mean((z[:,:4]-np.eye(4)[y[~test]])**2) for z in val])
        np.testing.assert_array_equal(n,saved.correct)
        np.testing.assert_allclose(err,saved.mse)
        base = np.lexsort((np.arange(len(names)),err,-n))[0]
        hits = np.array([sum(reroute(val[base,:,:4],z[:,4:])[0]==y[~test]) for z in val])
        np.testing.assert_array_equal(hits,saved.routed_correct)
        expert = hits.argmax()
        assert r.primary==names[base] and r.specialist==names[expert]
        assert r.enabled==(hits[expert]>n[base])
        m = a[base,test,:4]
        post = reroute(m,a[expert,test,4:])[0]
        p = m.argmax(1)
        for key,arr in [('main',p),('always',post),('selected',post if r.enabled else p)]:
            np.testing.assert_array_equal(pred[key][test],np.array(LABELS)[arr])
    for key,stats in metrics.items():
        cm = pd.crosstab(d.emotion,pred[key]).reindex(index=LABELS,columns=LABELS,fill_value=0).to_numpy()
        assert cm.tolist()==stats['confusion'] and cm.trace()==stats['correct'] and cm.sum()==1735
        assert cm[1,2]+cm[2,1]==stats['pair_errors']
        np.testing.assert_allclose(cm.trace()/len(d),stats['accuracy'])
        np.testing.assert_allclose(np.mean(2*cm.diagonal()/(cm.sum(1)+cm.sum(0))),stats['macro_f1'])
        np.testing.assert_allclose(np.mean(cm.diagonal()/cm.sum(1)),stats['uar'])
    print('Verified',prefix,len(names),'candidates')


if __name__=='__main__':
    for prefix in ('tune','original'):
        verify(prefix)
