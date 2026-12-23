"""Reconstruct the independent per-encoder search from fold predictions."""
import json
import numpy as np
import pandas as pd
from stage24_tta import CACHE,OUT,LABELS,manifest,COLS


def verify():
    d = manifest()
    y = d.label.to_numpy()
    pred = pd.read_csv(OUT/'tta_predictions.csv')
    rows = pd.read_csv(OUT/'tta_search.csv')
    chosen = pd.read_csv(OUT/'tta_weights.csv')
    report = json.loads((OUT/'tta.json').read_text())
    assert pred[['name','speaker','emotion']].equals(d[['name','speaker','emotion']])
    assert len(rows)==240 and len(chosen)==12
    with np.load(CACHE/'tta.npz') as f:
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
        outer,inner = f['outer'],f['inner']
    for i,s in enumerate(np.unique(d.speaker)):
        mask = d.speaker.to_numpy()==s
        assert np.isnan(inner[i,mask]).all()
        tab = rows[rows.speaker==s].sort_values('trial')
        w = tab[COLS].to_numpy()
        assert w.min()>=0 and w.max()<=1 and np.all(w[:,:2].sum(1)<=1+1e-9)
        v = np.einsum('ijk,tk->tij',inner[i,~mask],np.column_stack([np.ones(len(w)),w]))
        hits = (v.argmax(2)==y[~mask]).sum(1)
        mse = ((v-np.eye(4)[y[~mask]])**2).mean((1,2))
        np.testing.assert_array_equal(hits,tab.correct)
        np.testing.assert_allclose(mse,tab.mse)
        order = np.lexsort((np.arange(40),mse,-hits))
        for k in (1,5):
            name = f'top{k}'
            weights = w[order[:k]].mean(0)
            np.testing.assert_allclose(weights,chosen[(chosen.speaker==s)&(chosen.method==name)][COLS].iloc[0])
            p = (outer[mask]@np.r_[1.,weights]).argmax(1)
            np.testing.assert_array_equal(np.array(LABELS)[p],pred[name][mask])
    for key,r in report.items():
        matrix = pd.crosstab(d.emotion,pred[key]).loc[LABELS,LABELS].to_numpy()
        assert matrix.tolist()==r['confusion'] and matrix.trace()==r['correct']
        np.testing.assert_allclose(r['accuracy'],matrix.trace()/len(d))
        np.testing.assert_allclose(r['macro_f1'],np.mean(2*matrix.diagonal()/(matrix.sum(0)+matrix.sum(1))))
    print('Verified 240 extra TTA trials and both outputs.')


if __name__=='__main__':
    verify()
