"""Reconstruct search choices, direct outer solves and metrics from stage 24 artifacts."""
import json
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from stage24 import (PAIRS, ENCODERS, FIXED, TRIALS, CACHE, OUT, PREVIOUS, LABELS,
                     initial, propose, decode, build, manifest, matrices, aligned)


def solve_direct(bank,params,y,a,b,classes=(0,1,2,3)):
    w,lam,q,r,s = params
    k,query = matrices(bank,w,q,r,s)
    train = a[np.isin(y[a],classes)]
    prior = 1/len(classes)
    reg = k[np.ix_(train,train)]+lam*np.eye(len(train))
    targets = np.eye(4)[y[train]][:,classes]-prior
    return query[np.ix_(b,train)]@cho_solve(cho_factor(reg),targets)+prior


def verify():
    d = manifest()
    y,g = d.label.to_numpy(),d.speaker.to_numpy()
    bank = build(d)
    pred = pd.read_csv(OUT/'predictions.csv')
    metrics = json.loads((OUT/'metrics.json').read_text())
    scores = pd.read_csv(OUT/'scores.csv').set_index('method')
    assert pred[['name','speaker','emotion']].equals(d[['name','speaker','emotion']])
    assert pred.stage22.equals(pd.read_csv(PREVIOUS/'predictions.csv').nested)
    assert metrics['labels']==LABELS
    for key,row in metrics['results'].items():
        cm = pd.crosstab(d.emotion,pred[key]).reindex(index=LABELS,columns=LABELS,fill_value=0).to_numpy()
        assert cm.tolist()==row['confusion'] and cm.sum()==1735
        expected = dict(n=len(y),correct=cm.trace(),accuracy=cm.trace()/len(y),
                        macro_f1=np.mean(2*cm.diagonal()/(cm.sum(1)+cm.sum(0))),
                        uar=np.mean(cm.diagonal()/cm.sum(1)),pair_errors=cm[1,2]+cm[2,1])
        for k,v in expected.items():
            np.testing.assert_allclose([row[k],scores.at[key,k]],v)
    search = pd.read_csv(OUT/'search.csv')
    pairs = pd.read_csv(OUT/'specialists.csv')
    choices = pd.read_csv(OUT/'speakers.csv')
    assert len(search)==6*TRIALS and len(pairs)==12 and choices.speaker.tolist()==sorted(set(g))
    with np.load(CACHE/'scores.npz') as f:
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
        for i,choice in enumerate(choices.itertuples()):
            s = choice.speaker
            a,b = np.flatnonzero(g!=s),np.flatnonzero(g==s)
            assert not set(g[a])&set(g[b]) and len(a)==choice.inner_n and len(b)==choice.n
            v,query,hist = f[f'val_{s}'],f[f'query_{s}'],f[f'history_{s}']
            rows = search[search.speaker==s].sort_values('trial')
            assert rows.trial.tolist()==list(range(TRIALS))
            hits = (v.argmax(2)==y[a]).sum(1)
            loss = ((v-np.eye(4)[y[a]])**2).mean((1,2))
            obj = hits/len(a)-.1*loss
            np.testing.assert_array_equal(rows.correct,hits)
            np.testing.assert_allclose(rows.mse,loss)
            np.testing.assert_allclose(rows.objective,obj)
            np.testing.assert_allclose(hist[:len(initial())],initial())
            pool = qmc.Sobol(9,scramble=True,seed=2400+i).random_base2(12)
            for t,row in enumerate(rows.itertuples()):
                if t>=len(initial()):
                    j = propose(hist[:t],obj[:t],pool)
                    np.testing.assert_array_equal(hist[t],pool[j])
                    pool = np.delete(pool,j,0)
                w,*params = decode(hist[t])
                np.testing.assert_allclose([getattr(row,k) for k in ENCODERS],w)
                np.testing.assert_allclose([row.ridge,row.train_alt,row.test_alt,row.speed],params)
            best = np.lexsort((np.arange(TRIALS),loss,-hits))[0]
            assert best==choice.trial and hits[best]==choice.inner_correct
            params = decode(hist[best])
            np.testing.assert_allclose(query,solve_direct(bank,params,y,a,b),atol=1e-7)
            for val in np.unique(g[a]):
                mask = g[a]==val
                z = solve_direct(bank,params,y,a[~mask],a[mask])
                np.testing.assert_allclose(v[best,mask],z,atol=1e-7)
            w = aligned(bank,y,a)
            np.testing.assert_allclose(w,np.fromstring(choice.align_weights,sep=' '))
            for name,conf in {**FIXED,'aligned':(w,.04,0,0,0)}.items():
                p = solve_direct(bank,conf,y,a,b).argmax(1)
                np.testing.assert_array_equal(np.array(LABELS)[p],pred[name].iloc[b])
            main = query.argmax(1)
            selected,forced = main.copy(),main.copy()
            for key,pair in PAIRS.items():
                row = pairs[(pairs.speaker==s)&(pairs.pair==key)].iloc[0]
                names = ['off','selected','uniform','multiview','raw','speed']
                pick = max(names,key=lambda k:row[k])
                assert pick==row['pick']==getattr(choice,key)
                mask = np.array([set(np.argsort(-z,kind='stable')[:2])==set(pair) for z in query])
                np.testing.assert_array_equal(mask,pred['gate_'+key].iloc[b])
                assert mask.sum()==row.outer_routed
                spec = dict(selected=params,uniform=FIXED['uniform'],multiview=FIXED['multiview'],
                            raw=FIXED['original'],speed=FIXED['tta_speed'])
                p = main.copy()
                p[mask] = np.array(pair)[solve_direct(bank,params,y,a,b,pair)[mask].argmax(1)]
                np.testing.assert_array_equal(np.array(LABELS)[p],pred[key+'_only'].iloc[b])
                forced[mask] = p[mask]
                if pick!='off':
                    selected[mask] = np.array(pair)[solve_direct(bank,spec[pick],y,a,b,pair)[mask].argmax(1)]
            for key,p in [('bo',main),('selected',selected),('both_always',forced)]:
                np.testing.assert_array_equal(np.array(LABELS)[p],pred[key].iloc[b])
            print('Verified speaker',s,flush=True)
    print('Verified all 240 trials, outer predictions and scores.')


if __name__=='__main__':
    with threadpool_limits(4):
        verify()
