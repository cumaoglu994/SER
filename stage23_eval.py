"""Aggregate paired exclusions and choose neural/ridge fusion by inner LOSO."""
import json
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from stage23 import CACHE,DEST,SEEDS,EPOCHS,METHODS,BRANCHES
from stage22 import manifest, folds, result, CACHE as PREV, OUT as OLD, LABELS

MIX = (.15,.35,.60,1.)


def read_method(d,method):
    people = np.unique(d.speaker)
    g = d.speaker.to_numpy()
    out = np.full((len(d),4),np.nan)
    inner = np.full((len(people),len(d),4),np.nan)
    attn = []
    for held,a,b in folds(g):
        tag = '-'.join(map(str,held))
        with np.load(CACHE/f'{method}-{tag}.npz') as f:
            np.testing.assert_array_equal(f['train'],a)
            np.testing.assert_array_equal(f['test'],b)
            np.testing.assert_array_equal(f['ids'],d.pcm_hash.to_numpy(str)[b])
            np.testing.assert_array_equal(f['seeds'],SEEDS)
            assert f['epochs']==EPOCHS
            if method in ['lora','combined']:
                assert f['delta'].shape==(len(SEEDS),2) and (f['delta']>0).all()
            if method=='frozen':
                assert (f['delta']==0).all()
            np.testing.assert_allclose(f['scores'].sum(2),1,atol=1e-5)
            np.testing.assert_allclose(f['attention'].sum(2),1,atol=1e-5)
            z = f['scores'].mean(0)
            if len(held)==1:
                out[b] = z
                weights = f['attention'].mean((0,1))
                cols = BRANCHES+['WavLM_FFN','XLSR_FFN']
                attn.append(dict(speaker=people[held[0]],method=method,**dict(zip(cols,weights))))
            else:
                for i in held:
                    val = g[b]!=people[i]
                    inner[i,b[val]] = z[val]
    assert np.isfinite(out).all()
    for i,s in enumerate(people):
        assert np.isnan(inner[i,g==s]).all() and np.isfinite(inner[i,g!=s]).all()
    return out,inner,attn


def candidates(ridge,neural):
    # Ridge scores are decision values. The fixed scale affects only fusion.
    r = softmax(5*ridge,axis=-1)
    yield 'ridge',r
    combined = np.mean([neural[k] for k in ('attention','contrast','moe','lora','combined')],axis=0)
    for method,h in {**neural,'mean':combined}.items():
        for w in MIX:
            yield method if w==1 else method+'_'+str(w),(1-w)*r+w*h


def select(d,outer,inner):
    y = d.label.to_numpy()
    selected = np.full(len(y),-1)
    choices,valid = [],[]
    for i,s in enumerate(sorted(d.speaker.unique())):
        test = d.speaker.to_numpy()==s
        truth = y[~test]
        scores = []
        for key,z in inner.items():
            assert np.isnan(z[i,test]).all()
            v = z[i,~test]
            assert np.isfinite(v).all()
            n = int((v.argmax(1)==truth).sum())
            loss = float(np.mean((v-np.eye(4)[truth])**2))
            valid.append(dict(speaker=s,method=key,n=len(truth),correct=n,mse=loss))
            scores.append((-n,loss,key))
        neg,_,pick = min(scores)
        selected[test] = outer[pick][test].argmax(1)
        choices.append(dict(speaker=s,method=pick,n=int(test.sum()),inner_correct=-neg))
    assert (selected>=0).all()
    return selected,pd.DataFrame(choices),pd.DataFrame(valid)


def run():
    d = manifest()
    y = d.label.to_numpy()
    outer,inner,attention = {},{},[]
    for method in METHODS:
        outer[method],inner[method],w = read_method(d,method)
        attention.extend(w)
    with np.load(PREV/'scores.npz') as f:
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
        idx = list(f['names']).index('all_weak')
        tests = dict(candidates(f['outer'][idx,:,:4],outer))
        vals = dict(candidates(f['inner'][idx,:,:,:4],inner))
    p,fold,valid = select(d,tests,vals)
    frame = d[['name','speaker','emotion']].copy()
    prev = pd.read_csv(OLD/'predictions.csv')
    np.testing.assert_array_equal(d.name,prev.name)
    frame['stage22'] = prev.nested
    for name,z in tests.items():
        frame[name] = np.array(LABELS)[z.argmax(1)]
    np.testing.assert_array_equal(frame.ridge,prev.all_weak)
    frame['selected'] = np.array(LABELS)[p]
    from stage23_gate import crossfit_gate
    prob,weights = crossfit_gate(d)
    frame['class_gate'] = np.array(LABELS)[prob.argmax(1)]
    np.savez(CACHE/'aggregate.npz',ids=d.pcm_hash.to_numpy(str),names=list(tests),
             outer=np.stack(list(tests.values())),inner=np.stack(list(vals.values())),gate=prob)
    metrics = {}
    for key in frame.columns[3:]:
        metrics[key] = result(y,frame[key].map(LABELS.index).to_numpy())
        fold[key+'_correct'] = frame[key].eq(d.emotion).groupby(d.speaker).sum().to_numpy()
    DEST.mkdir(exist_ok=True)
    weights.to_csv(DEST/'gate_weights.csv',index=False)
    frame.to_csv(DEST/'predictions.csv',index=False)
    fold.to_csv(DEST/'speakers.csv',index=False)
    valid.to_csv(DEST/'inner.csv',index=False)
    pd.DataFrame(attention).to_csv(DEST/'attention.csv',index=False)
    (DEST/'metrics.json').write_text(json.dumps(dict(labels=LABELS,results=metrics),indent=2)+'\n')
    table = pd.DataFrame.from_dict(metrics,orient='index').drop(columns='confusion').rename_axis('method')
    table.to_csv(DEST/'scores.csv')
    print(table.loc[['stage22','ridge',*METHODS,'mean','selected']].to_string())
    print(table.sort_values('correct',ascending=False).head())
    print(fold[['speaker','method','stage22_correct','selected_correct']].to_string())


if __name__=='__main__':
    torch.set_num_threads(3)
    run()
