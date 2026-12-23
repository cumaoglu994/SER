"""Independent checks from the per-fold output files and exported predictions."""
import json
import numpy as np
import pandas as pd
import torch

from stage23 import CACHE,DEST,METHODS,SEEDS,LABELS,manifest
from stage22 import OUT as PREVIOUS
from stage23_gate import crossfit_gate


def verify():
    d = manifest()
    people = np.unique(d.speaker)
    y = d.label.to_numpy()
    pred = pd.read_csv(DEST/'predictions.csv')
    assert pred[['name','speaker','emotion']].equals(d[['name','speaker','emotion']])
    prev = pd.read_csv(PREVIOUS/'predictions.csv')
    assert pred.stage22.equals(prev.nested) and pred.ridge.equals(prev.all_weak)
    report = json.loads((DEST/'metrics.json').read_text())
    assert report['labels']==LABELS
    table = pd.read_csv(DEST/'scores.csv').set_index('method')
    folds = pd.read_csv(DEST/'speakers.csv')
    assert folds.speaker.tolist()==people.tolist()
    for key,row in report['results'].items():
        cm = pd.crosstab(d.emotion,pred[key]).reindex(index=LABELS,columns=LABELS,fill_value=0).to_numpy()
        assert cm.tolist()==row['confusion'] and cm.sum()==1735
        stats = {'correct':cm.trace(),'n':len(d),'accuracy':cm.trace()/len(d),
                 'pair_errors':cm[1,2]+cm[2,1],'macro_f1':(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean(),
                 'uar':(cm.diagonal()/cm.sum(1)).mean()}
        for stat,value in stats.items():
            np.testing.assert_allclose([row[stat],table.at[key,stat]],value)
        np.testing.assert_array_equal(folds[key+'_correct'],pred[key].eq(d.emotion).groupby(d.speaker).sum())
    with np.load(CACHE/'aggregate.npz') as f:
        names = f['names'].tolist()
        outer,inner,gate = f['outer'],f['inner'],f['gate']
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
    assert len(names)==len(set(names))==33
    attempts = pd.read_csv(DEST/'inner.csv')
    assert len(attempts)==6*len(names)
    for j,key in enumerate(names):
        np.testing.assert_array_equal(pred[key],np.array(LABELS)[outer[j].argmax(1)])
        if '_' in key:
            name,ratio = key.split('_')
            for z in [outer,inner]:
                np.testing.assert_allclose(z[j],(1-float(ratio))*z[0]+float(ratio)*z[names.index(name)],equal_nan=True)
    for i,sp in enumerate(people):
        test = d.speaker.to_numpy()==sp
        assert np.isnan(inner[:,i,test]).all()
        assert np.isfinite(inner[:,i,~test]).all()
        inner_scores = inner[:,i][:,~test]
        correct = (inner_scores.argmax(2)==y[~test]).sum(1)
        mse = ((inner_scores-np.eye(4)[y[~test]])**2).mean((1,2))
        rows = attempts[attempts.speaker==sp].set_index('method').loc[names]
        np.testing.assert_array_equal(rows.correct,correct)
        np.testing.assert_allclose(rows.mse,mse)
        pick = np.lexsort((names,mse,-correct))[0]
        assert folds.method.iloc[i]==names[pick]
        np.testing.assert_array_equal(pred.selected[test],pred[names[pick]][test])
        for j in range(6):
            held = sorted(set([i,j]))
            tag = '-'.join(map(str,held))
            for key in METHODS:
                with np.load(CACHE/f'{key}-{tag}.npz') as f:
                    a,b = f['train'],f['test']
                    held_mask = d.speaker.isin(people[held]).to_numpy()
                    np.testing.assert_array_equal(a,np.flatnonzero(~held_mask))
                    np.testing.assert_array_equal(b,np.flatnonzero(held_mask))
                    np.testing.assert_array_equal(f['seeds'],SEEDS)
                    z = f['scores'].mean(0)
                    if i==j:
                        np.testing.assert_allclose(z,outer[names.index(key),b])
                    else:
                        np.testing.assert_allclose(z[~test[b]],inner[names.index(key),i,b[~test[b]]])
    weights = pd.read_csv(DEST/'gate_weights.csv')
    np.testing.assert_allclose(weights.groupby('speaker')[LABELS].sum(),1,atol=1e-5)
    np.testing.assert_array_equal(np.array(LABELS)[gate.argmax(1)],pred.class_gate)
    # Refit the gate on the original training speakers, changing one speaker's
    # labels. That speaker's scores must not change.
    changed = d.copy()
    mask = changed.speaker==people[0]
    changed.loc[mask,'label'] = (changed.loc[mask,'label']+1)%4
    p,_ = crossfit_gate(changed)
    np.testing.assert_allclose(gate[mask],p[mask],atol=1e-6)
    print('Verified 7 methods, 21 partitions, 2 seeds, 33 candidates and all 1735 outer predictions.')


if __name__=='__main__':
    torch.set_num_threads(3)
    verify()
