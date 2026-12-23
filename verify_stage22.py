"""Recompute inner selection, routing decisions and final metrics independently."""
import json
import numpy as np
import pandas as pd
from stage22 import CACHE, OUT, LABELS, REF, manifest


def reroute(main,expert):
    ranked = (-main).argsort(axis=1,kind='stable')
    result = ranked[:,0].copy()
    gate = np.array([set(pair)=={1,2} for pair in ranked[:,:2]])
    result[gate] = np.where(expert[gate,0]>=expert[gate,1],1,2)
    return result,gate


def verify():
    d = manifest()
    y = d.label.to_numpy()
    pred = pd.read_csv(OUT/'predictions.csv')
    ref = pd.read_csv(REF/'predictions.csv')
    assert pred.control_standard.equals(ref['0.5'])
    assert pred[['name','speaker','emotion']].equals(d[['name','speaker','emotion']])
    scores = pd.read_csv(OUT/'scores.csv').set_index('method')
    report = json.loads((OUT/'metrics.json').read_text())
    assert report['labels']==LABELS
    for key,r in report['results'].items():
        cm = pd.crosstab(d.emotion,pred[key]).reindex(index=LABELS,columns=LABELS,fill_value=0).to_numpy()
        assert cm.tolist()==r['confusion'] and cm.sum()==1735 and r['n']==1735
        check = {'accuracy':cm.trace()/len(d),'correct':cm.trace(),
                 'macro_f1':(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean(),
                 'uar':(cm.diagonal()/cm.sum(1)).mean(),'pair_errors':cm[1,2]+cm[2,1]}
        for col,value in check.items():
            np.testing.assert_allclose([r[col],scores.at[key,col]],value)
    choices = pd.read_csv(OUT/'speakers.csv').set_index('speaker')
    valid = pd.read_csv(OUT/'inner.csv')
    assert choices.index.tolist()==sorted(d.speaker.unique())
    with np.load(CACHE/'scores.npz') as f:
        np.testing.assert_array_equal(f['ids'],d.pcm_hash)
        names,inner,outer = f['names'].tolist(),f['inner'],f['outer']
    assert len(names)==len(set(names))==66 and len(valid)==6*len(names)
    for j,name in enumerate(names):
        np.testing.assert_array_equal(pred[name],np.array(LABELS)[outer[j,:,:4].argmax(1)])
    for i,(speaker,row) in enumerate(choices.iterrows()):
        mask = d.speaker.to_numpy()==speaker
        assert mask.sum()==row.n and (~mask).sum()==row.inner_n
        assert np.isnan(inner[:,i,mask]).all()
        v = inner[:,i][:,~mask]
        assert np.isfinite(v).all()
        truth = y[~mask]
        saved = valid[valid.speaker==speaker].set_index('name').loc[names]
        count = np.array([(z[:,:4].argmax(1)==truth).sum() for z in v])
        errors = np.array([np.mean((z[:,:4]-np.eye(4)[truth])**2) for z in v])
        np.testing.assert_equal(count,saved.correct.to_numpy())
        np.testing.assert_allclose(errors,saved.mse)
        main = np.lexsort((np.arange(len(names)),errors,-count))[0]
        post = np.array([(reroute(v[main,:,:4],z[:,4:])[0]==truth).sum() for z in v])
        np.testing.assert_equal(post,saved.routed_correct.to_numpy())
        expert = post.argmax()
        assert names[main]==row.primary and names[expert]==row.specialist
        assert row.inner_primary==count[main] and row.inner_specialist==post[expert]
        assert row.enabled==(post[expert]>count[main])
        m = outer[main,mask,:4]
        routed,gate = reroute(m,outer[expert,mask,4:])
        p = m.argmax(1)
        np.testing.assert_array_equal(pred.gate[mask],gate)
        np.testing.assert_array_equal(pred.expert_on[mask],gate & row.enabled)
        for key,labels in [('nested_main',p),('nested_expert',routed),('nested',routed if row.enabled else p)]:
            np.testing.assert_array_equal(pred[key][mask],np.array(LABELS)[labels])
            assert row[key]==sum(labels==y[mask])
    sv = pd.read_csv(OUT/'svm_predictions.csv')
    sv_valid = pd.read_csv(OUT/'svm_inner.csv')
    sv_picks = pd.read_csv(OUT/'svm_selected.csv').set_index('speaker')
    sv_metrics = json.loads((OUT/'svm.json').read_text())
    assert len(sv_metrics)==19 and sv.name.equals(d.name)
    for speaker,group in sv_valid.groupby('speaker'):
        assert len(group)==18
        pick = group.method.iloc[group.correct.to_numpy().argmax()]
        idx = sv.speaker==speaker
        assert pick==sv_picks.at[speaker,'method']
        assert sv.loc[idx,pick].equals(sv.loc[idx,'nested_svm'])
    for key,stats in sv_metrics.items():
        cm = pd.crosstab(d.emotion,sv[key]).reindex(index=LABELS,columns=LABELS,fill_value=0).to_numpy()
        assert cm.tolist()==stats['confusion'] and cm.trace()==stats['correct']
        np.testing.assert_allclose(stats['accuracy'],cm.trace()/len(d))
        np.testing.assert_allclose(stats['macro_f1'],(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean())
    print('Verified',len(names),'configurations,',len(choices),'speakers and',len(d),'records.')


if __name__=='__main__':
    verify()
