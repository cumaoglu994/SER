"""Audit stage 21 extension from saved predictions, raw WAVs and fold scores."""
import hashlib
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from stage21_full import (LABELS, CACHE, DEST, EXTRA, turkish, inventory, CONFIGS,
                          PENALTIES, kernel, load, foreign_weights, OUT)
from stage21_calibration import groups, bucket, personalize, calibrate


def metrics(frame,results,labels=LABELS):
    for key,r in results.items():
        matrix = pd.crosstab(frame.emotion,frame[key]).reindex(index=labels,columns=labels,fill_value=0).to_numpy()
        assert matrix.tolist()==r['confusion'] and matrix.sum()==r['n']==len(frame)
        assert matrix.trace()==r['correct']
        np.testing.assert_allclose(matrix.trace()/len(frame),r['accuracy'])
        np.testing.assert_allclose(np.mean(matrix.diagonal()/matrix.sum(1)),r['uar'])
        np.testing.assert_allclose(np.mean(2*matrix.diagonal()/(matrix.sum(1)+matrix.sum(0))),r['macro_f1'])


def direct_check(tr,x,en,pred,choices):
    # Refit a selected fold by a direct solve without eliminating English rows.
    from scipy.linalg import solve
    row = choices[choices.selected!='control_standard']
    speaker = choices.speaker.iloc[0] if row.empty else row.speaker.iloc[0]
    method = 'full_standard' if row.empty else row.selected.iloc[0]
    branch,key = method.rsplit('_',1)
    scale,votes,hub = CONFIGS[branch]
    lam,balance,calm = PENALTIES[key]
    train = np.flatnonzero(tr.speaker.to_numpy()!=speaker)
    test = np.flatnonzero(tr.speaker.to_numpy()==speaker)
    y = tr.label.to_numpy()[train]
    weights = np.ones(len(train))
    if balance:
        weights = len(y)/(4*np.bincount(y)[y])
    weights[y==LABELS.index('Calm')] *= calm
    w = scale*(foreign_weights(en) if votes else np.ones(len(en)))
    targets = np.r_[y,en.emotion.map(LABELS.index).to_numpy()]
    gram = kernel(np.vstack([x[train],load(en),x[test]]),hub)
    if branch.startswith('speaker_'):
        for offset,df in [(0,tr.iloc[train]),(len(train),en)]:
            for g in df.groupby('speaker').indices.values():
                gram[np.ix_(g+offset,g+offset)] += .1
    n = len(targets)
    gram[np.arange(n),np.arange(n)] += np.r_[lam/weights,.25/w]
    coef = solve(gram[:n,:n],np.eye(4)[targets]-.25,assume_a='pos')
    z = gram[n:,:n]@coef+.25
    with np.load(EXTRA/'scores.npz') as f:
        np.testing.assert_allclose(z,f[method][test],atol=1e-8)
    np.testing.assert_array_equal(np.array(LABELS)[z.argmax(1)],pred[method].iloc[test])
    print('Direct fit verified:',speaker,method)


def run():
    tr,x = turkish()
    en = inventory()
    table = pd.read_csv(DEST/'cremad.csv')
    assert en.name.equals(table.name) and en.sha256.equals(table.sha256)
    np.testing.assert_allclose(table.vote_weight,foreign_weights(en))
    for row in en.itertuples():
        assert hashlib.sha256((CACHE/'AudioWAV'/(row.name+'.wav')).read_bytes()).hexdigest()==row.sha256
    pred = pd.read_csv(DEST/'predictions.csv')
    aux = pd.read_csv(DEST/'calibrated.csv')
    for d in (pred,aux):
        assert d[['speaker','name','emotion']].equals(tr[['speaker','name','emotion']])
    assert pred.control_standard.equals(pd.read_csv(OUT/'predictions.csv')['0.5'])
    report = json.loads((DEST/'metrics.json').read_text())
    assert report['labels']==LABELS
    metrics(pred,report['results'])
    metrics(aux,json.loads((DEST/'calibrated.json').read_text()))
    choices = pd.read_csv(DEST/'speakers.csv')
    assert choices.speaker.tolist()==sorted(tr.speaker.unique())
    valid = pd.read_csv(DEST/'inner.csv')
    assert len(valid)==6*46
    y = tr.label.to_numpy()
    with np.load(EXTRA/'inner.npz') as inner,np.load(EXTRA/'scores.npz') as outer:
        assert len(inner.files)==46 and set(outer.files)==set(inner.files)|{'nested'}
        for key in outer.files:
            np.testing.assert_array_equal(np.array(LABELS)[outer[key].argmax(1)],pred[key])
        for i,r in enumerate(choices.itertuples()):
            test = tr.speaker.to_numpy()==r.speaker
            ranking = []
            rows = valid[valid.speaker==r.speaker].set_index('method')
            for key in inner.files:
                z = inner[key][i]
                assert np.isnan(z[test]).all() and np.isfinite(z[~test]).all()
                correct = int((z[~test].argmax(1)==y[~test]).sum())
                err = float(np.mean((z[~test]-np.eye(4)[y[~test]])**2))
                assert rows.at[key,'correct']==correct and rows.at[key,'n']==sum(~test)
                np.testing.assert_allclose(rows.at[key,'mse'],err)
                ranking.append((-correct,err,key))
            assert min(ranking)[2]==r.selected
            np.testing.assert_array_equal(outer['nested'][test],outer[r.selected][test])
            assert r.n==sum(test)
            for method in ('control_standard','full_standard','nested'):
                assert getattr(r,method)==sum(pred[method][test]==pred.emotion[test])
        refs = pd.read_csv(DEST/'calibration_refs.csv')
        assert aux.bucket.equals(tr.word_group.map(bucket))
        seen = np.zeros(len(tr),int)
        for speaker,fold,ref,test in groups(tr):
            saved = refs[(refs.speaker==speaker)&(refs.bucket==fold)]
            assert saved.pcm_hash.tolist()==tr.pcm_hash.iloc[ref].tolist()
            assert len(set(ref))==32 and not set(test)&set(ref)
            assert not set(tr.word_group.iloc[ref])&set(tr.word_group.iloc[test])
            seen[test]+=1
        assert (seen==1).all()
        for key in ('control_standard','full_standard','nested'):
            for name,z in [('personal',personalize(tr,outer[key],x)),('unlabeled',calibrate(tr,outer[key]))]:
                np.testing.assert_array_equal(np.array(LABELS)[z.argmax(1)],aux[name+'_'+key])
    svm = pd.read_csv(DEST/'svm.csv')
    assert svm[['speaker','name','emotion']].equals(tr[['speaker','name','emotion']])
    metrics(svm,json.loads((DEST/'svm.json').read_text()))
    transfer = json.loads((DEST/'transfer.json').read_text())
    for prefix,source in [('tr3',tr[tr.emotion!='Calm'].reset_index(drop=True)),('en3',en)]:
        frame = pd.read_csv(DEST/(prefix+'.csv'))
        assert frame[['speaker','name','emotion']].equals(source[['speaker','name','emotion']])
        metrics(frame,{k:r for k,r in transfer['results'].items() if k.startswith(prefix)},transfer['labels'])
    direct_check(tr,x,en,pred,choices)
    print('Verified 3809 English records, 1735 Turkish tests and 46 candidates.')


if __name__=='__main__':
    with threadpool_limits(3):
        run()
