"""Separate experiment: 32 separate recordings for speaker calibration."""
import hashlib
import json

import numpy as np
import pandas as pd

from stage21_full import DEST, EXTRA, LABELS, summary, turkish


def bucket(word):
    return int(hashlib.sha256(str(word).encode()).hexdigest(),16)%5


def groups(tr):
    buckets = tr.word_group.map(bucket).to_numpy()
    for speaker,indices in tr.groupby('speaker').indices.items():
        for fold in np.unique(buckets[indices]):
            test = indices[buckets[indices]==fold]
            pool = indices[buckets[indices]!=fold]
            # Content hashes only. No emotion metadata or predicted class is
            # used to choose the 32 clips. All test words are excluded.
            ref = pool[np.argsort(tr.pcm_hash.to_numpy()[pool])[:32]]
            assert len(ref)==32 and not set(tr.word_group.iloc[ref])&set(tr.word_group.iloc[test])
            yield speaker,fold,ref,test


def calibrate(tr,scores):
    result = np.full_like(scores,np.nan)
    for _,_,ref,test in groups(tr):
        result[test] = scores[test]-.75*(scores[ref].mean(0)-.25)
    assert np.isfinite(result).all()
    return result


def personalize(tr,scores,x):
    """Separate supervised enrollment. Learn residuals from the 32 labeled clips."""
    pred = np.full_like(scores,np.nan)
    for _,_,ref,test in groups(tr):
        centered = x[ref]-x[ref].mean(0)
        query = x[test]-x[ref].mean(0)
        labels = np.eye(4)[tr.label.to_numpy()[ref]]
        residual = labels-scores[ref]
        bias = residual.mean(0)
        alpha = np.linalg.solve(centered@centered.T+.25*np.eye(len(ref)),residual-bias)
        pred[test] = scores[test]+bias+query@centered.T@alpha
    assert np.isfinite(pred).all()
    return pred


def run():
    tr,x = turkish()
    refs = []
    for speaker,fold,ref,_ in groups(tr):
        refs.extend((speaker,fold,tr.pcm_hash.iloc[i]) for i in ref)
    pd.DataFrame(refs,columns=['speaker','bucket','pcm_hash']).to_csv(DEST/'calibration_refs.csv',index=False)
    frame = tr[['name','speaker','emotion']].copy()
    frame['bucket'] = tr.word_group.map(bucket)
    results = {}
    with np.load(EXTRA/'scores.npz') as scores:
        for key in ('control_standard','full_standard','nested'):
            for method,z in [('unlabeled',calibrate(tr,scores[key])),
                             ('personal',personalize(tr,scores[key],x))]:
                name = method+'_'+key
                frame[name] = np.array(LABELS)[z.argmax(1)]
                results[name] = summary(tr.label.to_numpy(),z)
                print(name,results[name])
    frame.to_csv(DEST/'calibrated.csv',index=False)
    (DEST/'calibrated.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    run()
