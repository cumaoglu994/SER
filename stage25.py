"""Final acoustic study. Only training labels and speaker IDs enter fit_fold."""
import json
import numpy as np
import pandas as pd
from scipy.linalg import solve, inv
from threadpoolctl import threadpool_limits
from stage22 import BASE, manifest, folds, result, LABELS
from stage24_kernels import build, matrices

OUT = BASE/'tez_asama25'


def fit_fold(K, Q, y, g):
    t = np.eye(4)[y] - .25
    same = g[:,None] == g
    # Speaker intercept and speaker-specific class effects have zero
    # cross-kernel for an unseen speaker.
    local = same * (.02 + .03 * (y[:,None] == y))
    eye = np.eye(len(y))
    A = K + .04 * eye
    precision = inv(A, check_finite=False)
    alpha = precision @ t
    scores = {'control': Q @ alpha}
    err = np.empty_like(t)
    for speaker in np.unique(g):
        idx = np.flatnonzero(g == speaker)
        # Block PRESS residual, equivalent to omitting this training speaker.
        err[idx] = solve(precision[np.ix_(idx,idx)],alpha[idx],assume_a='pos')
    hard = np.clip(np.linalg.norm(err,axis=1)/.55,.55,1.8)
    # Learn a PSD metric from class centroids across source speakers.
    # Each column contrasts one class with its speaker's overall mean.
    contrasts = []
    for speaker in np.unique(g):
        m = (g == speaker)[:,None]
        c = m * (t+.25)
        contrasts.append(c/np.maximum(c.sum(0),1)-(m/m.sum())*(c.sum(0)>0))
    U = np.mean(contrasts,axis=0)
    F = K @ U
    G = Q @ U
    scale = .025 / np.mean(np.sum(F**2,axis=1))
    for name,offset,weight,metric,lam in [
        ('intercept',local,1,0,.04), ('hard',0,hard,0,.04),
        ('robust',0,1/hard,0,.04), ('metric',0,1,1,.04),
        ('joint',local,hard,1,.04), ('smooth',local,1,1,.16),
        ('light',.25*local,1,0,.012)]:
        B = K + offset + lam*eye/weight
        query = Q
        if metric:
            B += scale*(F @ F.T)
            query = Q + scale*(G @ F.T)
        scores[name] = query @ solve(B,t,assume_a='pos')
    scores['blend'] = np.mean(list(scores.values()),axis=0)
    return np.column_stack([s.argmax(1) for s in scores.values()]),list(scores)


def main():
    d = manifest()
    y,g = d.label.to_numpy(), d.speaker.to_numpy()
    people = np.unique(g)
    K,Q = matrices(build(d),np.ones(5)/5,0,.5,.4)
    predictions = {}
    for held,a,b in folds(g):
        assert not set(g[a]) & set(g[b])
        pred,names = fit_fold(K[np.ix_(a,a)].astype(float),Q[np.ix_(b,a)],y[a],g[a])
        table = np.full((len(d),len(names)),-1)
        table[b] = pred
        predictions[held] = table
    rows,checks = [],[]
    outer = np.full_like(table,-1)
    chosen = np.full(len(d),-1)
    for i,s in enumerate(people):
        test = g==s
        inner = np.full_like(table,-1)
        for j,v in enumerate(people):
            if i != j:
                inner[g==v] = predictions[tuple(sorted((i,j)))][g==v]
        assert (inner[~test]>=0).all() and (inner[test]==-1).all()
        counts = (inner[~test]==y[~test,None]).sum(0)
        best = counts.argmax()
        outer[test] = predictions[i,][test]
        chosen[test] = outer[test,best]
        checks.append(dict(speaker=s,train_n=int((~test).sum()),**dict(zip(names,counts))))
        rows.append(dict(speaker=s,method=names[best],n=int(test.sum()),
                         correct=int((chosen[test]==y[test]).sum())))
    assert (outer>=0).all() and (chosen>=0).all()
    out = d[['name','speaker','emotion']].copy()
    metrics = {}
    for name,p in zip(names+['selected'],np.column_stack([outer,chosen]).T):
        out[name] = np.array(LABELS)[p]
        metrics[name] = result(y,p)
        print(name,metrics[name]['correct'])
    old = pd.read_csv(BASE/'tez_asama24/predictions.csv')
    assert (old.name==out.name).all() and (old.tta_both==out.control).all()
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'speakers.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'inner.csv',index=False)
    (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(rows,metrics['selected'])


if __name__ == '__main__':
    with threadpool_limits(3):
        main()
