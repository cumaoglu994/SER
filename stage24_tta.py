"""Exploratory optimization of per-encoder test-time prediction weights only."""
import json
import numpy as np
import pandas as pd
from scipy.stats import qmc
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from stage22 import folds
from stage24 import manifest, build, CACHE, OUT, LABELS, result, UNIFORM, propose
from stage24_kernels import weighted

COLS = ['base_orig','base_speed','large_orig','hub_speed','wavlm_orig','xlsr_orig']


def score_parts(bank,y,g):
    k = weighted(bank,UNIFORM,'clean')
    change = [(getattr(bank[i],key)-bank[i].clean).astype(float)/5
              for i,key in [(0,'cross'),(0,'speed'),(1,'cross'),(2,'speed'),(3,'cross'),(4,'cross')]]
    outer = np.full((len(y),4,7),np.nan)
    inner = np.full((6,len(y),4,7),np.nan)
    people = np.unique(g)
    for held,a,b in folds(g):
        reg = k[np.ix_(a,a)]
        reg.flat[::len(a)+1] += .04
        coef = solve(reg,np.eye(4)[y[a]]-.25,assume_a='pos')
        z = np.stack([v[np.ix_(b,a)]@coef for v in [k,*change]],axis=2)
        z[:,:,0] += .25
        if len(held)==1:
            outer[b] = z
        else:
            for j in held:
                keep = g[b]!=people[j]
                inner[j,b[keep]] = z[keep]
    return outer,inner


def search(z,y,seed):
    # The Base original and speed contributions together cannot exceed one.
    init = [[0]*6,[.3,.4,.3,.4,.3,.3],[.5,0,.5,0,.5,.5],[0,.5,0,.5,0,0]]
    init.extend((np.eye(6)*.5).tolist())
    pool = qmc.Sobol(6,scramble=True,seed=seed).random_base2(12)
    pool = pool[pool[:,:2].sum(axis=1)<=1]
    history,objective,records = [],[],[]
    for t in range(40):
        if t<len(init):
            w = np.array(init[t],dtype=float)
        else:
            j = propose(history,objective,pool)
            w = pool[j].copy()
            pool = np.delete(pool,j,0)
        pred = z@np.r_[1.,w]
        correct = int((pred.argmax(1)==y).sum())
        mse = np.mean((pred-np.eye(4)[y])**2)
        history.append(w)
        objective.append(correct/len(y)-.1*mse)
        records.append((correct,mse))
    ranking = sorted(range(40),key=lambda t:(-records[t][0],records[t][1],t))
    return np.asarray(history),records,ranking


def run():
    d = manifest()
    y,g = d.label.to_numpy(),d.speaker.to_numpy()
    outer,inner = score_parts(build(d),y,g)
    ref = pd.read_csv(OUT/'predictions.csv')
    for key,w in [('uniform',[0]*6),('tta_both',[.3,.4,.3,.4,.3,.3]),
                  ('tta_original',[.5,0,.5,0,.5,.5]),('tta_speed',[0,.5,0,.5,0,0])]:
        np.testing.assert_array_equal(np.array(LABELS)[(outer@np.r_[1.,w]).argmax(1)],ref[key])
    pred = d[['name','speaker','emotion']].copy()
    rows,configs = [],[]
    for i,s in enumerate(np.unique(g)):
        held = g==s
        assert np.isnan(inner[i,held]).all() and np.isfinite(inner[i,~held]).all()
        weights,records,ranking = search(inner[i,~held],y[~held],24000+i)
        for t,(hits,err) in enumerate(records):
            rows.append(dict(speaker=s,trial=t,correct=hits,mse=err,**dict(zip(COLS,weights[t]))))
        for k in (1,5):
            w = weights[ranking[:k]].mean(0)
            z = outer[held]@np.r_[1.,w]
            key = f'top{k}'
            pred.loc[held,key] = np.array(LABELS)[z.argmax(1)]
            configs.append(dict(speaker=s,method=key,**dict(zip(COLS,w))))
    scores = {key:result(y,pred[key].map(LABELS.index).to_numpy()) for key in ['top1','top5']}
    np.savez(CACHE/'tta.npz',outer=outer,inner=inner,ids=d.pcm_hash.to_numpy(str))
    pred.to_csv(OUT/'tta_predictions.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'tta_search.csv',index=False)
    pd.DataFrame(configs).to_csv(OUT/'tta_weights.csv',index=False)
    (OUT/'tta.json').write_text(json.dumps(scores,indent=2)+'\n')
    print(scores)


if __name__=='__main__':
    with threadpool_limits(3):
        run()
