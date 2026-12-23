"""Speaker-disjoint nested kernel search, TTA and two binary specialists."""
import json
import numpy as np
import pandas as pd
from scipy.linalg import solve, solve_triangular
from scipy.optimize import nnls
from scipy.special import ndtr, softmax
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from threadpoolctl import threadpool_limits
from stage22 import manifest, LABELS, result, OUT as PREVIOUS
from stage24_kernels import CACHE, OUT, ENCODERS, build, matrices

PAIRS = {'sad_calm':(1,2),'happy_angry':(0,3)}
UNIFORM = np.ones(5)/5
FIXED = {
    'uniform':(UNIFORM,.04,0.,0.,0.),
    'tta_original':(UNIFORM,.04,0.,.5,0.),
    'tta_speed':(UNIFORM,.04,0.,0.,.5),
    'tta_both':(UNIFORM,.04,0.,.5,.4),
    'multiview':(UNIFORM,.04,.5,.5,0.),
    'original':(UNIFORM,.04,1.,1.,0.),
}
TRIALS = 40


def aligned(bank,y,a):
    """Regularized nonnegative alignment of centered training kernels to labels."""
    def centered(m):
        avg = m.mean(0)
        return m-avg[:,None]-avg[None,:]+avg.mean()
    target = centered((y[a,None]==y[None,a]).astype(float))
    kernels = np.stack([centered(v.clean[np.ix_(a,a)].astype(float)).ravel() for v in bank])
    g = kernels@kernels.T
    g += np.eye(len(bank))*.01*g.trace()/len(bank)
    l = np.linalg.cholesky(g)
    w = nnls(l.T,solve_triangular(l,kernels@target.ravel(),lower=True))[0]
    if w.sum()==0:
        return UNIFORM.copy()
    return w/w.sum()


def predict(k,q,y,a,b,lam,classes=(0,1,2,3)):
    fit = a if len(classes)==4 else a[np.isin(y[a],classes)]
    A = k[np.ix_(fit,fit)]
    A.flat[::len(fit)+1] += lam
    target = (y[fit,None]==np.array(classes)[None]).astype(float)
    assert (target.sum(0)>0).all()
    coef = solve(A,target-1/len(classes),assume_a='pos',check_finite=False)
    return q[np.ix_(b,fit)]@coef+1/len(classes)


def evaluate(bank,params,y,groups,train,test=None,classes=(0,1,2,3)):
    w,lam,alpha,beta,speed = params
    k,q = matrices(bank,w,alpha,beta,speed)
    if test is not None:
        return predict(k,q,y,train,test,lam,classes)
    z = np.full((len(train),len(classes)),np.nan)
    for s in np.unique(groups[train]):
        hold = groups[train]==s
        z[hold] = predict(k,q,y,train[~hold],train[hold],lam,classes)
    assert np.isfinite(z).all()
    return z


def initial():
    # Five log weights, log regularization and three view parameters in [0,1].
    x = np.full((len(FIXED)+5,9),.5)
    x[:,5] = np.log(.04/.004)/np.log(100.)
    x[:,6:] = 0.
    x[:len(FIXED),6:] = [[q,r,s] for _,_,q,r,s in FIXED.values()]
    for i in range(5):
        x[len(FIXED)+i,i] = .9
    return x


def decode(x):
    w = softmax(3.5*(x[:5]-.5))
    lam = .004*100**x[5]
    q,r,s = x[6:]
    if q<.25:
        q = 0.
    else:
        s = 0.
    return w,lam,q,r,s


def propose(history,objective,pool):
    gp = GaussianProcessRegressor(kernel=Matern(length_scale=1.25,nu=2.5),
                                  alpha=.015,optimizer=None,normalize_y=True)
    gp.fit(np.asarray(history),np.asarray(objective))
    mean,sd = gp.predict(pool,return_std=True)
    delta = mean-max(objective)-.0002
    z = delta/np.maximum(sd,1e-12)
    improvement = delta*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    return int(improvement.argmax())


def search(bank,y,groups,a,seed,callback=evaluate,trials=TRIALS):
    init = initial()
    pool = qmc.Sobol(9,scramble=True,seed=seed).random_base2(12)
    history,objective,records = [],[],[]
    for t in range(trials):
        if t<len(init):
            x = init[t]
        else:
            j = propose(history,objective,pool)
            x = pool[j].copy()
            pool = np.delete(pool,j,0)
        params = decode(x)
        p = callback(bank,params,y,groups,a)
        correct = int((p.argmax(1)==y[a]).sum())
        mse = float(((p-np.eye(4)[y[a]])**2).mean())
        history.append(x)
        objective.append(correct/len(a)-.1*mse)
        records.append((correct,mse,params,p))
    best = min(range(trials),key=lambda j:(-records[j][0],records[j][1],j))
    return best,records,np.asarray(history)


def gate(scores,pair):
    top = np.argsort(-scores,axis=1,kind='stable')[:,:2]
    return np.isin(top,pair).all(1)


def expert(bank,params,y,groups,a,b,val,query,pair):
    # Decisions to route depend on scores, never on held-out target labels.
    use = gate(val,pair)
    choices = dict(selected=params,uniform=FIXED['uniform'],multiview=FIXED['multiview'],
                   raw=FIXED['original'],speed=FIXED['tta_speed'])
    scores = {'off':int((val[use].argmax(1)==y[a][use]).sum())}
    for name,config in choices.items():
        z = evaluate(bank,config,y,groups,a,classes=pair)
        scores[name] = int((np.array(pair)[z[use].argmax(1)]==y[a][use]).sum())
    pick = max(scores,key=scores.get)
    active = gate(query,pair)
    replacement = query.argmax(1)
    # Also evaluate a fixed specialist as an ablation, even if routing is disabled.
    fixed = evaluate(bank,params,y,groups,a,b,pair)
    forced = replacement.copy()
    forced[active] = np.array(pair)[fixed[active].argmax(1)]
    if pick!='off':
        z = fixed if pick=='selected' else evaluate(bank,choices[pick],y,groups,a,b,pair)
        replacement[active] = np.array(pair)[z[active].argmax(1)]
    return pick,scores,active,replacement,forced


def run():
    d = manifest()
    y = d.label.to_numpy()
    g = d.speaker.to_numpy()
    bank = build(d)
    names = [*FIXED,'aligned','bo','sad_calm_only','happy_angry_only','both_always','selected']
    preds = {key:np.full(len(d),-1) for key in names}
    gate_masks = {key:np.zeros(len(d),bool) for key in PAIRS}
    choices,searches,specialists = [],[],[]
    saved = {}
    for i,s in enumerate(np.unique(g)):
        a,b = np.flatnonzero(g!=s),np.flatnonzero(g==s)
        aligned_w = aligned(bank,y,a)
        for name,params in {**FIXED,'aligned':(aligned_w,.04,0.,0.,0.)}.items():
            preds[name][b] = evaluate(bank,params,y,g,a,b).argmax(1)
        best,records,history = search(bank,y,g,a,2400+i)
        for t,(correct,loss,params,_) in enumerate(records):
            w,lam,q,r,speed = params
            searches.append(dict(speaker=s,trial=t,source='seed' if t<len(initial()) else 'GP',
                correct=correct,n=len(a),mse=loss,objective=correct/len(a)-.1*loss,
                ridge=lam,train_alt=q,test_alt=r,speed=speed,**dict(zip(ENCODERS,w))))
        saved[f'val_{s}'] = np.stack([r[3] for r in records]).astype(float)
        saved[f'history_{s}'] = history
        correct,loss,params,val = records[best]
        query = evaluate(bank,params,y,g,a,b)
        saved[f'query_{s}'] = query
        original = query.argmax(1)
        row = dict(speaker=s,n=len(b),trial=best,inner_n=len(a),inner_correct=correct,
                   align_weights=' '.join(map(str,aligned_w)))
        preds['bo'][b] = preds['both_always'][b] = preds['selected'][b] = original
        for key,pair in PAIRS.items():
            pick,scores,mask,new,forced = expert(bank,params,y,g,a,b,val,query,pair)
            specialists.append(dict(speaker=s,pair=key,pick=pick,inner_routed=int(gate(val,pair).sum()),
                                    outer_routed=int(mask.sum()),**scores))
            row[key] = pick
            gate_masks[key][b] = mask
            preds[key+'_only'][b] = forced
            preds['both_always'][b[mask]] = forced[mask]
            preds['selected'][b[mask]] = new[mask]
        for key in ('uniform','bo','selected'):
            row[key+'_correct'] = int((preds[key][b]==y[b]).sum())
        choices.append(row)
        print(row,flush=True)
    ref = pd.read_csv(PREVIOUS/'predictions.csv')
    np.testing.assert_array_equal(d.name,ref.name)
    frame = d[['name','speaker','emotion']].copy()
    frame['stage22'] = ref.nested
    metrics = {'stage22':result(y,ref.nested.map(LABELS.index).to_numpy())}
    for key,p in preds.items():
        assert (p>=0).all()
        frame[key] = np.array(LABELS)[p]
        metrics[key] = result(y,p)
    for key,mask in gate_masks.items():
        frame['gate_'+key] = mask
    OUT.mkdir(exist_ok=True)
    frame.to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(choices).to_csv(OUT/'speakers.csv',index=False)
    pd.DataFrame(searches).to_csv(OUT/'search.csv',index=False)
    pd.DataFrame(specialists).to_csv(OUT/'specialists.csv',index=False)
    np.savez(CACHE/'scores.npz',ids=d.pcm_hash.to_numpy(str),**saved)
    (OUT/'metrics.json').write_text(json.dumps(dict(labels=LABELS,results=metrics),indent=2)+'\n')
    scores = pd.DataFrame.from_dict(metrics,orient='index').drop(columns='confusion').rename_axis('method')
    scores.to_csv(OUT/'scores.csv')
    print(scores.to_string())


if __name__=='__main__':
    with threadpool_limits(4):
        run()
