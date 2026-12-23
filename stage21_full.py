"""Stage 21 extension. Four-class, speaker-held-out TurEV-DB scoring."""
import json
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.linalg import solve, cholesky, solve_triangular
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from stage21_expand import inventory, load, EXTRA
from stage21_data import CACHE, ROOT
from stage17 import LABELS, OUT, combine
from veri_hazirla import CLEAN

DEST = ROOT/'tez_asama21_genis'
# (English per-record loss weight, downweight disputed votes, HuBERT fraction)
CONFIGS = {
    'control':(0,False,.5),
    'full':(1,False,.5),
    'quarter':(.25,False,.5),
    'light':(.05,False,.5),
    'votes':(.25,True,.5),
    'votes_full':(1,True,.5),
    'speaker_intercepts':(.25,False,.5),
    'speaker_votes':(.25,True,.5),
    'more_hubert':(.25,False,.75),
    'more_base':(.25,False,.25),
}
# Turkish regularization, inverse-frequency weighting, extra calm weight
PENALTIES = {'standard':(.25,False,1.),'balanced':(.25,True,1.),
             'calm':(.25,False,1.5),'strong':(.75,False,1.),'weak':(.08,False,1.)}


def turkish():
    tr = pd.read_csv(CLEAN/'manifest.csv')
    assert len(tr)==1735 and tr.speaker.nunique()==6
    with np.load(OUT/'features.npz') as f:
        np.testing.assert_array_equal(f['ids'],tr.pcm_hash)
        x = combine(f['base'],f['hubert'],.5)
    np.testing.assert_array_equal(np.array(LABELS)[tr.label],tr.emotion)
    return tr,x


def foreign_weights(en):
    counts = pd.read_csv(CACHE/'tabulatedVotes.csv',index_col=0)
    votes = counts.loc[(counts.index>=100000)&(counts.index<200000)].set_index('fileName')
    assert votes.index.is_unique and len(votes)==7442
    v = votes.loc[en.name,list('ADFHNS')].to_numpy(float)
    col = np.array([list('ADFHNS').index(c[0]) for c in en.code])
    share = v[np.arange(len(v)),col]/v.sum(1)
    assert np.isfinite(share).all()
    return .2+.8*share


def kernel(x,hub):
    # The cached two branches each have squared norm 0.5.
    z = x.copy()
    z[:,:1536] *= np.sqrt(2*(1-hub))
    z[:,1536:] *= np.sqrt(2*hub)
    np.testing.assert_allclose(np.sum(z*z,axis=1),1,atol=1e-6)
    return np.exp(-.25*np.maximum(1-z@z.T,0))


def condition(k,n,targets,weights):
    """Eliminate the fixed English block of weighted ridge via Schur complement."""
    if weights is None:
        return k[:n,:n],np.zeros((n,4))
    a = k[n:,n:].copy()
    a.flat[::len(a)+1] += .25/weights
    L = cholesky(a,lower=True,check_finite=False)
    h = solve_triangular(L,k[n:,:n],lower=True,check_finite=False)
    b = solve_triangular(L,targets,lower=True,check_finite=False)
    return k[:n,:n]-h.T@h,h.T@b


def ridge_predict(k,offset,y,a,b,params):
    lam,balance,calm = params
    weights = np.ones(len(a))
    if balance:
        counts = np.bincount(y[a],minlength=4)
        weights *= len(a)/(4*counts[y[a]])
    weights[y[a]==LABELS.index('Calm')] *= calm
    reg = k[np.ix_(a,a)]
    reg.flat[::len(a)+1] += lam/weights
    alpha = solve(reg,np.eye(4)[y[a]]-.25-offset[a],assume_a='pos',check_finite=False)
    return offset[b]+k[np.ix_(b,a)]@alpha+.25


def crossfit(k,offset,tr,params):
    # Pairwise exclusions serve both choices of outer and inner speaker.
    y = tr.label.to_numpy()
    group = tr.speaker.to_numpy()
    speakers = np.unique(group)
    outer = np.full((len(y),4),np.nan)
    inner = np.full((len(speakers),len(y),4),np.nan)
    for i,s in enumerate(speakers):
        test = group==s
        outer[test] = ridge_predict(k,offset,y,np.flatnonzero(~test),np.flatnonzero(test),params)
    for i,j in combinations(range(len(speakers)),2):
        hold = np.isin(group,speakers[[i,j]])
        b = np.flatnonzero(hold)
        z = ridge_predict(k,offset,y,np.flatnonzero(~hold),b,params)
        for out,val in [(i,j),(j,i)]:
            mask = group[b]==speakers[val]
            inner[out,b[mask]] = z[mask]
    assert np.isfinite(outer).all()
    for i,s in enumerate(speakers):
        assert np.isnan(inner[i,group==s]).all() and np.isfinite(inner[i,group!=s]).all()
    return outer,inner


def candidates(tr,x,en,xe):
    all_x = np.vstack([x,xe])
    targets = np.eye(4)[en.emotion.map(LABELS.index).to_numpy()]-.25
    trust = foreign_weights(en)
    en['vote_weight'] = trust
    outer,inner = {},{}
    last_hub = None
    for name,(weight,by_vote,hub) in CONFIGS.items():
        if hub!=last_hub:
            k = kernel(all_x,hub)
            last_hub = hub
        w = weight*(trust if by_vote else np.ones(len(en))) if weight else None
        # A random-intercept kernel on training speakers. Different speakers
        # have zero cross term, including all test-to-train kernel entries.
        if name.startswith('speaker_'):
            work = k.copy()
            for start,frame in [(0,tr),(len(tr),en)]:
                for group in frame.groupby('speaker').indices.values():
                    idx = group+start
                    work[np.ix_(idx,idx)] += .1
        else:
            work = k
        residual,offset = condition(work,len(tr),targets,w)
        del work
        for key,params in PENALTIES.items():
            if not weight and key!='standard':
                continue
            candidate = name+'_'+key
            outer[candidate],inner[candidate] = crossfit(residual,offset,tr,params)
        print('Fitted',name,flush=True)
    return outer,inner


def select(tr,outer,inner):
    choices,valid = [],[]
    names = list(outer)
    y = tr.label.to_numpy()
    z = np.full((len(tr),4),np.nan)
    for i,s in enumerate(sorted(tr.speaker.unique())):
        test = tr.speaker.to_numpy()==s
        a = np.flatnonzero(~test)
        ranks = []
        for key in names:
            pred = inner[key][i,a]
            correct = int((pred.argmax(1)==y[a]).sum())
            mse = float(np.mean((pred-np.eye(4)[y[a]])**2))
            ranks.append((-correct,mse,key))
            valid.append(dict(speaker=s,method=key,n=len(a),correct=correct,mse=mse))
        pick = min(ranks)[2]
        z[test] = outer[pick][test]
        choices.append(dict(speaker=s,selected=pick))
    assert np.isfinite(z).all()
    return z,pd.DataFrame(choices),pd.DataFrame(valid)


def summary(y,z):
    p = z.argmax(1)
    cm = confusion_matrix(y,p,labels=range(4))
    return dict(correct=int(cm.trace()),n=len(y),accuracy=float(cm.trace()/len(y)),
                macro_f1=f1_score(y,p,average='macro'),
                uar=float(np.mean(cm.diagonal()/cm.sum(1))),confusion=cm.tolist())


def report(tr,en,outer,inner):
    selected,choices,valid = select(tr,outer,inner)
    y = tr.label.to_numpy()
    output = tr[['name','speaker','emotion']].copy()
    metrics = {}
    for name,z in {**outer,'nested':selected}.items():
        output[name] = np.array(LABELS)[z.argmax(1)]
        metrics[name] = summary(y,z)
    ref = pd.read_csv(OUT/'predictions.csv')
    np.testing.assert_array_equal(ref.name,tr.name)
    np.testing.assert_array_equal(ref['0.5'],output.control_standard)
    DEST.mkdir(exist_ok=True)
    valid.to_csv(DEST/'inner.csv',index=False)
    output.to_csv(DEST/'predictions.csv',index=False)
    en[['name','speaker','sentence','emotion','voice_vote','vote_weight','sha256']].to_csv(DEST/'cremad.csv',index=False)
    for name in ['control_standard','full_standard','nested']:
        choices[name] = output[name].eq(output.emotion).groupby(tr.speaker).sum().to_numpy()
        print(name,metrics[name])
    choices['n'] = tr.groupby('speaker').size().to_numpy()
    choices.to_csv(DEST/'speakers.csv',index=False)
    (DEST/'metrics.json').write_text(json.dumps(dict(labels=LABELS,results=metrics),indent=2)+'\n')
    pd.DataFrame.from_dict(metrics,orient='index').drop(columns='confusion').rename_axis(
        'method').sort_values('correct',ascending=False).to_csv(DEST/'adaylar.csv')
    np.savez(EXTRA/'scores.npz',**outer,nested=selected)
    np.savez(EXTRA/'inner.npz',**inner)


def main():
    tr,x = turkish()
    en = inventory()
    outer,inner = candidates(tr,x,en,load(en))
    report(tr,en,outer,inner)


if __name__=='__main__':
    with threadpool_limits(3):
        main()
