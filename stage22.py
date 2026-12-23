"""TurEV-DB: four-way nested speaker validation with a gated Sad/Calm expert."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from veri_hazirla import BASE, CLEAN, EMOTIONS

CACHE = BASE/'runs/stage22'
OUT = BASE/'tez_asama22'
REF = BASE/'runs/stage14-pad-raw'
LABELS = list(EMOTIONS)
assert LABELS==['Happy','Sad','Calm','Angry']
PAIR = [1,2]
RIDGES = {'standard':.25,'weak':.04,'strong':1.0}


def manifest():
    d = pd.read_csv(CLEAN/'manifest.csv')
    assert d.pcm_hash.is_unique and len(d)==1735 and d.speaker.nunique()==6
    np.testing.assert_array_equal(np.array(LABELS)[d.label], d.emotion)
    return d


def cosine(x):
    z = normalize(x.astype(float))
    return z@z.T


def mean_cos(x):
    return sum(cosine(layer) for layer in x.transpose(1,0,2))/x.shape[1]


def representations(d):
    ids = d.pcm_hash.to_numpy(str)
    with np.load(REF/'features.npz') as f:
        np.testing.assert_array_equal(f['ids'],ids)
        base = f['base'].astype(float)
        b = cosine(base-base.mean(1,keepdims=True))
        h = mean_cos(f['hubert'])
    with np.load(CLEAN/'large_frames.npz') as f:
        np.testing.assert_array_equal(f['ids'],ids)
        assert str(f['revision'])=='cdcbc0964e2fa3092f79937287d4222056bc12fc'
        frames = f['X']
        assert f['lengths'].sum()==len(frames)
        parts = np.split(frames,np.cumsum(f['lengths'])[:-1])
        pooled = np.stack([np.r_[v.mean(0),v.std(0)] for v in parts]).astype(float)
        large = cosine(pooled-pooled.mean(1,keepdims=True))
    control = (b+h)/2
    yield 'control',control
    yield 'large',large
    yield 'hubert',h
    yield 'large_hubert', (large+h)/2
    enc = {}
    for model in ('wavlm','xlsr'):
        with np.load(CACHE/(model+'.npz')) as f:
            np.testing.assert_array_equal(f['ids'],ids)
            np.testing.assert_array_equal(f['layers'],np.arange(3,25,3))
            assert min(f['checks'])>.999
            x = f['X']
        assert x.shape==(len(d),8,2048) and np.isfinite(x).all()
        early = mean_cos(x[:,:2])
        middle = mean_cos(x[:,2:6])
        late = mean_cos(x[:,6:])
        enc[model] = (early+2*middle+late)/4
        yield model,enc[model]
        yield model+'_early',early
        yield model+'_middle',middle
        yield model+'_late',late
        yield model+'_std',mean_cos(x[:,:,1024:])
        yield 'control_'+model,.75*control+.25*enc[model]
    w,r = enc['wavlm'],enc['xlsr']
    yield 'large_hubert_wavlm',(large+h+w)/3
    yield 'large_hubert_xlsr',(large+h+r)/3
    yield 'large_hubert_wavlm_xlsr',(large+h+w+r)/4
    yield 'base_hubert_wavlm_xlsr',(b+h+w+r)/4
    yield 'all',(b+h+large+w+r)/5
    yield 'control_plus',.7*control+.1*(large+w+r)


def gram(sim):
    return np.exp(-.25*np.maximum(1-sim,0))


def fit(k,y,a,b,lam,classes):
    train = a if len(classes)==4 else a[np.isin(y[a],classes)]
    matrix = k[np.ix_(train,train)]
    matrix.flat[::len(train)+1] += lam
    target = np.eye(4)[y[train]][:,classes]
    prior = 1/len(classes)
    coef = solve(matrix,target-prior,assume_a='pos',check_finite=False)
    return k[np.ix_(b,train)]@coef+prior


def folds(groups):
    people = np.unique(groups)
    for count in (1,2):
        for held in combinations(range(len(people)),count):
            test = np.isin(groups,people[list(held)])
            yield held,np.flatnonzero(~test),np.flatnonzero(test)


def crossfit(k,y,groups,lam):
    people = np.unique(groups)
    # First four columns are class scores. Last two use only the training
    # Sad and Calm rows, yet predict every test row without its true label.
    outer = np.full((len(y),6),np.nan)
    inner = np.full((len(people),len(y),6),np.nan)
    for held,a,b in folds(groups):
        z = np.column_stack([fit(k,y,a,b,lam,classes) for classes in (list(range(4)),PAIR)])
        if len(held)==1:
            outer[b] = z
        else:
            for i in held:
                val = groups[b]!=people[i]
                inner[i,b[val]] = z[val]
    assert np.isfinite(outer).all()
    for i,s in enumerate(people):
        assert np.isnan(inner[i,groups==s]).all() and np.isfinite(inner[i,groups!=s]).all()
    return outer,inner


def route(main,binary):
    top = np.argsort(-main,axis=1,kind='stable')[:,:2]
    gate = np.isin(top,PAIR).all(1)
    pred = top[:,0].copy()
    pred[gate] = np.array(PAIR)[binary[gate].argmax(1)]
    return pred,gate


def select(d,names,outer,inner):
    y = d.label.to_numpy()
    groups = d.speaker.to_numpy()
    rows,validation = [],[]
    out = np.full((len(y),6),np.nan)
    chosen = np.full(len(y),-1)
    for i,s in enumerate(np.unique(groups)):
        b = np.flatnonzero(groups==s)
        a = np.flatnonzero(groups!=s)
        v = inner[:,i][:,a]
        assert np.isfinite(v).all() and np.isnan(inner[:,i,b]).all()
        scores = v[:,:,:4]
        correct = (scores.argmax(2)==y[a]).sum(1)
        mse = ((scores-np.eye(4)[y[a]])**2).mean((1,2))
        primary = min(range(len(names)),key=lambda j:(-correct[j],mse[j],j))
        # Expert choice is based only on total validation accuracy after routing.
        gated = np.array([(route(scores[primary],z[:,4:])[0]==y[a]).sum() for z in v])
        expert = int(gated.argmax())
        use = gated[expert]>correct[primary]
        out[b,:4] = outer[primary,b,:4]
        out[b,4:] = outer[expert,b,4:]
        chosen[b] = route(out[b,:4],out[b,4:])[0] if use else out[b,:4].argmax(1)
        rows.append(dict(speaker=s,n=len(b),primary=names[primary],specialist=names[expert],
                         enabled=bool(use),inner_n=len(a),inner_primary=correct[primary],
                         inner_specialist=gated[expert]))
        for j,name in enumerate(names):
            validation.append(dict(speaker=s,name=name,n=len(a),correct=correct[j],mse=mse[j],
                                   routed_correct=gated[j]))
    assert np.isfinite(out).all() and (chosen>=0).all()
    return out,chosen,pd.DataFrame(rows),pd.DataFrame(validation)


def result(y,p):
    cm = confusion_matrix(y,p,labels=range(4))
    return dict(correct=int(cm.trace()),n=len(y),accuracy=float(cm.trace()/len(y)),
                macro_f1=f1_score(y,p,average='macro'),uar=float(np.mean(cm.diagonal()/cm.sum(1))),
                pair_errors=int(cm[1,2]+cm[2,1]),confusion=cm.tolist())


def report(d,names,outer,inner):
    y = d.label.to_numpy()
    out,chosen,fold,valid = select(d,names,outer,inner)
    main = out[:,:4].argmax(1)
    routed,gate = route(out[:,:4],out[:,4:])
    frame = d[['name','speaker','emotion']].copy()
    frame['gate'] = gate
    frame['expert_on'] = gate & d.speaker.isin(fold.speaker[fold.enabled]).to_numpy()
    metrics = {}
    for key,pred in [(name,z[:,:4].argmax(1)) for name,z in zip(names,outer)]+[
            ('nested_main',main),('nested_expert',routed),('nested',chosen)]:
        frame[key] = np.array(LABELS)[pred]
        metrics[key] = result(y,pred)
    ref = pd.read_csv(REF/'predictions.csv')
    np.testing.assert_array_equal(ref.name,d.name)
    np.testing.assert_array_equal(ref['0.5'],frame.control_standard)
    for key in ('control_standard','nested_main','nested_expert','nested'):
        fold[key] = frame[key].eq(frame.emotion).groupby(frame.speaker).sum().to_numpy()
    OUT.mkdir(exist_ok=True)
    fold.to_csv(OUT/'speakers.csv',index=False)
    valid.to_csv(OUT/'inner.csv',index=False)
    frame.to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame.from_dict(metrics,orient='index').drop(columns='confusion').rename_axis(
        'method').to_csv(OUT/'scores.csv')
    (OUT/'metrics.json').write_text(json.dumps(dict(labels=LABELS,results=metrics),indent=2)+'\n')
    np.savez(CACHE/'scores.npz',names=names,outer=outer,inner=inner,ids=d.pcm_hash.to_numpy(str))
    print(fold.to_string(index=False))
    print('Nested',metrics['nested'])


def run():
    d = manifest()
    names,outer,inner = [],[],[]
    for name,sim in representations(d):
        k = gram(sim)
        for label,lam in RIDGES.items():
            a,b = crossfit(k,d.label.to_numpy(),d.speaker.to_numpy(),lam)
            names.append(name+'_'+label)
            outer.append(a)
            inner.append(b)
        print('Completed',name,flush=True)
    report(d,names,np.stack(outer),np.stack(inner))


if __name__=='__main__':
    with threadpool_limits(4):
        run()
