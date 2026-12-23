"""CREMA-D intensity pilot with TurEV-DB, fixed stage 14 features."""
import hashlib
import json
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits
from stage21_data import CACHE, DEST, MAP
from stage17 import Recognizer, LABELS, OUT, encode_waveform, combine, gram, train
from veri_hazirla import CLEAN


def pilot():
    d = pd.read_csv(CACHE/'manifest.csv')
    assert len(d)==7442 and d.name.is_unique
    valid = d.valid & ~d.pcm.duplicated(False)
    en = d[valid & d.code.isin(MAP) & d.sentence.eq('IEO')].copy()
    en['emotion'] = en.code.map(MAP)
    assert len(en)==819 and en.speaker.nunique()==91
    assert en.groupby(['speaker','emotion','intensity']).size().eq(1).all()
    return en.sort_values('name').reset_index(drop=True)


def features(en):
    model = None
    chunks = []
    for i,(actor,group) in enumerate(en.groupby('speaker'),1):
        path = CACHE/f'IEO-{actor}.npz'
        if not path.exists():
            if model is None:
                model = Recognizer(include_examples=False)
                assert model.names==['pad','original'] and model.weight==.5
            rows = []
            for row in group.itertuples():
                wav = CACHE/'AudioWAV'/(row.name+'.wav')
                assert hashlib.sha256(wav.read_bytes()).hexdigest()==row.sha256
                raw,sr = sf.read(wav,always_2d=True)
                b,h = encode_waveform(raw.mean(axis=1),sr,model.names,*model.encoders)
                rows.append(combine(b,h,model.weight))
            tmp = path.with_suffix('.tmp.npz')
            np.savez(tmp,x=np.vstack(rows),ids=group.sha256.to_numpy(str))
            tmp.replace(path)
            if i%10==0 or i==91:
                print(i,'/91',flush=True)
        with np.load(path) as f:
            np.testing.assert_array_equal(f['ids'],group.sha256)
            chunks.append(f['x'])
    return np.vstack(chunks)


def evaluate(en, english):
    tr = pd.read_csv(CLEAN/'manifest.csv')
    with np.load(OUT/'features.npz') as f, np.load(OUT/'nested.npz') as m:
        np.testing.assert_array_equal(f['ids'],tr.pcm_hash)
        np.testing.assert_array_equal(m['names'],['pad','original'])
        np.testing.assert_array_equal(m['labels'],LABELS)
        assert m['weight']==.5 and m['gamma']==.25
        turkish = combine(f['base'],f['hubert'],.5)
    x = np.vstack([turkish,english])
    assert np.isfinite(x).all()
    k = gram(x,x,.25)
    n = len(tr)
    y = np.array([LABELS.index(e) for e in [*tr.emotion,*en.emotion]])
    common = [LABELS.index(e) for e in MAP.values()]
    assert set(common)=={0,1,3}
    ti = np.arange(n)
    tc = ti[np.isin(y[:n],common)]
    ei = np.arange(n,len(y))
    scores, folds = {}, []

    def classify(fit,test,classes):
        assert not np.intersect1d(fit,test).size
        assert set(y[fit])==set(classes)
        # Restrict the argmax to shared classes. The ridge prior is identical
        # across outputs, so changing its common value cannot affect ranking.
        coef = train(k[np.ix_(fit,fit)],y[fit],.25)
        z = k[np.ix_(test,fit)]@coef
        return np.array(classes)[z[:,classes].argmax(1)]

    def record(name,test,p,classes):
        assert np.isin(p,classes).all()
        cm = confusion_matrix(y[test],p,labels=classes)
        scores[name] = dict(labels=[LABELS[i] for i in classes],n=len(test),correct=int(cm.trace()),
            accuracy=float(cm.trace()/len(test)),macro_f1=f1_score(y[test],p,average='macro'),
            uar=float(np.mean(cm.diagonal()/cm.sum(1))),confusion=cm.tolist())
        frame, local = (tr,test) if test.max()<n else (en,test-n)
        frame.loc[local,name] = np.array(LABELS)[p]
        print(name,len(test),cm.trace(),scores[name]['macro_f1'],flush=True)

    def loso(name,idx,frame,local,classes,extra=None):
        p = np.full(len(idx),-1)
        speakers = frame.speaker.to_numpy()[local]
        for actor in np.unique(speakers):
            held = speakers==actor
            test = idx[held]
            fit = idx[~held]
            if extra is not None:
                fit = np.r_[fit,extra]
            p[held] = classify(fit,test,classes)
            folds.append(dict(method=name,speaker=actor,n=len(test),
                              correct=int((p[held]==y[test]).sum())))
        record(name,idx,p,classes)

    for idx,classes in [(ti,list(range(4))),(tc,common)]:
        prefix = f'tr{len(classes)}'
        loso(prefix+'_baseline',idx,tr,idx,classes)
        loso(prefix+'_mixed',idx,tr,idx,classes,ei)
    ref = pd.read_csv(OUT/'predictions.csv')
    np.testing.assert_array_equal(ref.name,tr.name)
    np.testing.assert_array_equal(ref['0.5'],tr.tr4_baseline)
    record('tr3_transfer',tc,classify(ei,tc,common),common)
    record('en3_transfer',ei,classify(tc,ei,common),common)
    loso('en3_baseline',ei,en,ei-n,common)
    en['heard_target'] = en.voice_vote==en.code.str[0]
    for method in ('en3_transfer','en3_baseline'):
        en[method+'_correct'] = en[method]==en.emotion
    summary = en.groupby('intensity')[['heard_target','en3_transfer_correct','en3_baseline_correct']].sum()
    summary['n'] = en.groupby('intensity').size()
    DEST.mkdir(exist_ok=True)
    summary.to_csv(DEST/'intensity.csv')
    print(summary)
    tr[['name','speaker','emotion']+[key for key in scores if key.startswith('tr')]].to_csv(DEST/'turev.csv',index=False)
    en.to_csv(DEST/'cremad.csv',index=False)
    pd.DataFrame(folds).to_csv(DEST/'speakers.csv',index=False)
    (DEST/'metrics.json').write_text(json.dumps(scores,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        data = pilot()
        evaluate(data,features(data))
