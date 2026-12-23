"""RAVDESS speech and TurEV-DB, fixed stage 14 fusion, speaker-held-out tests."""
import hashlib
import io
import json
from itertools import product
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from stage17 import Recognizer, LABELS, OUT, BASE, encode_waveform, combine, gram, train
from veri_hazirla import CLEAN

CACHE = BASE / 'runs/stage20'
DEST = BASE / 'tez_asama20'
ARCHIVE = CACHE / 'Audio_Speech_Actors_01-24.zip'
MAPPING = {2:'Calm', 3:'Happy', 4:'Sad', 5:'Angry'}


def inventory():
    with ARCHIVE.open('rb') as stream:
        if hashlib.file_digest(stream,'md5').hexdigest() != 'bc696df654c87fed845eb13823edef8a':
            raise ValueError('Zenodo checksum mismatch')
    with ZipFile(ARCHIVE) as z:
        files = [p for p in z.namelist() if p.startswith('Actor_') and p.endswith('.wav')]
        assert len(files) == len(set(files)) == 1440
        assert z.testzip() is None
    records = []
    for actor, emotion, intensity, statement, repeat in product(
            range(1,25), MAPPING, (1,2), (1,2), (1,2)):
        name = f'03-01-{emotion:02}-0{intensity}-0{statement}-0{repeat}-{actor:02}.wav'
        path = f'Actor_{actor:02}/{name}'
        assert path in files
        records.append(dict(path=path, speaker=actor, emotion=MAPPING[emotion],
                            intensity=intensity, statement=statement, repeat=repeat))
    return pd.DataFrame(records)


def extract(d):
    model = Recognizer(include_examples=False)
    assert model.names == ['pad','original'] and model.weight == .5
    with ZipFile(ARCHIVE) as z:
        for actor, group in d.groupby('speaker'):
            target = CACHE / f'actor{actor:02}.npz'
            if target.exists():
                continue
            features, hashes = [], []
            for path in group.path:
                raw, sr = sf.read(io.BytesIO(z.read(path)), always_2d=True)
                x = raw.mean(axis=1)
                hashes.append(hashlib.sha256(x.tobytes()).hexdigest())
                b,h = encode_waveform(x,sr,model.names,*model.encoders)
                features.append(combine(b,h,model.weight))
            tmp = target.with_suffix('.tmp.npz')
            np.savez(tmp, x=np.vstack(features), paths=group.path.to_numpy(str), hashes=hashes)
            tmp.replace(target)
            print(f'{actor}/24', flush=True)


def evaluate(en):
    tr = pd.read_csv(CLEAN/'manifest.csv')
    chunks, hashes = [], []
    for actor, group in en.groupby('speaker'):
        with np.load(CACHE/f'actor{actor:02}.npz') as data:
            np.testing.assert_array_equal(data['paths'], group.path)
            chunks.append(data['x'])
            hashes.extend(data['hashes'].tolist())
    en['sha256'] = hashes
    dup = en[en.sha256.duplicated(keep=False)]
    assert dup.path.tolist() == [f'Actor_07/03-01-03-01-02-0{i}-07.wav' for i in (1,2)]
    keep = ~en.sha256.duplicated()
    unique = np.vstack(chunks)[keep.to_numpy()]
    en = en[keep].reset_index(drop=True)
    assert len(en) == 767
    with np.load(OUT/'features.npz') as f, np.load(OUT/'nested.npz') as m:
        np.testing.assert_array_equal(f['ids'],tr.pcm_hash)
        np.testing.assert_array_equal(m['labels'],LABELS)
        np.testing.assert_array_equal(m['names'],['pad','original'])
        assert m['weight'] == .5 and m['gamma'] == .25
        xs = np.vstack([combine(f['base'],f['hubert'],.5), unique])
        alpha = m['alpha']
    assert np.isfinite(xs).all()
    k = gram(xs,xs,.25)
    y = np.array([LABELS.index(e) for e in [*tr.emotion,*en.emotion]])
    n = len(tr)
    np.testing.assert_array_equal(y[:n],tr.label)
    summary, folds = {}, []
    for lang, frame, start in [('tr',tr,0), ('en',en,n)]:
        idx = np.arange(start,start+len(frame))
        other = np.setdiff1d(np.arange(len(y)),idx)
        foreign = train(k[np.ix_(other,other)],y[other],.25)
        if lang == 'en':
            np.testing.assert_allclose(foreign,alpha,atol=1e-7)
        predictions = {'transfer':(k[np.ix_(idx,other)]@foreign+.25).argmax(1),
                       'baseline':np.full(len(idx),-1), 'mixed':np.full(len(idx),-1)}
        for speaker, local in frame.groupby('speaker').indices.items():
            test = idx[local]
            base = np.setdiff1d(idx,test)
            for method, fit_idx in [('baseline',base),('mixed',np.r_[base,other])]:
                assert not np.intersect1d(test,fit_idx).size
                coef = train(k[np.ix_(fit_idx,fit_idx)],y[fit_idx],.25)
                predictions[method][local] = (k[np.ix_(test,fit_idx)]@coef+.25).argmax(1)
            a,b = [int((predictions[m][local]==y[test]).sum()) for m in ('baseline','mixed')]
            folds.append(dict(language=lang,speaker=speaker,n=len(test),
                              baseline_correct=a,mixed_correct=b,delta=b-a))
        summary[lang] = {}
        for method, pred in predictions.items():
            assert (pred>=0).all()
            frame[method] = np.array(LABELS)[pred]
            cm = confusion_matrix(y[idx],pred,labels=range(4))
            summary[lang][method] = dict(correct=int(cm.trace()), n=len(idx),
                accuracy=float(cm.trace()/len(idx)), macro_f1=f1_score(y[idx],pred,average='macro'),
                uar=float(np.mean(cm.diagonal()/cm.sum(1))), confusion=cm.tolist())
    prev = pd.read_csv(OUT/'predictions.csv')
    np.testing.assert_array_equal(prev.name,tr.name)
    np.testing.assert_array_equal(prev['0.5'],tr.baseline)
    DEST.mkdir(exist_ok=True)
    dup.to_csv(DEST/'duplicates.csv',index=False)
    tr[['name','speaker','emotion','transfer','baseline','mixed']].to_csv(DEST/'turev.csv',index=False)
    en.to_csv(DEST/'ravdess.csv',index=False)
    pd.DataFrame(folds).to_csv(DEST/'speakers.csv',index=False)
    report = json.dumps(dict(order=LABELS,results=summary),indent=2)
    (DEST/'metrics.json').write_text(report+'\n')
    for lang, results in summary.items():
        for method, row in results.items():
            print(lang,method,row['correct'],row['accuracy'],row['macro_f1'])


if __name__ == '__main__':
    with threadpool_limits(2):
        d = inventory()
        if not all((CACHE/f'actor{i:02}.npz').exists() for i in range(1,25)):
            extract(d)
        evaluate(d)
