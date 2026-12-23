"""Verify stage 21 exported predictions, pilot composition and listening votes."""
import hashlib
import json

import numpy as np
import pandas as pd

from stage21_data import ROOT, CACHE, DEST, MAP

en = pd.read_csv(DEST/'cremad.csv')
tr = pd.read_csv(DEST/'turev.csv')
folds = pd.read_csv(DEST/'speakers.csv')
summary = pd.read_csv(DEST/'intensity.csv').set_index('intensity')
metrics = json.loads((DEST/'metrics.json').read_text())
ref = pd.read_csv(ROOT/'runs/stage14-pad-raw/predictions.csv')
assert len(tr)==1735 and tr.speaker.nunique()==6
assert tr[['name','speaker','emotion']].equals(ref[['name','speaker','emotion']])
assert tr.tr4_baseline.equals(ref['0.5'])
assert len(en)==819 and en.speaker.nunique()==91 and en.pcm.is_unique
assert en.sentence.eq('IEO').all() and en.emotion.equals(en.code.map(MAP))
assert set(en.intensity)=={'LO','MD','HI'}
assert en.groupby(['speaker','emotion','intensity']).size().eq(1).all()
votes = pd.read_csv(CACHE/'tabulatedVotes.csv',index_col=0)
voice = votes[(votes.index>=100000)&(votes.index<200000)].set_index('fileName')
assert len(voice)==7442 and voice.index.is_unique
for r in en.itertuples():
    assert r.name==f'{r.speaker}_IEO_{r.code}_{r.intensity}'
    assert hashlib.sha256((CACHE/'AudioWAV'/(r.name+'.wav')).read_bytes()).hexdigest()==r.sha256
    counts = voice.loc[r.name,list('ADFHNS')].astype(int)
    top = set(counts[counts==counts.max()].index)
    assert top==set(r.voice_vote.split(':'))
    assert r.heard_target==(top=={r.code[0]})
for method, values in metrics.items():
    frame = en if method.startswith('en') else tr
    labels = values['labels']
    assert set(labels)==set(MAP.values()) | ({'Calm'} if '4' in method else set())
    d = frame[frame.emotion.isin(labels)]
    assert frame[method].notna().sum()==len(d)
    cm = pd.crosstab(d.emotion,d[method]).loc[labels,labels].to_numpy()
    assert cm.sum()==values['n']==len(d) and cm.tolist()==values['confusion']
    assert cm.trace()==values['correct']
    np.testing.assert_allclose(cm.trace()/len(d),values['accuracy'])
    np.testing.assert_allclose(np.mean(cm.diagonal()/cm.sum(1)),values['uar'])
    np.testing.assert_allclose(np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))),values['macro_f1'])
    if not method.endswith('transfer'):
        f = folds[folds.method==method].set_index('speaker').sort_index()
        np.testing.assert_array_equal(d.groupby('speaker').size(),f.n)
        np.testing.assert_array_equal(d[method].eq(d.emotion).groupby(d.speaker).sum(),f.correct)
    print(method,cm.trace(),len(d),round(values['accuracy']*100,2),round(values['macro_f1'],4))
for level,g in en.groupby('intensity'):
    assert summary.at[level,'n']==len(g)==273
    assert summary.at[level,'heard_target']==g.heard_target.sum()
    for method in ('en3_transfer','en3_baseline'):
        assert summary.at[level,method+'_correct']==g[method].eq(g.emotion).sum()
for prefix in ('tr4','tr3'):
    a,b = [tr[prefix+'_'+method].eq(tr.emotion) for method in ('baseline','mixed')]
    change = b.astype(int)-a.astype(int)
    print(prefix,'gained',sum(~a&b),'lost',sum(a&~b))
    print(change.groupby(tr.speaker).sum().to_dict(),change.groupby(tr.emotion).sum().to_dict())
