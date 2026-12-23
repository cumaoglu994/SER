"""Check exported stage 20 predictions against source WAVs and stage 14."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import soundfile as sf

root = Path(__file__).resolve().parent
out = root/'tez_asama20'
tr = pd.read_csv(out/'turev.csv')
en = pd.read_csv(out/'ravdess.csv')
folds = pd.read_csv(out/'speakers.csv')
ref = pd.read_csv(root/'runs/stage14-pad-raw/predictions.csv')
metrics = json.loads((out/'metrics.json').read_text())
labels = ['Happy','Sad','Calm','Angry']
assert metrics['order']==labels
assert len(tr)==1735 and tr.speaker.nunique()==6
assert tr[['name','speaker','emotion']].equals(ref[['name','speaker','emotion']])
assert tr.baseline.equals(ref['0.5'])
assert len(en)==767 and en.path.is_unique and en.sha256.is_unique
duplicates = pd.read_csv(out/'duplicates.csv')
assert duplicates.sha256.nunique()==1 and len(duplicates)==2
assert duplicates.path.isin(en.path).tolist()==[True,False]
all_records = pd.concat([en,duplicates.iloc[[1]]],ignore_index=True)
assert all_records.path.is_unique and all_records.speaker.nunique()==24
assert all_records.groupby(['speaker','emotion']).size().eq(8).all()
assert len(folds)==30
archive = root/'runs/stage20/Audio_Speech_Actors_01-24.zip'
with archive.open('rb') as f:
    assert hashlib.file_digest(f,'md5').hexdigest()=='bc696df654c87fed845eb13823edef8a'
with ZipFile(archive) as z:
    for row in all_records.itertuples():
        source, channel, code, strength, phrase, repeat, actor = map(int,Path(row.path).stem.split('-'))
        assert (source,channel,actor)==(3,1,row.speaker)
        assert (strength,phrase,repeat)==(row.intensity,row.statement,row.repeat)
        assert ['Calm','Happy','Sad','Angry'][code-2]==row.emotion and 2<=code<=5
        raw,sr = sf.read(io.BytesIO(z.read(row.path)),always_2d=True)
        assert hashlib.sha256(raw.mean(1).tobytes()).hexdigest()==row.sha256

for lang, frame in [('tr',tr),('en',en)]:
    for method in ['transfer','baseline','mixed']:
        row = metrics['results'][lang][method]
        cm = pd.crosstab(frame.emotion,frame[method]).loc[labels,labels].to_numpy()
        assert cm.tolist()==row['confusion'] and cm.sum()==len(frame)==row['n']
        assert cm.trace()==row['correct']
        np.testing.assert_allclose(cm.trace()/len(frame),row['accuracy'])
        np.testing.assert_allclose((cm.diagonal()/cm.sum(1)).mean(),row['uar'])
        np.testing.assert_allclose((2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean(),row['macro_f1'])
        print(lang,method,cm.trace(),len(frame),row['accuracy'],row['macro_f1'])
    a,b = [frame[method].eq(frame.emotion) for method in ('baseline','mixed')]
    saved = folds[folds.language==lang].set_index('speaker').sort_index()
    np.testing.assert_array_equal(frame.groupby('speaker').size(),saved.n)
    np.testing.assert_array_equal(a.groupby(frame.speaker).sum(),saved.baseline_correct)
    np.testing.assert_array_equal(b.groupby(frame.speaker).sum(),saved.mixed_correct)
    np.testing.assert_array_equal(saved.mixed_correct-saved.baseline_correct,saved.delta)
    print(lang,'gained',sum(~a&b),'lost',sum(a&~b),'speaker changes',saved.delta.tolist())
