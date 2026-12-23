"""Recalculate stage 19 metrics independently from the exported predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
folder = root / 'tez_asama19'
report = json.loads((folder/'metrics.json').read_text())
order = report['order']
assert order == ['happy', 'sad', 'calm', 'angry']
for name, cols in [('synthetic',['deployed','synthetic_only','synthetic_mixed']),
                   ('human',['human_only','human_mixed'])]:
    d = pd.read_csv(folder/f'{name}.csv')
    if name == 'synthetic':
        assert len(d)==200 and d.id.is_unique and d.speaker_id.nunique()==5
        assert d.groupby(['speaker_id','emotion']).size().eq(10).all()
        assert d['style'].eq('normal').all() and d.duration.between(.2,6).all()
    else:
        ref = pd.read_csv(root/'runs/stage14-pad-raw/predictions.csv')
        assert len(d)==1735 and d.speaker.nunique()==6
        assert ref[['name','speaker','emotion']].equals(d[['name','speaker','emotion']])
        assert ref['0.5'].str.lower().equals(d.human_only)
    truth = d.emotion.str.lower()
    for col in cols:
        result = report['results'][col]
        cm = pd.crosstab(truth,d[col]).reindex(index=order,columns=order,fill_value=0).to_numpy()
        assert cm.tolist()==result['confusion'] and cm.sum()==len(d)==result['n']
        assert cm.trace()==result['correct']
        np.testing.assert_allclose(cm.trace()/len(d),result['accuracy'])
        np.testing.assert_allclose((2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean(),result['macro_f1'])
        print(col,cm.trace(),len(d),round(result['macro_f1'],4))
    a,b = [d[c].eq(truth) for c in cols[-2:]]
    print('Gains',sum(~a&b),'losses',sum(a&~b))
