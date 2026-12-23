"""Check the archived out-of-fold outputs with Python's standard library."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def read(path):
    with (ROOT/path).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def check():
    final=read('tez_asama25/predictions.csv')
    key=lambda r:(r['name'],r['speaker'],r['emotion'])
    keys=set(map(key,final))
    assert len(keys)==len(final)==len({r['name'] for r in final})==1735
    assert len({r['speaker'] for r in final})==6
    for stage,column,count in [(14,'predicted',1398),(22,'nested',1443),
                                 (23,'selected',1438),(24,'selected',1434),
                                 (24,'tta_both',1450),(25,'selected',1433)]:
        folder='runs/stage14-selection' if stage==14 else f'tez_asama{stage}'
        rows=read(folder+'/predictions.csv')
        assert len(rows)==len(keys) and set(map(key,rows))==keys
        assert sum(r[column]==r['emotion'] for r in rows)==count
        print(stage,column,count,round(100*count/len(rows),2))
    labels=['Happy','Sad','Calm','Angry']
    metrics=json.loads((ROOT/'tez_asama25/metrics.json').read_text())
    for model,m in metrics.items():
        cm=[[0]*4 for _ in labels]
        for r in final:
            cm[labels.index(r['emotion'])][labels.index(r[model])]+=1
        assert cm==m['confusion'] and sum(cm[i][i] for i in range(4))==m['correct']
    inner=read('tez_asama25/inner.csv')
    speakers=read('tez_asama25/speakers.csv')
    assert len(inner)==len(speakers)==6
    assert {r['speaker'] for r in speakers}=={r['speaker'] for r in final}
    for a,b in zip(inner,speakers):
        assert a['speaker']==b['speaker']
        chosen=max(list(a)[2:],key=lambda k:int(a[k]))
        subset=[r for r in final if r['speaker']==b['speaker']]
        assert chosen==b['method'] and all(r[chosen]==r['selected'] for r in subset)
        assert len(subset)==int(b['n'])==1735-int(a['train_n'])
        assert sum(r['selected']==r['emotion'] for r in subset)==int(b['correct'])
    print('OK')

if __name__=='__main__':
    check()
