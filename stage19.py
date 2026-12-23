"""Fixed four-emotion pilot. Synthetic targets are TTS intentions."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from stage17 import Recognizer, LABELS, OUT, BASE, encode_waveform, combine, gram, train
from veri_hazirla import CLEAN

DEST = BASE / 'runs/stage19'
SOURCE = DEST / 'pilot.parquet'
SHAS = [
    '5c8d0db14441d969d787e5be2c0c37c8ab552e26e18a5ffcb67a6b082810900c',
    '427edd3439dbb7bc4329c404cb05bbaa591ea7252a383c378e282fa44c1de829',
    '62886cc22c43f4baf71616e988ec8ccf5cf9633c528ce54c465bde31216c915c',
    '564d3993bbb6db936a560257c952207846380675f3d503b18eccf9a7b6464944',
    '674c3e024d1e2b429c42c47c3d37f395e5dc00eff3324e12d7aa1d8378e63e25',
]
FILES = [SOURCE] + [DEST/f'part{i}.parquet' for i in range(1,5)]
CLASSES = [s.lower() for s in LABELS]


def sample():
    frames = []
    for i, path in enumerate(FILES):
        with path.open('rb') as file:
            assert hashlib.file_digest(file, 'sha256').hexdigest() == SHAS[i]
        frame = pq.read_table(path, columns=['id','speaker_id','emotion','duration','style','text']).to_pandas()
        frames.append(frame.assign(part=i, row=np.arange(len(frame))))
    d = pd.concat(frames, ignore_index=True)
    assert len(d) == 9783 and d.id.is_unique
    d = d[d.emotion.isin(CLASSES) & (d['style'] == 'normal') & d.duration.between(.2,6)]
    print(pd.crosstab(d.speaker_id, d.emotion), flush=True)
    d = d.sort_values('id').groupby(['speaker_id','emotion']).sample(n=10, random_state=19).sort_index()
    assert len(d)==200 and d.text.is_unique
    return d.reset_index(drop=True)


def extract(d):
    model = Recognizer(include_examples=False)
    rows, hashes, ids = [], [], []
    for part, group in d.groupby('part'):
        picked = set(group.row)
        offset = 0
        for batch in pq.ParquetFile(FILES[part]).iter_batches(batch_size=32, columns=['audio','id']):
            for j, item in enumerate(batch.column(0)):
                if offset+j not in picked:
                    continue
                raw, sr = sf.read(io.BytesIO(item.as_py()['bytes']))
                assert raw.ndim == 1 and .2 <= len(raw)/sr <= 6
                ids.append(batch.column(1)[j].as_py())
                hashes.append(hashlib.sha256(raw.tobytes()).hexdigest())
                b,h = encode_waveform(raw,sr,model.names,*model.encoders)
                rows.append(combine(b,h,model.weight))
                if len(rows)%20 == 0:
                    print(len(rows), flush=True)
            offset += len(batch)
    assert len(set(hashes)) == len(d) and ids == d.id.tolist()
    np.savez(DEST/'pilot.npz', ids=ids, x=np.vstack(rows), hashes=hashes,
             weight=model.weight, names=model.names)


def evaluate(d):
    with np.load(DEST/'pilot.npz') as data, np.load(OUT/'nested.npz') as m, np.load(OUT/'features.npz') as f:
        real = pd.read_csv(CLEAN/'manifest.csv')
        np.testing.assert_array_equal(f['ids'],real.pcm_hash.to_numpy(str))
        np.testing.assert_array_equal(data['ids'],d.id.to_numpy(str))
        np.testing.assert_array_equal(m['labels'],LABELS)
        np.testing.assert_array_equal(data['names'],m['names'])
        assert data['weight'] == m['weight'] == .5
        gamma = float(m['gamma'])
        x = combine(f['base'],f['hubert'],m['weight'])
        s = data['x']
        alpha = m['alpha']
    k = gram(np.vstack([x,s]),np.vstack([x,s]),gamma)
    assert np.isfinite(k).all()
    n = len(x)
    y = np.r_[real.label.to_numpy(), d.emotion.map(CLASSES.index).to_numpy()]
    summary = {}
    def record(frame, name, truth, pred):
        assert (pred>=0).all()
        frame[name] = np.array(CLASSES)[pred]
        summary[name] = dict(correct=int((truth==pred).sum()), n=len(pred),
                             accuracy=float((truth==pred).mean()),
                             macro_f1=f1_score(truth,pred,average='macro'),
                             confusion=confusion_matrix(truth,pred,labels=range(4)).tolist())
    record(d,'deployed',y[n:],(k[n:,:n]@alpha+.25).argmax(1))
    for frame, start, key, prefix in [(d,n,'speaker_id','synthetic'),(real,0,'speaker','human')]:
        for mixed in [False,True]:
            pred = np.full(len(frame),-1)
            for indices in frame.groupby(key).indices.values():
                test = indices+start
                mask = np.full(len(y),mixed)
                mask[start:start+len(frame)] = True
                mask[test] = False
                fit = train(k[np.ix_(mask,mask)],y[mask],.25)
                pred[indices] = (k[np.ix_(test,mask)]@fit+.25).argmax(1)
            record(frame,prefix+('_mixed' if mixed else '_only'),y[start:start+len(frame)],pred)
    previous = pd.read_csv(OUT/'predictions.csv')
    np.testing.assert_array_equal(previous['0.5'].str.lower(),real.human_only)
    dest = BASE/'tez_asama19'
    dest.mkdir(exist_ok=True)
    d.drop(columns='text').to_csv(dest/'synthetic.csv',index=False)
    real[['name','speaker','emotion','human_only','human_mixed']].to_csv(dest/'human.csv',index=False)
    report = json.dumps(dict(order=CLASSES,results=summary),indent=2)
    (dest/'metrics.json').write_text(report+'\n')
    print(report)


if __name__ == '__main__':
    with threadpool_limits(2):
        pilot = sample()
        if not (DEST/'pilot.npz').exists():
            extract(pilot)
        evaluate(pilot)
