"""Check CREMA-D WAVs against the upstream Git LFS pointers."""
import hashlib
import io
import json
import tarfile
from pathlib import Path

import pandas as pd
import soundfile as sf
import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'runs/stage21'
DEST = ROOT/'tez_asama21'
COMMIT = '1658cd342dff90010aa843eaeebd53610a08b1dc'
MAP = {'HAP':'Happy','SAD':'Sad','ANG':'Angry'}


def blob(data):
    return hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()


def inventory():
    tree = json.loads((CACHE/'tree.json').read_text())
    assert tree['sha']==COMMIT and not tree['truncated']
    ids = {f['path']:f['sha'] for f in tree['tree']}
    for file in ('summaryTable.csv','tabulatedVotes.csv'):
        assert blob((CACHE/file).read_bytes()) == ids['processedResults/'+file]
    ratings = pd.read_csv(CACHE/'summaryTable.csv').set_index('FileName')
    assert len(ratings)==7442 and ratings.index.is_unique
    rows = []
    folder = CACHE/'AudioWAV'
    folder.mkdir(exist_ok=True)
    with tarfile.open(CACHE/'crema_d.tar.gz','r|gz') as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.endswith('.wav'):
                continue
            name = Path(entry.name).stem
            if name == "1040_ITH_SAD_X":
                name = "1040_ITH_SAD_XX"
            assert name in ratings.index
            data = archive.extractfile(entry).read()
            digest = hashlib.sha256(data).hexdigest()
            pointer = f'version https://git-lfs.github.com/spec/v1\noid sha256:{digest}\nsize {len(data)}\n'
            assert blob(pointer.encode()) == ids[f'AudioWAV/{name}.wav'], name
            audio,sr = sf.read(io.BytesIO(data), always_2d=True)
            speaker,sentence,target,intensity = name.split('_')
            rows.append(dict(name=name,speaker=int(speaker),sentence=sentence,code=target,
                             intensity=intensity,voice_vote=ratings.at[name,'VoiceVote'],
                             sha256=digest,pcm=hashlib.sha256(audio.tobytes()).hexdigest(),
                             seconds=len(audio)/sr,valid=bool(np.ptp(audio)>0 and len(audio)>=sr*.2)))
            (folder/(name+'.wav')).write_bytes(data)
    df = pd.DataFrame(rows).sort_values('name')
    assert len(df)==df.name.nunique()==7442
    print(len(df),df.speaker.nunique(),df.pcm.nunique(),df.valid.sum())
    print(df[~df.valid | df.pcm.duplicated(False)].iloc[:15,:6])
    df.to_csv(CACHE/'manifest.csv',index=False)


if __name__=='__main__':
    inventory()
