"""Run from SER with .venv/bin/python tez_asama18/crossgate_loso.py."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from multimodal import load_inputs,scale,fit,splits,SEEDS,MODES,EMOTIONS,torch,np,pd
from sklearn.metrics import f1_score,balanced_accuracy_score
torch.set_num_threads(3)
df,inputs,_,_=load_inputs()
y=torch.tensor(df.label.values,dtype=torch.long)
stats={key:np.full((len(df),4),np.nan) for key in MODES}
folds=[]
for t,a,b in splits(df,'speaker'):
    x=scale(inputs,a)[1]
    for mode in MODES:
        p=np.mean([fit(x,y,torch.from_numpy(a),torch.from_numpy(b),seed,mode)[1] for seed in SEEDS],axis=0)
        assert np.isnan(stats[mode][b]).all()
        stats[mode][b]=p
        folds.append([t,mode,len(b),int((p.argmax(1)==y[b].numpy()).sum())])
        print(folds[-1],flush=True)
d=df[['name','speaker','speaker_fold','emotion']].copy()
for k,p in stats.items():
    assert np.isfinite(p).all()
    z=p.argmax(1)
    d[k]=np.array(list(EMOTIONS))[z]
    print(k,(z==y.numpy()).sum(),(z==y.numpy()).mean(),f1_score(y,z,average='macro'),balanced_accuracy_score(y,z))
d.to_csv(Path(__file__).with_name('crossgate_loso.csv'),index=False)
