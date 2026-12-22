"""Yalnız eğitim konuşmacıları arasında aynı sınıftan özellik karışımları."""
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from stage8 import check_data,blocks,partition,transform,splits,SEED,GAMMA,fit,LABELS


def partners(a,groups,y):
    rng = np.random.default_rng(SEED)
    return np.array([rng.choice(a[(groups[a]!=groups[i]) & (y[a]==y[i])]) for i in a])


def main(out):
    df,smile = check_data()
    y,g = df.label.values,df.speaker.values
    halves = partition(g)
    results = df[["name","speaker","emotion","speaker_fold"]].copy()
    for mode in ["projection","calibrated"]:
        pred = np.full(len(df),-1)
        for k,a,b in [*splits(df,"speaker"),("full",np.arange(len(df)),np.array([],dtype=int))]:
            other = partners(a,g,y)
            if np.intersect1d(other,b).size or (g[a]==g[other]).any() or (y[a]!=y[other]).any():
                raise ValueError("Karışım hatası")
            gram = np.zeros((2*len(a)+len(b),2*len(a)),dtype=float)
            info = {}
            for key,weight,v in blocks(df,smile):
                clean,stats = transform(v[:1],a,mode,g,halves)
                x = clean[0]
                refs = np.vstack([x[a],normalize(x[a]+x[other])])
                gram += weight*(np.vstack([refs,x[b]])@refs.T)
                if k=="full":
                    info[key] = (weight,stats,refs)
            K = np.exp(2*GAMMA*(gram-1))
            dual = fit(K,np.tile(y[a],2))
            if k=="full":
                joblib.dump(dict(blocks=info,dual=dual,gamma=GAMMA,mode=mode,labels=LABELS),out/f"{mode}_mix.joblib")
            else:
                pred[b] = (K[len(dual):]@dual).argmax(1)
                np.savez(out/f"mix_{k}.npz",a=a,other=other,b=b)
        if (pred<0).any():
            raise ValueError("Eksik tahmin")
        print(mode,sum(pred==y),np.mean(pred==y),f1_score(y,pred,average="macro"),flush=True)
        results[mode+"_mix"] = np.array(LABELS)[pred]
    results.to_csv(out/"mix_predictions.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(3):
        main(Path(sys.argv[1]))
