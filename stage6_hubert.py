"""HuBERT katmanlarından iç ve dış tahminler. Girdi yalnızca ses temsilidir."""
from pathlib import Path
import sys
import joblib
import numpy as np
from scipy.linalg import solve
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from egit import load_data, splits
from veri_hazirla import BASE, CLEAN

PRIOR = BASE/"runs/20261222-182848-wav-stack"
WEIGHTS = np.vstack([np.eye(5),np.ones(5)/5])
SETTINGS = [(i,.4,.04) for i in range(6)] + [(5,.08,.005),(5,1.,.03)]


def inputs():
    df = load_data()[0]
    with np.load(CLEAN/"hubert.npz") as f:
        np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
        np.testing.assert_array_equal(f["layers"],[2,4,6,9,12])
        x = f["X"]
    if x.shape!=(1735,5,1536) or not np.isfinite(x).all():
        raise ValueError("HuBERT")
    return df,x


def kernel(sim,i,gamma):
    return np.exp(2*gamma*(sum(w*s for w,s in zip(WEIGHTS[i],sim) if w)-1))


def fit(x,y):
    scalers = [StandardScaler().fit(block) for block in x.transpose(1,0,2)]
    refs = [normalize(s.transform(x[:,i])) for i,s in enumerate(scalers)]
    sim = [r@r.T for r in refs]
    dual = []
    for i,gamma,alpha in SETTINGS:
        k = kernel(sim,i,gamma)
        k[np.diag_indices(len(x))] += alpha
        dual.append(solve(k,np.eye(4)[y],assume_a="pos"))
    return scalers,refs,dual


def predict(model,x):
    scalers,refs,dual = model
    sim = [normalize(s.transform(x[:,i]))@refs[i].T for i,s in enumerate(scalers)]
    return np.column_stack([kernel(sim,i,gamma)@d for (i,gamma,_),d in zip(SETTINGS,dual)])


def main(out):
    df,x = inputs()
    y = df.label.values
    for tag,a,b in [*splits(df,"record"),("full",np.arange(len(df)),None)]:
        with np.load(PRIOR/f"inner_{tag}.npz") as old:
            np.testing.assert_array_equal(a,old["ids"])
            fold = old["fold"]
        oof = np.full((len(a),4*len(SETTINGS)),np.nan)
        for k in [1,2,3]:
            test = fold==k
            tr = a[~test]
            oof[test] = predict(fit(x[tr],y[tr]),x[a[test]])
        if not np.isfinite(oof).all():
            raise ValueError(tag)
        np.savez(out/f"hubert_inner_{tag}.npz",ids=a,fold=fold,z=oof)
        model = fit(x[a],y[a])
        if b is None:
            joblib.dump(model,out/"hubert.joblib")
        else:
            np.savez(out/f"hubert_{tag}.npz",ids=b,z=predict(model,x[b]))
        print("HuBERT",tag,flush=True)


if __name__=="__main__":
    with threadpool_limits(2):
        main(Path(sys.argv[1]))
