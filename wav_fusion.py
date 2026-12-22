"""İç katlarda ağırlık seçimi ve RBF çekirdekli ridge sınıflandırması."""
from datetime import datetime
from itertools import product
import json
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from egit import load_data, splits
from veri_hazirla import BASE, CLEAN, EMOTIONS, SEED, digest

# openSMILE, Wav2Vec 2.0 base, SUPERB
WEIGHTS = [(1,0,0),(0,1,0),(0,0,1),(.25,.75,0),(.25,0,.75),
           (.2,.4,.4),(.5,.25,.25),(.1,.225,.675),(.1,.675,.225)]
GRID = list(product(range(len(WEIGHTS)), [.08,.4], [.005,.08]))
FAMILIES = {"openSMILE":[0], "base":[1], "superb":[2],
            "open_base":[3], "open_superb":[4], "fusion":list(range(3,len(WEIGHTS)))}


def inputs():
    df, X, columns, audit = load_data()
    blocks = [X.astype("float32")]
    sources = {}
    for name in ["base","superb"]:
        path = CLEAN/f"wav_{name}.npz"
        with np.load(path) as f:
            np.testing.assert_array_equal(df.pcm_hash.to_numpy(str),f["ids"])
            np.testing.assert_array_equal(f["layers"],[2,6,9,12])
            Z = f["X"]
            if Z.shape != (len(df),4,1536) or not np.isfinite(Z).all():
                raise ValueError(name)
            blocks.append(Z.reshape(len(df),-1))
            sources[name] = dict(repo=str(f["repo"]),revision=str(f["revision"]),
                                 layers=f["layers"].tolist(),sha256=digest(path.read_bytes()))
    return df,blocks,columns,audit,sources


def transform(x, scaler):
    return normalize(scaler.transform(x))


def distances(blocks, train, valid):
    result = []
    for x in blocks:
        scaler = StandardScaler().fit(x[train])
        z = transform(x[np.r_[train,valid]],scaler)
        result.append(np.maximum(2.-2.*(z @ z[:len(train)].T).astype(float),0.))
    return result


def fit_predict(d, y, candidate):
    w,gamma,alpha = GRID[candidate]
    dist = sum(weight*x for weight,x in zip(WEIGHTS[w],d) if weight)
    K = np.exp(-gamma*dist)
    n = len(y)
    K[np.arange(n),np.arange(n)] += alpha
    dual = solve(K[:n],np.eye(4)[y],assume_a="pos",check_finite=False)
    return K[n:] @ dual, dual


def choose(blocks, y, train, groups, out, tag):
    if groups is None:
        cv = StratifiedKFold(3,shuffle=True,random_state=SEED).split(train,y[train])
    else:
        cv = LeaveOneGroupOut().split(train,y[train],groups[train])
    rows = []
    for k,(a,b) in enumerate(cv,1):
        ia,ib = train[a],train[b]
        d = distances(blocks,ia,ib)
        for j in range(len(GRID)):
            scores,_ = fit_predict(d,y[ia],j)
            rows.append((k,j,int((scores.argmax(1)==y[ib]).sum()),len(ib)))
    trials = pd.DataFrame(rows,columns=["inner","candidate","correct","n"])
    trials.to_csv(out/f"inner_{tag}.csv",index=False)
    totals = trials.groupby("candidate").correct.sum()
    return {key:int(totals.loc[[i for i,(w,_,_) in enumerate(GRID) if w in ids]].idxmax())
            for key,ids in FAMILIES.items()}


def predict(bundle, blocks):
    parts = []
    for x,scaler,w in zip(blocks,bundle["scalers"],bundle["weights"],strict=True):
        if w:
            parts.append(transform(x,scaler)*np.sqrt(w))
    z = np.column_stack(parts)
    distance = np.maximum(2-2*z @ bundle["reference"].T,0)
    return np.exp(-bundle["gamma"]*distance) @ bundle["dual"]


def main(protocol):
    df,blocks,columns,audit,sources = inputs()
    out = BASE/"runs"/(datetime.now().strftime("%Y%m%d-%H%M%S")+f"-wav-{protocol}")
    out.mkdir(parents=True)
    print(out,flush=True)
    groups = df.speaker.to_numpy() if protocol=="speaker" else None
    y = df.label.to_numpy()
    labels = list(EMOTIONS)
    table = df[["name","emotion","speaker",protocol+"_fold"]].copy()
    scores = {k:np.full((len(y),4),np.nan) for k in FAMILIES}
    choices = {}
    for fold,a,b in splits(df,protocol):
        params = choose(blocks,y,a,groups,out,fold)
        choices[str(fold)] = params
        d = distances(blocks,a,b)
        for key,j in params.items():
            scores[key][b] = fit_predict(d,y[a],j)[0]
        print(fold,params,flush=True)
    metrics = {}
    for key,s in scores.items():
        if not np.isfinite(s).all():
            raise ValueError("Eksik tahmin")
        table[key] = np.array(labels)[s.argmax(1)]
        report = classification_report(df.emotion,table[key],labels=labels,output_dict=True)
        report["fold_correct"] = (table[key]==df.emotion).groupby(df[protocol+"_fold"]).sum().tolist()
        metrics[key] = report
        print(key,report["accuracy"],report["macro avg"]["f1-score"],flush=True)
        pd.DataFrame(confusion_matrix(df.emotion,table[key],labels=labels),index=labels,
                     columns=labels).to_csv(out/f"confusion_{key}.csv")
    table.to_csv(out/"predictions.csv",index=False)
    np.savez(out/"scores.npz",**scores)
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    all_ids = np.arange(len(df))
    choices["full"] = choose(blocks,y,all_ids,groups,out,"full")
    j = choices["full"]["fusion"]
    w,gamma,alpha = GRID[j]
    weights = WEIGHTS[w]
    scalers = [StandardScaler().fit(x) for x in blocks]
    reference = np.column_stack([transform(x,s)*np.sqrt(r)
                     for x,s,r in zip(blocks,scalers,weights) if r])
    _,dual = fit_predict(distances(blocks,all_ids,np.array([],dtype=int)),y,j)
    bundle = dict(scalers=scalers,weights=weights,gamma=gamma,alpha=alpha,dual=dual,
                  labels=labels,reference=reference,columns=columns,sources=sources)
    joblib.dump(bundle,out/"full_model.joblib")
    config = dict(protocol=protocol,sources=sources,files=audit["files"],seed=SEED,
                  weights=WEIGHTS,grid=GRID,choices=choices,families=FAMILIES,
                  versions={p:version(p) for p in ["torch","transformers","scikit-learn","numpy","scipy"]})
    (out/"config.json").write_text(json.dumps(config,indent=2))


if __name__=="__main__":
    with threadpool_limits(3):
        main("record")
        main("speaker")
