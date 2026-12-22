"""Önceki dört ağaç modeli ile akustik çekirdek modellerini birleştirir."""
import json
from datetime import datetime
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits

from egit import splits
from stack_models import NAMES, matrix
from veri_hazirla import BASE, EMOTIONS
from wav_fusion import inputs

# Sırasıyla dört tek katman, tüm katmanlar ve openSMILE ile eşit ağırlıklı birleşim.
W = np.array([[0,*r] for r in np.eye(4)] + [[0,.25,.25,.25,.25],[.5,.125,.125,.125,.125]])


def features(smile,wav):
    return [smile,*np.split(wav,4,axis=1)]


def train_audio(blocks, ids, y):
    scalers = [StandardScaler().fit(x[ids]) for x in blocks]
    refs = [normalize(s.transform(x[ids])) for s,x in zip(scalers,blocks)]
    sim = [r @ r.T for r in refs]
    dual = []
    for weight in W:
        K = kernel(sim,weight)
        K[np.diag_indices(len(ids))] += .04
        dual.append(solve(K,np.eye(4)[y[ids]],assume_a="pos"))
    return scalers,refs,dual


def kernel(sim,weight):
    return np.exp(.8*(sum(w*s for w,s in zip(weight,sim) if w)-1))


def audio_predict(audio, blocks):
    scalers,refs,dual = audio
    sim = [normalize(s.transform(x)) @ r.T for x,s,r in zip(blocks,scalers,refs)]
    return np.column_stack([kernel(sim,w) @ d for w,d in zip(W,dual)])


def merge(tree,audio):
    return np.column_stack([np.log(np.clip(tree,1e-7,1)),audio])


def predict(bundle,smile,wav):
    z = merge(matrix(bundle["base"],smile),audio_predict(bundle["audio"],features(smile,wav)))
    return bundle["meta"].predict_proba(z)


def main(src):
    df,blocks,columns,audit,sources = inputs()
    cfg = json.loads((src/"config.json").read_text())
    if cfg["files"] != audit["files"] or cfg["order"] != NAMES or cfg["classes"] != list(EMOTIONS):
        raise ValueError("Stacking kayıtları uyumsuz")
    blocks = features(*blocks[:2])
    out = BASE/"runs"/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-wav-stack")
    out.mkdir(parents=True)
    print(out,flush=True)
    y = df.label.to_numpy()
    probs = np.full((len(df),4),np.nan)
    for tag,a,b in [*splits(df,"record"),("full",np.arange(len(df)),None)]:
        with np.load(src/f"inner_{tag}.npz") as inner:
            np.testing.assert_array_equal(inner["ids"],a)
            np.testing.assert_array_equal(inner["y"],y[a])
            fold = inner["fold"]
            oof = np.full((len(a),4*len(W)),np.nan)
            for k in (1,2,3):
                mask = fold==k
                audio = train_audio(blocks,a[~mask],y)
                oof[mask] = audio_predict(audio,[x[a[mask]] for x in blocks])
            z = merge(inner["oof"],oof)
            meta = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1500)).fit(z,y[a])
            np.savez(out/f"inner_{tag}.npz",ids=a,z=z,fold=fold)
        audio = train_audio(blocks,a,y)
        if b is not None:
            with np.load(src/f"outer_{tag}.npz") as outer:
                np.testing.assert_array_equal(outer["ids"],b)
                test = merge(np.column_stack([outer[k] for k in NAMES]),
                             audio_predict(audio,[x[b] for x in blocks]))
                probs[b] = meta.predict_proba(test)
                np.savez(out/f"outer_{tag}.npz",ids=b,z=test)
        print(tag,flush=True)
    np.testing.assert_allclose(probs.sum(1),1)
    labels = list(EMOTIONS)
    pred = np.array(labels)[probs.argmax(1)]
    report = classification_report(df.emotion,pred,labels=labels,output_dict=True)
    report["fold_correct"] = (df.emotion==pred).groupby(df.record_fold).sum().tolist()
    print(report["accuracy"],report["macro avg"],report["fold_correct"])
    table = df[["name","emotion","record_fold"]].assign(prediction=pred)
    table[["p_"+k for k in labels]] = probs
    table.to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(confusion_matrix(df.emotion,pred,labels=labels),index=labels,columns=labels).to_csv(out/"confusion.csv")
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    (out/"config.json").write_text(json.dumps(dict(stack=src.name,source=sources["base"],
        weights=W.tolist(),gamma=.4,alpha=.04,C=.1,files=audit["files"]),indent=2))
    original = joblib.load(src/"full_model.joblib")
    np.testing.assert_array_equal(columns,original["columns"])
    joblib.dump(dict(base=original["base"],audio=audio,meta=meta,columns=columns,
                     labels=labels,source=sources["base"]),out/"full_model.joblib")


if __name__=="__main__":
    with threadpool_limits(3):
        main(Path(sys.argv[1]))
