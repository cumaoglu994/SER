"""Aynı dış katların tek başına ve akustik Stacking ile ortak değerlendirmesi."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import classification_report, confusion_matrix

from multimodal import MODES, PREVIOUS, SEEDS
from veri_hazirla import CLEAN, EMOTIONS

NEURAL_WEIGHT = .75


def combine(logits, prior):
    # Önceden sabitlenmiş geç füzyon. Dış testte ağırlık seçilmez.
    return softmax(np.log(prior.clip(1e-8,1)) + NEURAL_WEIGHT*logits,axis=1)


def evaluate(out):
    df = pd.read_csv(CLEAN/"manifest.csv")
    labels = list(EMOTIONS)
    previous = pd.read_csv(PREVIOUS/"predictions.csv")
    table = df[["name","emotion","record_fold"]].copy()
    for key in table.columns:
        np.testing.assert_array_equal(previous[key],df[key])
    prior = previous[["p_"+k for k in labels]].values
    np.testing.assert_allclose(prior.sum(1),1)
    logits = {key:np.full((len(df),4),np.nan) for key in MODES}
    for fold in range(1,6):
        with np.load(out/f"fold_{fold}.npz") as p:
            ids = np.flatnonzero(df.record_fold==fold)
            np.testing.assert_array_equal(p["ids"],ids)
            for mode in MODES:
                if p[mode].shape!=(len(SEEDS),len(ids),4):
                    raise ValueError("Kat boyutu")
                logits[mode][ids] = p[mode].mean(0)
    probs = {"stack":prior}
    for mode,z in logits.items():
        probs[mode] = softmax(z,axis=1)
        probs[mode+"_stack"] = combine(z,prior)
    metrics = {}
    for mode,p in probs.items():
        np.testing.assert_allclose(p.sum(1),1)
        pred = np.array(labels)[p.argmax(1)]
        table[mode] = pred
        r = classification_report(df.emotion,pred,labels=labels,output_dict=True)
        r["fold_correct"] = (df.emotion==pred).groupby(df.record_fold).sum().tolist()
        metrics[mode] = r
        pd.DataFrame(confusion_matrix(df.emotion,pred,labels=labels),index=labels,
                     columns=labels).to_csv(out/f"confusion_{mode}.csv")
        print(mode,sum(r["fold_correct"]),round(r["accuracy"]*100,3),round(r["macro avg"]["f1-score"],5),r["fold_correct"])
    table.to_csv(out/"predictions.csv",index=False)
    np.savez(out/"probabilities.npz",**probs)
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
