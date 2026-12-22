import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from stage10 import MODES,PREVIOUS,LABELS,EPOCHS,SEEDS,CLEAN,digest
from egit import load_data


def report(out):
    df=load_data()[0]
    d=df[["name","emotion","speaker","speaker_fold"]].copy()
    old=pd.read_csv(PREVIOUS/"predictions.csv")
    for k in ["name","emotion","speaker_fold"]:
        np.testing.assert_array_equal(d[k],old[k])
    d["base_control"]=old.control
    d["base_dann"]=old.dann
    modes=MODES+(("hybrid",) if (out/"hybrid.npy").exists() else ())
    metrics={}
    speakers=pd.DataFrame({"n":df.groupby("speaker").size()})
    for k in ["base_control","base_dann",*modes]:
        if k in modes:
            probs=np.load(out/f"{k}.npy")
            np.testing.assert_allclose(probs.sum(2),1,atol=1e-6)
            d[k]=np.array(LABELS)[probs.mean(0).argmax(1)]
        r=classification_report(d.emotion,d[k],labels=LABELS,output_dict=True,zero_division=0)
        if k in modes:
            r["seed_accuracy"]=(probs.argmax(2)==df.label.values).mean(1).tolist()
        speakers[k]=(d.emotion==d[k]).groupby(df.speaker).sum()
        r["speaker_mean"]=(speakers[k]/speakers.n).mean()
        metrics[k]=r
        print(k,speakers[k].sum(),r["accuracy"],r["macro avg"]["f1-score"])
        pd.DataFrame(confusion_matrix(d.emotion,d[k],labels=LABELS),index=LABELS,columns=LABELS).to_csv(out/f"cm_{k}.csv")
    print(speakers.to_string())
    d.to_csv(out/"predictions.csv",index=False)
    speakers.to_csv(out/"speakers.csv")
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
    (out/"config.json").write_text(json.dumps(dict(epochs=EPOCHS,seeds=SEEDS,labels=LABELS,
        alpha=.15,temperature=.12,prior=PREVIOUS.name,
        digests={f:digest((CLEAN/f).read_bytes()) for f in ["hubert.npz","large_frames.npz","manifest.csv"]}),indent=2))


if __name__=="__main__":
    report(Path(sys.argv[1]))
