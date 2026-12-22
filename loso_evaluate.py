"""İç LOSO skorlarıyla eğitilen 76 girdili üst modelin dış test sonuçları."""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from egit import splits
from loso_train import check_data,PREVIOUS
from veri_hazirla import EMOTIONS,SEED,digest

LABELS = list(EMOTIONS)


def scores(out,df,excluded,person):
    tag = "_".join(sorted(excluded))
    mask = df.speaker.isin(excluded).to_numpy()
    a,b = np.flatnonzero(~mask),np.flatnonzero(mask)
    selected = df.speaker.to_numpy()[b]==person
    blocks = []
    for name,width in [("acoustic",72),("lora",4)]:
        with np.load(out/f"{name}_{tag}.npz") as part:
            np.testing.assert_array_equal(part["train"],a)
            np.testing.assert_array_equal(part["test"],b)
            if part["z"].shape!=(len(b),width) or not np.isfinite(part["z"]).all():
                raise ValueError(tag)
            blocks.append(part["z"][selected])
    return b[selected],np.column_stack(blocks)


def evaluate(out):
    df,_ = check_data()
    version = pd.read_csv(PREVIOUS/"rbf_predictions.csv")
    np.testing.assert_array_equal(df.name,version.name)
    np.testing.assert_array_equal(df.emotion,version.emotion)
    y = df.label.to_numpy()
    np.testing.assert_array_equal(np.array(LABELS)[y],df.emotion)
    preds = np.full(len(y),-1)
    rows = []
    for k,a,b in splits(df,"speaker"):
        person, = df.speaker.iloc[b].unique()
        z = np.full((len(y),76),np.nan)
        for other in sorted(df.speaker.iloc[a].unique()):
            idx,val = scores(out,df,[person,other],other)
            if np.intersect1d(idx,b).size or np.isfinite(z[idx]).any():
                raise ValueError("İç kat çakışması")
            z[idx] = val
        if not np.isfinite(z[a]).all() or not np.isnan(z[b]).all():
            raise ValueError("Üst modelde kat sızıntısı")
        test,te = scores(out,df,[person],person)
        np.testing.assert_array_equal(test,b)
        clf = make_pipeline(StandardScaler(),SVC(kernel="rbf",C=2,gamma="scale"))
        clf.fit(z[a],y[a])
        if np.any(preds[b]!=-1):
            raise ValueError("Tekrarlanan dış test")
        preds[b] = clf.predict(te)
        joblib.dump(clf,out/f"rbf_{person}.joblib")
        matrix = confusion_matrix(y[b],preds[b],labels=range(4))
        pd.DataFrame(matrix,index=LABELS,columns=LABELS).to_csv(out/f"confusion_{person}.csv")
        correct = int(np.trace(matrix))
        rows.append(dict(fold=k,speaker=person,training=len(a),test=len(b),correct=correct,
                         accuracy=correct/len(b),record_accuracy=float((version.rbf.iloc[b]==df.emotion.iloc[b]).mean()),
                         **dict(zip(LABELS,matrix.sum(1).tolist()))))
    if np.any(preds<0):
        raise ValueError("Tamamlanmamış dış test")
    speakers = pd.DataFrame(rows)
    speakers.to_csv(out/"speakers.csv",index=False)
    table = df[["name","speaker","speaker_fold","emotion"]].copy()
    table["loso"] = np.array(LABELS)[preds]
    table["record"] = version.rbf
    table.to_csv(out/"predictions.csv",index=False)
    report = classification_report(df.emotion,table.loso,labels=LABELS,output_dict=True,zero_division=0)
    cm = confusion_matrix(df.emotion,table.loso,labels=LABELS)
    pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(out/"confusion.csv")
    results = dict(report=report,correct=int(np.trace(cm)),n=len(df),
                   mean_speaker_accuracy=float(speakers.accuracy.mean()),
                   record_accuracy=float((table.record==table.emotion).mean()))
    (out/"metrics.json").write_text(json.dumps(results,indent=2))
    cfg = dict(protocol="6 outer LOSO, 5 inner LOSO",seed=SEED,previous=PREVIOUS.name,
               stage6=json.loads((PREVIOUS/"config.json").read_text()),classes=LABELS,
               meta=dict(kernel="rbf",C=2,gamma="scale"),dimensions=[16,24,32,4],
               code={n:digest(Path(__file__).with_name(n).read_bytes()) for n in [
                   "loso_train.py","loso_evaluate.py","stage6_lora.py","stage6_hubert.py",
                   "stack_models.py","wav_stack.py","stage6_rbf.py"]})
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    print(speakers.to_string(index=False))
    print(results)


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
