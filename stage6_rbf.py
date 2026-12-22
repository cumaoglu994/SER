"""Aynı 76 kat dışı skorla doğrusal olmayan üst sınıflandırıcı kontrolü."""
import sys
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from stage6_stack import GROUPS, concat, read
from egit import splits,load_data
from veri_hazirla import EMOTIONS


def main(out):
    df = load_data()[0]
    labels = list(EMOTIONS)
    y = df.label.values
    pred = np.full(len(df),-1)
    for tag,a,b in [*splits(df,"record"),("full",np.arange(len(df)),None)]:
        train = concat(read(out,tag,a,True),GROUPS["combined"])
        model = make_pipeline(StandardScaler(),SVC(kernel="rbf",C=2,gamma="scale"))
        model.fit(train,y[a])
        if b is not None:
            test = concat(read(out,tag,b,False),GROUPS["combined"])
            pred[b] = model.predict(test)
    if (pred<0).any():
        raise ValueError("Eksik tahmin")
    joblib.dump(model,out/"rbf.joblib")
    p = np.array(labels)[pred]
    result = classification_report(df.emotion,p,labels=labels,output_dict=True)
    result["fold_correct"] = (df.emotion==p).groupby(df.record_fold).sum().tolist()
    (out/"rbf_metrics.json").write_text(json.dumps(result,indent=2))
    df[["name","emotion","record_fold"]].assign(rbf=p).to_csv(out/"rbf_predictions.csv",index=False)
    pd.DataFrame(confusion_matrix(df.emotion,p,labels=labels),index=labels,columns=labels).to_csv(out/"confusion_rbf.csv")
    print(result["accuracy"],result["macro avg"],result["fold_correct"])


if __name__=="__main__":
    main(Path(sys.argv[1]))
