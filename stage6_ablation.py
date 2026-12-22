"""Üst model sabitken HuBERT ve LoRA katkılarını ölçer."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import f1_score
from egit import load_data,splits
from stage6_stack import read,concat,GROUPS


def compare(out):
    groups = {**GROUPS,"prior_lora":("old","lora")}
    df = load_data()[0]
    y = df.label.values
    predictions = {k:np.full(len(y),-1) for k in groups}
    for tag,a,b in splits(df,"record"):
        tr,te = read(out,tag,a,True),read(out,tag,b,False)
        for k,keys in groups.items():
            model = make_pipeline(StandardScaler(),SVC(C=2,gamma="scale"))
            model.fit(concat(tr,keys),y[a])
            predictions[k][b] = model.predict(concat(te,keys))
    scores = pd.DataFrame([dict(model=k,correct=int(sum(p==y)),accuracy=np.mean(p==y),
        macro_f1=f1_score(y,p,average="macro")) for k,p in predictions.items()])
    scores.to_csv(out/"rbf_ablation.csv",index=False)
    print(scores)


if __name__=="__main__":
    compare(Path(sys.argv[1]))
