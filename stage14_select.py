"""Choose both utterance preprocessing and fusion weight by inner validation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,balanced_accuracy_score,confusion_matrix
from stage14 import BASE,load_data,splits,LABELS

CANDIDATES=["single-clean","single-original","final","raw-pair","pad-raw","original"]


def select():
    df=load_data()[0]
    folders={k:BASE/"runs"/("stage14-"+k) for k in CANDIDATES}
    reports={k:json.loads((p/"report.json").read_text()) for k,p in folders.items()}
    predictions={k:pd.read_csv(p/"predictions.csv") for k,p in folders.items()}
    table=df[["name","speaker","speaker_fold","emotion"]].copy()
    table["prior"]=predictions["original"].prior
    result=np.full(len(df),-1)
    choices={}
    for t,a,b in splits(df,"speaker"):
        def criterion(k):
            choice=reports[k]["choices"][str(t)]
            assert choice["n"]==len(a)
            return tuple(choice["ranking"][0][:2])
        key=max(CANDIDATES,key=criterion)
        choice=reports[key]["choices"][str(t)]
        p=predictions[key]
        np.testing.assert_array_equal(p.name,df.name)
        np.testing.assert_array_equal(p.nested.iloc[b],p[str(choice["weight"])].iloc[b])
        result[b]=p.nested.iloc[b].map(LABELS.index).values
        choices[t]=dict(views=key,weight=choice["weight"],inner_correct=criterion(key)[0],
                        speaker=df.speaker.iloc[b[0]],correct=int((result[b]==df.label.values[b]).sum()),n=len(b))
    assert (result>=0).all()
    table["predicted"]=np.array(LABELS)[result]
    y=df.label.values
    good=result==y
    old=(table.prior==table.emotion).values
    report=dict(correct=int(good.sum()),accuracy=float(good.mean()),choices=choices,
                macro_f1=float(f1_score(y,result,average="macro")),uar=float(balanced_accuracy_score(y,result)),
                corrected=int((good & ~old).sum()),regressed=int((old & ~good).sum()),
                speaker_mean=float(np.mean([v["correct"]/v["n"] for v in choices.values()])),
                labels=LABELS,cm=confusion_matrix(y,result).tolist())
    out=BASE/"runs/stage14-selection"
    out.mkdir(exist_ok=True)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    table.to_csv(out/"predictions.csv",index=False)
    print(report)


if __name__=="__main__":
    select()
