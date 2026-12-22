"""Audit every outer prediction and independently re-encode one recording per speaker."""
import sys
import json
from pathlib import Path

from sklearn.metrics import f1_score,balanced_accuracy_score
from stage14_ridge import train,representation,gram,normalize,np,threadpool_limits
from stage14 import read,load_data,splits,LABELS,PRIOR
from stage14_predict import features,score,encoder
from veri_hazirla import RAW
import pandas as pd


def verify(out):
    df=load_data()[0]
    report=json.loads((out/"report.json").read_text())
    names=report["views"]
    x=np.mean([read(n,df) for n in names],axis=0).astype(float)
    mode=report.get("mode","raw")
    x=representation(x,mode)
    y=df.label.to_numpy()
    table=pd.read_csv(out/"predictions.csv")
    old=pd.read_csv(PRIOR/"predictions.csv")
    np.testing.assert_array_equal(df.name,table.name)
    np.testing.assert_array_equal(old.name,df.name)
    np.testing.assert_array_equal(old.center,table.prior)
    raw_scores=np.load(out/"scores.npz")["selected"]
    session=encoder()
    coverage=np.zeros(len(y),int)
    speakers=[]
    for t,a,b in splits(df,"speaker"):
        choice=report["choices"][str(t)]
        dim,gamma,lam=report["grid"][choice["index"]]
        assert choice["train"]==len(a) and choice["inner"][0][2]==choice["index"]
        ref=normalize(x[a,:dim])
        alpha=train(gram(ref,ref,gamma),y[a],lam,report.get("balance","none"),df.speaker_fold.values[a])
        z=gram(normalize(x[b,:dim]),ref,gamma)@alpha+.25
        np.testing.assert_allclose(z,raw_scores[b],atol=1e-7)
        r=df.iloc[b[0]]
        raw=features(RAW/"Sound Source"/r.emotion/r["name"],names,session)
        raw=representation(raw[None],mode)[0]
        np.testing.assert_allclose(score(raw,ref,gamma,alpha),z[0],atol=1e-5)
        coverage[b]+=1
        speakers.append(dict(speaker=r.speaker,n=len(b),correct=int((z.argmax(1)==y[b]).sum()),
                             accuracy=float((z.argmax(1)==y[b]).mean())))
    np.testing.assert_array_equal(coverage,1)
    labels=raw_scores.argmax(1)
    np.testing.assert_array_equal(table.selected,np.array(LABELS)[labels])
    good=labels==y
    prev=(old.center==df.emotion).values
    assert int(good.sum())==report["metrics"]["selected"]["correct"]
    with np.load(out/"full.npz") as model:
        assert model["ref"].shape[0]==len(df)
        assert np.isfinite(score(raw,model["ref"],model["gamma"],model["alpha"])).all()
    audit=dict(n=len(df),correct=int(good.sum()),accuracy=float(good.mean()),
               macro_f1=float(f1_score(y,labels,average="macro")),uar=float(balanced_accuracy_score(y,labels)),
               corrected=int((good & ~prev).sum()),regressed=int((~good & prev).sum()),
               speaker_average=float(np.mean([s["accuracy"] for s in speakers])),speakers=speakers)
    (out/"audit.json").write_text(json.dumps(audit,indent=2))
    print(audit)


if __name__=="__main__":
    with threadpool_limits(2):
        verify(Path(sys.argv[1]))
