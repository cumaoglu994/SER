"""Secondary comparison using support vector machines instead of ridge."""
import json
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from stage22 import manifest, representations, folds, gram, result, LABELS, OUT

METHODS = ('control','wavlm','xlsr','large_hubert_wavlm','all','control_plus')
C_VALUES = (2,20,100)


def run():
    d = manifest()
    y,g = d.label.to_numpy(),d.speaker.to_numpy()
    people = np.unique(g)
    columns = {}
    results = {}
    validation = []
    for name,sim in representations(d):
        if name not in METHODS:
            continue
        k = gram(sim)
        for c in C_VALUES:
            key = f'{name}_C{c}'
            main = np.full(len(y),-1)
            inner = np.full((len(people),len(y)),-1)
            for held,a,b in folds(g):
                svc = SVC(C=c,kernel='precomputed',break_ties=True)
                svc.fit(k[np.ix_(a,a)],y[a])
                p = svc.predict(k[np.ix_(b,a)])
                if len(held)==1:
                    main[b] = p
                else:
                    for i in held:
                        take = g[b]!=people[i]
                        inner[i,b[take]] = p[take]
            assert (main>=0).all()
            columns[key] = main
            results[key] = result(y,main)
            for i,s in enumerate(people):
                assert (inner[i,g==s]==-1).all() and (inner[i,g!=s]>=0).all()
                validation.append(dict(speaker=s,method=key,correct=int(sum(inner[i,g!=s]==y[g!=s]))))
        print('SVM',name,flush=True)
    valid = pd.DataFrame(validation)
    selected = valid.loc[valid.groupby('speaker').correct.idxmax()].copy()
    pred = np.full(len(y),-1)
    for r in selected.itertuples():
        pred[g==r.speaker] = columns[r.method][g==r.speaker]
    assert (pred>=0).all()
    columns['nested_svm'] = pred
    results['nested_svm'] = result(y,pred)
    table = d[['name','speaker','emotion']].copy()
    for key,p in columns.items():
        table[key] = np.array(LABELS)[p]
    table.to_csv(OUT/'svm_predictions.csv',index=False)
    valid.to_csv(OUT/'svm_inner.csv',index=False)
    selected.to_csv(OUT/'svm_selected.csv',index=False)
    (OUT/'svm.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results['nested_svm'])


if __name__=='__main__':
    with threadpool_limits(3):
        run()
