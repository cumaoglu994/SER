"""Pre-specified, separate support-vector benchmark for the 4-class task."""
import json
import numpy as np
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from stage21_full import turkish, inventory, load, LABELS, DEST, kernel, foreign_weights, summary


def run():
    tr,x = turkish()
    en = inventory()
    k = kernel(np.vstack([x,load(en)]),.5)
    y = np.r_[tr.label.to_numpy(),en.emotion.map(LABELS.index).to_numpy()]
    foreign = np.arange(len(tr),len(y))
    confidence = foreign_weights(en)
    frame = tr[['name','speaker','emotion']].copy()
    results = {}
    for method,w in [('tr_only',None),('all',np.ones(len(en))),('weighted',.25*confidence)]:
        z = np.full((len(tr),4),np.nan)
        for s in tr.speaker.unique():
            test = np.flatnonzero(tr.speaker.to_numpy()==s)
            a = np.flatnonzero(tr.speaker.to_numpy()!=s)
            weights = np.ones(len(a))
            if w is not None:
                a = np.r_[a,foreign]
                weights = np.r_[weights,w]
            assert not np.intersect1d(test,a).size
            svc = SVC(C=10,kernel='precomputed',decision_function_shape='ovr',break_ties=True)
            svc.fit(k[np.ix_(a,a)],y[a],sample_weight=weights)
            np.testing.assert_array_equal(svc.classes_,np.arange(4))
            z[test] = svc.decision_function(k[np.ix_(test,a)])
        assert np.isfinite(z).all()
        frame[method] = np.array(LABELS)[z.argmax(1)]
        results[method] = summary(y[:len(tr)],z)
        print(method,results[method],flush=True)
    frame.to_csv(DEST/'svm.csv',index=False)
    (DEST/'svm.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(3):
        run()
