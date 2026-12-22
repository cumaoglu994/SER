"""Independent Base experts, all fit inside the same group boundaries."""
import sys
from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
from veri_hazirla import CLEAN,SEED
from egit import load_data
from loso_train import schedule


def fit(x,y):
    svc=make_pipeline(StandardScaler(),SVC(C=3,gamma="scale",decision_function_shape="ovr"))
    svc.fit(x[:,2],y)
    trees=ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,max_features="sqrt",n_jobs=2,random_state=SEED)
    trees.fit(x[:,2],y)
    ridge=[]
    for v in x.transpose(1,0,2):
        s=StandardScaler().fit(v)
        ref=normalize(s.transform(v))
        K=np.exp(.8*(ref@ref.T-1)).astype(float)
        K[np.diag_indices(len(y))]+=.06
        alpha=solve(K,np.eye(4)[y]-.25,assume_a="pos")
        ridge.append((s,ref,alpha))
    return svc,trees,ridge


def predict(model,x):
    svc,trees,ridge=model
    scores=[svc.decision_function(x[:,2]),np.log(trees.predict_proba(x[:,2]).clip(1e-6,1))]
    for v,(s,ref,alpha) in zip(x.transpose(1,0,2),ridge):
        scores.append(np.exp(.8*(normalize(s.transform(v))@ref.T-1))@alpha)
    return np.column_stack(scores)


def main(out):
    df=load_data()[0]
    with np.load(CLEAN/"base_ffn.npz") as f:
        np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
        x=f["stats"]
    y=df.label.values
    for tag,a,b in schedule(df):
        z=predict(fit(x[a],y[a]),x[b])
        np.savez(out/f"expert_{tag}.npz",train=a,test=b,z=z)
        print(tag,flush=True)
    joblib.dump(fit(x,y),out/"experts.joblib",compress=2)


if __name__=="__main__":
    with threadpool_limits(2):
        main(Path(sys.argv[1]))
