"""SVM ablation with the same within-utterance mean."""
import sys
from pathlib import Path
from sklearn.svm import SVC
from stage14_ridge import gram, normalize, np, threadpool_limits
from stage14 import load_data, read, evaluate, schedule


def svm(df,names):
    x=np.mean([read(n,df) for n in names],axis=0).astype(float)
    results={}
    for dim in [768,1536]:
        u=normalize(x[:,:dim])
        for gamma,c in [(.25,1),(.5,5),(1.,20)]:
            k=gram(u,u,gamma)
            for tag,a,b in schedule(df):
                model=SVC(kernel="precomputed",C=c,break_ties=True)
                model.fit(k[np.ix_(a,a)],df.label.values[a])
                z=model.decision_function(k[np.ix_(b,a)])
                results.setdefault(tag,{})[f"svm{dim}_{gamma}"]=z/3
    return results


if __name__=="__main__":
    df=load_data()[0]
    with threadpool_limits(2):
        evaluate(df,svm(df,sys.argv[2:]),Path(sys.argv[1]))
