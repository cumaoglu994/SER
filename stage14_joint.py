"""Add auxiliary acoustic kernels to the mean of the two Base views."""
from pathlib import Path
import sys
from stage14_ridge import load_data,read,representation,normalize,train,gram,threadpool_limits,np,schedule
from stage14 import evaluate,CLEAN


def encoders(df):
    with np.load(CLEAN/"large_frames.npz") as f:
        np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
        frames=np.split(f["X"],f["lengths"].cumsum()[:-1])
        large=np.stack([np.r_[x.mean(0),x.std(0)] for x in frames])
    with np.load(CLEAN/"hubert.npz") as f:
        np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
        hub=f["X"]
    return normalize(large.astype(float)),np.column_stack([normalize(x.astype(float)) for x in hub.transpose(1,0,2)])/np.sqrt(hub.shape[1])


def joint(df,names):
    x=representation(np.mean([read(n,df) for n in names],axis=0).astype(float),"center")
    y=df.label.values
    large,hub=encoders(df)
    results={}
    base=normalize(x)
    for key,w,u in [("large",.1,large),("large",.3,large),("hub",.1,hub),("hub",.3,hub),
                    ("joint",.2,np.column_stack([large,hub])/np.sqrt(2))]:
        v=np.column_stack([np.sqrt(1-w)*base,np.sqrt(w)*u])
        k=gram(v,v,.25)
        for tag,a,b in schedule(df):
            p=k[np.ix_(b,a)]@train(k[np.ix_(a,a)],y[a],.25)
            results.setdefault(tag,{})[f"{key}_{w}"]=p
    return results


if __name__=="__main__":
    df=load_data()[0]
    with threadpool_limits(2):
        evaluate(df,joint(df,sys.argv[2:]),Path(sys.argv[1]))
