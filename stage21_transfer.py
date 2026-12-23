"""Secondary comparison to the three-class pilot, holding all speakers out once."""
import json
import numpy as np
import pandas as pd
from scipy.linalg import solve, cho_factor, cho_solve
from threadpoolctl import threadpool_limits
from stage21_full import DEST, LABELS, condition, kernel, load, inventory, turkish
from stage21_data import MAP
from sklearn.metrics import confusion_matrix, f1_score


def block_loo(k,y,groups):
    """Exact group deletion formula for ridge, checked against explicit refits."""
    a = k.copy()
    a.flat[::len(a)+1] += .25
    inv = cho_solve(cho_factor(a,check_finite=False),np.eye(len(a)),check_finite=False)
    coef = inv@y
    output = np.zeros_like(y)
    for actor in np.unique(groups):
        held = groups==actor
        output[held] = y[held]-solve(inv[np.ix_(held,held)],coef[held],assume_a='pos')
    return output


def run():
    tr,tx = turkish()
    en = inventory()
    idx = tr.emotion.isin(MAP.values()).to_numpy()
    tx,tr = tx[idx],tr[idx].reset_index(drop=True)
    x = np.vstack([tx,load(en)])
    k = kernel(x,.5)
    n = len(tr)
    labels = list(MAP.values())
    classes = np.asarray(labels)
    def targets(frame):
        return np.eye(3)[frame.emotion.map(labels.index).to_numpy()]-1/3
    yt,ye = targets(tr),targets(en)
    out = {}
    def save(name,frame,z):
        pred = classes[z.argmax(1)]
        cm = confusion_matrix(frame.emotion,pred,labels=labels)
        out[name] = dict(n=len(frame),correct=int(cm.trace()),accuracy=float(cm.trace()/len(frame)),
                         uar=float(np.mean(cm.diagonal()/cm.sum(1))),macro_f1=f1_score(frame.emotion,pred,average='macro'),confusion=cm.tolist())
        frame[name] = pred
        print(name,len(frame),cm.trace(),flush=True)
    for name,frame,a,y in [('tr3',tr,k[:n,:n],yt),('en3',en,k[n:,n:],ye)]:
        z = block_loo(a,y,frame.speaker.to_numpy())
        test = frame.speaker.to_numpy()==frame.speaker.iloc[0]
        direct = a[np.ix_(test,~test)]@solve(a[np.ix_(~test,~test)]+.25*np.eye(sum(~test)),y[~test],assume_a='pos')
        np.testing.assert_allclose(z[test],direct,atol=1e-8)
        save(name+'_baseline',frame,z)
    residual,offset = condition(k,n,ye,np.ones(len(en)))
    save('tr3_mixed',tr,offset+block_loo(residual,yt-offset,tr.speaker.to_numpy()))
    save('tr3_transfer',tr,offset)
    coef = solve(k[:n,:n]+.25*np.eye(n),yt,assume_a='pos')
    save('en3_transfer',en,k[n:,:n]@coef)
    (DEST/'transfer.json').write_text(json.dumps(dict(labels=labels,results=out),indent=2)+'\n')
    for prefix,frame in [('tr3',tr),('en3',en)]:
        frame[['name','speaker','emotion']+[c for c in out if c.startswith(prefix)]].to_csv(DEST/(prefix+'.csv'),index=False)


if __name__=='__main__':
    with threadpool_limits(3):
        run()
