"""LOSO altında konuşmacı normalizasyonu ve ses artırma karşılaştırması."""
from datetime import datetime
import json
import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from egit import splits
from loso_train import check_data
from veri_hazirla import BASE, CLEAN, EMOTIONS, SEED, digest

MODES = ["raw","projection","calibrated","within_class","calibrated_shift"]
LABELS = list(EMOTIONS)
GAMMA,ALPHA = .4,.08


def blocks(df,smile):
    # Her katmana eşit ölçek, her kodlayıcıya %40 ve openSMILE'a %20.
    yield "smile",.2,[smile.astype("float32")]
    for key,source,layers in [("wav","wav_base",[2,6,9,12]),("hubert","hubert",[2,4,6,9,12])]:
        all_x = []
        for file in [source,"aug_"+key+"_94","aug_"+key+"_106"]:
            with np.load(CLEAN/(file+".npz")) as f:
                np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
                np.testing.assert_array_equal(f["layers"],layers)
                all_x.append(f["X"])
        for i,k in enumerate(layers):
            yield key+str(k),.4/len(layers),[x[:,i] for x in all_x]


def partition(groups):
    half = np.zeros(len(groups),dtype=int)
    for g in np.unique(groups):
        ids = np.flatnonzero(groups==g)
        rng = np.random.default_rng([SEED,int(g)])
        half[rng.permutation(ids)[::2]] = 1
    return half


def transform(views,train,mode,groups,half,labels=None):
    clean = views[0]
    mu = clean[train].mean(0)
    sd = clean[train].std(0).clip(1e-6)
    x = [(v-mu)/sd for v in views]
    basis = None
    if mode=="projection":
        # Konuşmacı ortalamaları arasındaki dört yönü eğitimden belirle.
        means = np.stack([x[0][train[groups[train]==g]].mean(0) for g in np.unique(groups[train])])
        basis = np.linalg.qr((means[1:]-means[0]).T)[0]
        x = [v-(v@basis)@basis.T for v in x]
    elif mode=="within_class":
        directions = []
        for c in range(4):
            ids = train[labels==c]
            means = np.stack([x[0][ids[groups[ids]==g]].mean(0) for g in np.unique(groups[ids])])
            directions.extend(means[1:]-means[0])
        basis = np.linalg.qr(np.array(directions).T)[0]
        x = [v-(v@basis)@basis.T for v in x]
    elif mode.startswith("calibrated"):
        original = x[0].copy()
        for g in np.unique(groups):
            for side in (0,1):
                target = (groups==g)&(half==side)
                ref = original[(groups==g)&(half!=side)]
                center = ref.mean(0)
                scale = np.sqrt(.85*ref.var(0)+.15)
                for v in x:
                    v[target] = (v[target]-center)/scale
    if mode in ("within_class","calibrated_shift") and len(x)>1:
        shifts = np.stack([(v[train]-x[0][train]).mean(0) for v in x[1:]],axis=1)
        extra = np.linalg.qr(shifts)[0]
        x = [v-(v@extra)@extra.T for v in x]
        basis = extra if basis is None else np.column_stack((basis,extra))
    return [normalize(v.clip(-5,5)) for v in x],(mu,sd,basis)


def kernels(df,smile,train,test,mode,save=False):
    groups = df.speaker.values
    half = partition(groups)
    gram = np.zeros((2,len(train)+len(test),len(train)),dtype=float)
    info = {}
    for key,weight,views in blocks(df,smile):
        # Yalnız eğitim kayıtlarının artırılmış biçimleri buraya girer.
        ids = np.r_[train,test]
        subset = [views[0][ids]]
        for v in views[1:]:
            subset.append(np.vstack([v[train],views[0][test]]))
        x,stats = transform(subset,np.arange(len(train)),mode,groups[ids],half[ids],df.label.values[train])
        clean = x[0]
        if mode in ("within_class","calibrated_shift"):
            avg = clean.copy()
            clean = transform(subset[:1],np.arange(len(train)),mode,groups[ids],half[ids],df.label.values[train])[0][0]
        else:
            avg = normalize(sum(x)/len(x))
        avg[len(train):] = clean[len(train):]
        for i,z in enumerate([clean,avg]):
            gram[i] += weight*(z@z[:len(train)].T)
        if save:
            info[key] = (weight,stats,avg[:len(train)].copy())
    return np.exp(2*GAMMA*(gram-1)),info


def fit(K,y):
    n = len(y)
    tr = K[:n].copy()
    tr[np.diag_indices(n)] += ALPHA
    return solve(tr,np.eye(4)[y]-.25,assume_a="pos")


def main():
    df,smile = check_data()
    out = BASE/"runs"/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-stage8")
    out.mkdir()
    print(out,flush=True)
    groups = df.speaker.to_numpy()
    y = df.label.values
    scores = {m+suffix:np.full((len(df),4),np.nan) for m in MODES for suffix in ["","_aug"]}
    for k,a,b in splits(df,"speaker"):
        for mode in MODES:
            ks,_ = kernels(df,smile,a,b,mode)
            for K,suffix in zip(ks,["","_aug"]):
                scores[mode+suffix][b] = K[len(a):]@fit(K,y[a])
        np.savez(out/f"fold_{k}.npz",train=a,test=b,augmented_sources=np.repeat(a,2))
        print("Tamamlandı",k,groups[b[0]],flush=True)
    result = df[["name","speaker","emotion","speaker_fold"]].copy()
    result["calibration_half"] = partition(groups)
    old = pd.read_csv(BASE/"runs/20261222-190907-loso/predictions.csv")
    np.testing.assert_array_equal(old.name,df.name)
    result["stage7"] = old.loso
    for name,s in scores.items():
        if not np.isfinite(s).all():
            raise ValueError(name)
        result[name] = np.array(LABELS)[s.argmax(1)]
    reports = {}
    speakers = pd.DataFrame({"n":df.groupby("speaker").size()})
    for name in ["stage7",*scores]:
        p = result[name]
        report = classification_report(df.emotion,p,labels=LABELS,output_dict=True,zero_division=0)
        speakers[name] = (df.emotion==p).groupby(df.speaker).sum()
        report["speaker_mean"] = (speakers[name]/speakers.n).mean()
        reports[name] = report
        print(name,int(speakers[name].sum()),report["accuracy"],report["macro avg"]["f1-score"],flush=True)
        pd.DataFrame(confusion_matrix(df.emotion,p,labels=LABELS),index=LABELS,columns=LABELS).to_csv(out/f"cm_{name}.csv")
    print(speakers.to_string())
    result.to_csv(out/"predictions.csv",index=False)
    speakers.to_csv(out/"speakers.csv")
    np.savez(out/"scores.npz",**scores)
    (out/"metrics.json").write_text(json.dumps(reports,indent=2))
    (out/"config.json").write_text(json.dumps(dict(gamma=GAMMA,alpha=ALPHA,seed=SEED,classes=LABELS,
        files={f.name:digest(f.read_bytes()) for f in CLEAN.glob("aug_*.npz")}),indent=2))
    for mode in MODES[1:]:
        K,info = kernels(df,smile,np.arange(len(df)),np.array([],dtype=int),mode,True)
        if mode in ("projection","calibrated"):
            plain = {}
            for key,weight,views in blocks(df,smile):
                z,stats = transform(views[:1],np.arange(len(df)),mode,groups,partition(groups))
                plain[key] = (weight,stats,z[0])
            joblib.dump(dict(blocks=plain,dual=fit(K[0],y),gamma=GAMMA,mode=mode,labels=LABELS),out/f"{mode}.joblib")
        joblib.dump(dict(blocks=info,dual=fit(K[1],y),gamma=GAMMA,mode=mode,labels=LABELS),out/f"{mode}_aug.joblib")


if __name__=="__main__":
    with threadpool_limits(3):
        main()
