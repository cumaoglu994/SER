"""Regenerate inner LOSO features, matching the previous three-seed hybrid."""
import sys
from pathlib import Path
import numpy as np
import torch
from loso_train import schedule
from stage10_hybrid import inputs,base_features,stats,transform,fit,predict_hybrid,SEEDS
from veri_hazirla import BASE

PRIOR=BASE/"runs/20261222-195103-stage10"


def main(out):
    df,e,h=inputs()
    base=base_features(df)
    y=torch.tensor(df.label.values,dtype=torch.long)
    g=torch.tensor(df.speaker_fold.values)
    for tag,a,b in schedule(df):
        if "_" in tag:
            sd,mu=torch.std_mean(base[a],dim=0,correction=0)
            params=(stats(e[a],h[a]),mu,sd.clamp_min(1e-5))
            train=transform(e[a],h[a],base[a],params)
            bundle=dict(states=[fit(train,y[a],g[a],seed) for seed in SEEDS],stats=params)
        else:
            k=int(g[b[0]])
            bundle=torch.load(PRIOR/f"hybrid_{k}.pt",map_location="cpu",weights_only=True)
            np.testing.assert_array_equal(a,bundle["train"])
        probs=predict_hybrid(bundle,e[b],h[b],base[b]).numpy()
        if "_" not in tag:
            np.testing.assert_allclose(probs,np.load(PRIOR/"hybrid.npy")[:,b],atol=1e-5)
        np.savez(out/f"hybrid_{tag}.npz",train=a,test=b,prob=probs.mean(0))
        print(tag,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    main(Path(sys.argv[1]))
