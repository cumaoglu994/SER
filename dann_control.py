"""Aynı tohumlarla GRL kapalı kontrol ağlarını sakla ve kat sonuçlarını doğrula."""
import sys
from pathlib import Path
import torch
import numpy as np
from dann import features,fit,predict,splits,SEEDS,LABELS


def main(out):
    df,x=features("emotion2vec")
    y=torch.tensor(df.label.values,dtype=torch.long)
    with np.load(out/"probabilities.npz") as prob:
        for k,a,b in [*splits(df,"speaker"),("full",np.arange(len(df)),None)]:
            people,g=np.unique(df.speaker.values[a],return_inverse=True)
            states=[fit(x[a],y[a],torch.tensor(g,dtype=torch.long),seed,0.) for seed in SEEDS]
            if b is not None:
                for i,state in enumerate(states):
                    np.testing.assert_allclose(predict(state,x[b]),prob["control"][i,b],atol=2e-6)
            torch.save(dict(states=states,labels=LABELS,source="emotion2vec",train=a.tolist(),
                            speakers=people.tolist()),out/f"control_{k}.pt")


if __name__=="__main__":
    torch.set_num_threads(3)
    main(Path(sys.argv[1]))
