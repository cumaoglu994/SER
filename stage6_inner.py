"""Üst sınıflandırıcıyı eğitmek için yalnız iç katlardan LoRA skorları."""
from pathlib import Path
import sys
import numpy as np
import torch
from stage6_lora import inputs,fit,load_encoder
from egit import splits
from veri_hazirla import BASE

PRIOR = BASE/"runs/20261222-182848-wav-stack"


def main(out):
    df,frames,x = inputs()
    y = torch.tensor(df.label.values,dtype=torch.long)
    block = load_encoder(True).encoder.layers[-1]
    for tag,a,_ in [*splits(df,"record"),("full",np.arange(len(y)),None)]:
        with np.load(PRIOR/f"inner_{tag}.npz") as old:
            np.testing.assert_array_equal(a,old["ids"])
            fold = old["fold"]
        scores = np.full((len(a),4),np.nan)
        base = scores.copy()
        for k in [1,2,3]:
            print("İç eğitim",tag,k,flush=True)
            mask = fold==k
            _,_,pred,frozen = fit(block,frames,x,y,a[~mask],a[mask])
            scores[mask] = pred.numpy()
            base[mask] = frozen.numpy()
        if not np.isfinite(scores).all():
            raise ValueError(tag)
        np.savez(out/f"lora_inner_{tag}.npz",ids=a,fold=fold,logits=scores,frozen=base)


if __name__=="__main__":
    torch.set_num_threads(4)
    main(Path(sys.argv[1]))
