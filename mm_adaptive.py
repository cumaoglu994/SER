"""Kat dışı eğitim skorlarından kayıt başına uzman ağırlığı öğren."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import classification_report, confusion_matrix

from multimodal import fit, scale, load_inputs, PREVIOUS, SEEDS
from egit import splits
from veri_hazirla import EMOTIONS


class AdaptiveGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(11))
        self.confidence = nn.Parameter(torch.zeros(11,11))
        self.offset = nn.Parameter(torch.zeros(4))

    def forward(self,z):
        # Sınıf sırasından bağımsız güven göstergesi
        top = z.topk(2,dim=2).values
        margin = top[:,:,0]-top[:,:,1]
        gate = (self.bias+margin@self.confidence).softmax(1)
        return 5*(z*gate.unsqueeze(2)).sum(1)+self.offset


def center(x):
    v = torch.as_tensor(x,dtype=torch.float32).reshape(-1,11,4)
    return v-v.mean(2,keepdim=True)


def learn(x,y):
    z = center(x)
    sd = z.square().mean((0,2),keepdim=True).sqrt().clamp_min(1e-6)
    z = z/sd
    net = AdaptiveGate()
    opt = torch.optim.Adam(net.parameters(),lr=.03)
    for _ in range(200):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(net(z),y)
        penalty = .002*net.bias.square().sum()+.02*net.confidence.square().sum()+.005*net.offset.square().sum()
        (loss+penalty).backward()
        opt.step()
    return net,sd


def main(out):
    df,data,cols,_ = load_inputs()
    y = torch.tensor(df.label.values,dtype=torch.long)
    p = np.zeros((len(y),4))
    for tag,a,b in [*splits(df,"record"),("full",np.arange(len(y)),None)]:
        with np.load(PREVIOUS/f"inner_{tag}.npz") as inner:
            np.testing.assert_array_equal(inner["ids"],a)
            fold = inner["fold"]
            oof = np.full((len(a),4),np.nan)
            for k in [1,2,3]:
                mask = fold==k
                tr,va = torch.from_numpy(a[~mask]),torch.from_numpy(a[mask])
                _,scaled = scale(data,tr)
                _,oof[mask] = fit(scaled,y,tr,va,SEEDS[0],"asr")
            if not np.isfinite(oof).all():
                raise ValueError("Eksik iç tahmin")
            x = np.column_stack((inner["z"],oof))
            np.savez(out/f"adaptive_inner_{tag}.npz",x=x,ids=a,fold=fold)
        model,scale_factor = learn(x,y[a])
        if b is not None:
            with np.load(PREVIOUS/f"outer_{tag}.npz") as old,np.load(out/f"fold_{tag}.npz") as new:
                for f in [old,new]:
                    np.testing.assert_array_equal(f["ids"],b)
                test = np.column_stack((old["z"],new["asr"].mean(0)))
                with torch.no_grad():
                    p[b] = model(center(test)/scale_factor).softmax(1).numpy()
        else:
            torch.save(dict(state=model.state_dict(),scale=scale_factor),out/"adaptive.pt")
        print(tag,flush=True)
    labels = list(EMOTIONS)
    pred = np.array(labels)[p.argmax(1)]
    np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
    table = df[["name","emotion","record_fold"]].assign(prediction=pred)
    table[["p_"+c for c in labels]] = p
    table.to_csv(out/"adaptive_predictions.csv",index=False)
    report = classification_report(df.emotion,pred,labels=labels,output_dict=True)
    report["fold_correct"] = (df.emotion==pred).groupby(df.record_fold).sum().tolist()
    (out/"adaptive_metrics.json").write_text(json.dumps(report,indent=2))
    pd.DataFrame(confusion_matrix(df.emotion,pred,labels=labels),index=labels,columns=labels).to_csv(out/"confusion_adaptive.csv")
    print(report["accuracy"],report["macro avg"],report["fold_correct"])


if __name__=="__main__":
    torch.set_num_threads(3)
    main(Path(sys.argv[1]))
