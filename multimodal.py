"""Wav2Vec zaman dizisi, BERTurk sorgusu ve openSMILE ile duygu sınıflandırma."""
from datetime import datetime
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import classification_report, confusion_matrix
from egit import load_data, splits
from veri_hazirla import BASE, CLEAN, EMOTIONS, digest

SEEDS = (42, 43, 44)
MODES = ("asr","reference","no_text")
EPOCHS = 16
PREVIOUS = BASE/"runs/20261222-182848-wav-stack"


class CrossGate(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        def branch(n):
            return nn.Sequential(nn.Dropout(.25), nn.Linear(n,dim), nn.LayerNorm(dim), nn.GELU())
        self.audio = branch(1536)
        self.text = branch(768)
        self.smile = branch(1582)
        self.pooled = branch(6144)
        self.cross = nn.MultiheadAttention(dim,4,dropout=.1,batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.gates = nn.Linear(4*dim,3*dim)
        self.head = nn.Sequential(nn.LayerNorm(dim),nn.Dropout(.25),nn.Linear(dim,4))

    def forward(self,frames,text,smile,pooled):
        h,q = self.audio(frames),self.text(text)
        context,_ = self.cross(q[:,None],h,h,need_weights=False)
        a = self.norm(context[:,0]+h.mean(1))
        parts = torch.stack([a,self.smile(smile),self.pooled(pooled)],1)
        w = self.gates(torch.cat([parts.flatten(1),q],1)).view_as(parts).softmax(1)
        return self.head((w*parts).sum(1))


def load_inputs():
    df,x,cols,audit = load_data()
    with np.load(CLEAN/"mm.npz") as f,np.load(CLEAN/"wav_base.npz") as wav:
        for d in [f,wav]:
            np.testing.assert_array_equal(d["ids"],df.pcm_hash.to_numpy(str))
        if str(f["text_hash"])!=digest((CLEAN/"mm_texts.csv").read_bytes()):
            raise ValueError("Metin değişmiş")
        data = dict(frames=f["frames"],asr=f["asr"],reference=f["reference"],
                    smile=x.astype("float32"),pooled=wav["X"].reshape(len(df),-1))
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Geçersiz girdi")
    return df,{k:torch.from_numpy(v) for k,v in data.items()},cols,audit


def scale(data,train):
    stats,scaled = {},{}
    for k,x in data.items():
        v = x[train].flatten(0,-2)
        sd,mu = torch.std_mean(v,dim=0,correction=0)
        stats[k] = (mu,sd.clamp_min(1e-5))
        scaled[k] = ((x-mu)/stats[k][1]).clamp(-5,5)
    scaled["no_text"] = torch.zeros_like(scaled["asr"])
    return stats,scaled


def fit(data,y,train,test,seed,mode):
    torch.manual_seed(seed)
    model = CrossGate()
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=.00015)
    criterion = nn.CrossEntropyLoss(label_smoothing=.04)
    inputs = (data["frames"],data[mode],data["smile"],data["pooled"])
    for epoch in range(EPOCHS):
        model.train()
        for idx in train[torch.randperm(len(train))].split(128):
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(*(x[idx] for x in inputs)),y[idx])
            loss.backward()
            opt.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        logits = model(*(x[test] for x in inputs)).numpy() if len(test) else None
    return model.state_dict(),logits


def train(out):
    df,data,cols,audit = load_inputs()
    y = torch.tensor(df.label.values,dtype=torch.long)
    np.testing.assert_array_equal(np.array(list(EMOTIONS))[y.numpy()],df.emotion)
    cfg = dict(files=audit["files"],seeds=SEEDS,epochs=EPOCHS,labels=list(EMOTIONS),
               previous=PREVIOUS.name,modes=MODES,mm_hash=digest((CLEAN/"mm.npz").read_bytes()))
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    for tag,a,b in [*splits(df,"record"),("full",np.arange(len(df)),np.array([],dtype=int))]:
        a,b = torch.from_numpy(a),torch.from_numpy(b)
        stats,scaled = scale(data,a)
        results = {}
        for mode in MODES:
            states,logits = [],[]
            for seed in SEEDS:
                state,pred = fit(scaled,y,a,b,seed,mode)
                if len(b):
                    logits.append(pred)
                else:
                    states.append(state)
            if len(b):
                results[mode] = np.stack(logits)
            else:
                torch.save(dict(states=states,stats=stats,mode=mode,columns=cols.tolist(),
                                labels=list(EMOTIONS)),out/f"{mode}.pt")
            print(tag,mode,flush=True)
        if len(b):
            np.savez(out/f"fold_{tag}.npz",ids=b.numpy(),**results)


if __name__=="__main__":
    torch.set_num_threads(3)
    out = BASE/"runs"/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-mm")
    out.mkdir()
    print(out,flush=True)
    train(out)
