"""Son Wav2Vec2 bloğunda Q ve V için düşük dereceli adaptasyon."""
import copy
from datetime import datetime
import json
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from egit import load_data, splits
from veri_hazirla import BASE, CLEAN, SEED, EMOTIONS
from stage6_features import load_encoder, WAV

EPOCHS = 6
RANK, ALPHA = 8, 16


class Adapter(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.frozen = layer.requires_grad_(False)
        self.A = nn.Linear(layer.in_features,RANK,bias=False)
        self.B = nn.Linear(RANK,layer.out_features,bias=False)
        nn.init.zeros_(self.B.weight)

    def forward(self,x):
        return self.frozen(x)+(ALPHA/RANK)*self.B(self.A(x))


class LoRA(nn.Module):
    def __init__(self,block,mu,sd):
        super().__init__()
        self.block = copy.deepcopy(block).eval().requires_grad_(False)
        att = self.block.attention
        att.q_proj,att.v_proj = Adapter(att.q_proj),Adapter(att.v_proj)
        self.register_buffer("mu",mu)
        self.register_buffer("sd",sd)
        self.head = nn.Sequential(nn.Dropout(.3),nn.Linear(1536,4))

    def pool(self,h,lengths):
        mask = torch.arange(h.shape[1])[None,:] < lengths[:,None]
        hidden = self.block(h,attention_mask=mask[:,None,None,:])
        m = mask.unsqueeze(-1)
        avg = (hidden*m).sum(1)/lengths[:,None]
        var = ((hidden-avg[:,None]).square()*m).sum(1)/lengths[:,None]
        return torch.cat([avg,var.clamp_min(1e-12).sqrt()],dim=1)

    def forward(self,h,lengths):
        return self.head(((self.pool(h,lengths)-self.mu)/self.sd).clamp(-6,6))


def inputs():
    df = load_data()[0]
    with np.load(CLEAN/"wav11.npz") as cache,np.load(CLEAN/"wav_base.npz") as pooled:
        for f in [cache,pooled]:
            np.testing.assert_array_equal(f["ids"],df.pcm_hash.to_numpy(str))
        np.testing.assert_array_equal(cache["source"],WAV)
        frames = torch.from_numpy(cache["frames"]).split(cache["lengths"].tolist())
        x = torch.from_numpy(pooled["X"][:,-1].copy())
    return df,frames,x


def batch(frames,idx):
    seq = [frames[i] for i in idx]
    return pad_sequence(seq,batch_first=True),torch.tensor([len(s) for s in seq])


def fit(block,frames,x,y,a,b):
    torch.manual_seed(SEED)
    sd,mu = torch.std_mean(x[a],0,correction=0)
    net = LoRA(block,mu,sd.clamp_min(1e-5))
    baseline = copy.deepcopy(net.head)
    params = [p for p in net.block.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([dict(params=params,lr=.0007),dict(params=net.head.parameters(),lr=.002),
                            dict(params=baseline.parameters(),lr=.002)],weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=.0001)
    fixed = ((x-net.mu)/net.sd).clamp(-6,6)
    criterion = nn.CrossEntropyLoss(label_smoothing=.03)
    history = []
    for epoch in range(EPOCHS):
        order = np.random.default_rng(SEED+epoch).permutation(a)
        batches = [sorted(group,key=lambda i:len(frames[i])) for group in np.array_split(order,4)]
        total = 0.
        for group in batches:
            for start in range(0,len(group),48):
                idx = group[start:start+48]
                opt.zero_grad(set_to_none=True)
                logits = net(*batch(frames,idx))
                loss = criterion(logits,y[idx])
                (loss+criterion(baseline(fixed[idx]),y[idx])).backward()
                nn.utils.clip_grad_norm_(params,1.)
                opt.step()
                total += loss.item()*len(idx)
        schedule.step()
        history.append(total/len(a))
        print(epoch+1,round(history[-1],4),flush=True)
    net.eval()
    baseline.eval()
    delta = {k:p.detach().clone() for k,p in net.named_parameters() if p.requires_grad}
    if not all(torch.isfinite(t).all() for t in delta.values()):
        raise ValueError("Geçersiz ağırlık")
    state = dict(weights=delta,mu=net.mu,sd=net.sd,baseline=baseline.state_dict(),
                 rank=RANK,alpha=ALPHA,source=WAV,labels=list(EMOTIONS))
    with torch.no_grad():
        logits = torch.cat([net(*batch(frames,b[i:i+40])) for i in range(0,len(b),40)]) if len(b) else None
        return state,history,logits,baseline(fixed[b])


def main():
    df,frames,x = inputs()
    y = torch.tensor(df.label.values,dtype=torch.long)
    block = load_encoder(True).encoder.layers[-1]
    check = LoRA(block,torch.zeros(1536),torch.ones(1536))
    with torch.no_grad():
        pooled = check.pool(*batch(frames,range(16)))
        print("Sıfır LoRA farkı",float((pooled-x[:16]).abs().max()))
        torch.testing.assert_close(pooled,x[:16],atol=2e-4,rtol=1e-3)
    out = BASE/"runs"/(datetime.now().strftime("%Y%m%d-%H%M%S")+"-stage6")
    out.mkdir()
    print(out,flush=True)
    history = {}
    for tag,a,b in [*splits(df,"record"),("full",np.arange(len(y)),np.array([],dtype=int))]:
        print("Kat",tag,flush=True)
        state,h,p,base = fit(block,frames,x,y,a,b)
        history[str(tag)] = h
        torch.save(state,out/f"lora_{tag}.pt")
        if len(b):
            np.savez(out/f"lora_{tag}.npz",ids=b,logits=p.numpy(),frozen=base.numpy())
        (out/"loss.json").write_text(json.dumps(history,indent=2))


if __name__=="__main__":
    torch.set_num_threads(5)
    main()
