"""LOSO için dış ve iç katların taban modellerini baştan eğitir."""
from itertools import combinations
from pathlib import Path
import json
import sys

import numpy as np
from egit import load_data, splits
from veri_hazirla import BASE, CLEAN, digest

PREVIOUS = BASE/"runs/20261222-190307-stage6"


def check_data():
    df,smile,_,audit = load_data()
    cfg = json.loads((PREVIOUS/"config.json").read_text())
    if cfg["files"] != audit["files"]:
        raise ValueError("Önceki deneyden farklı veri")
    expected = dict(cfg["features"])
    expected["wav_base.npz"] = json.loads((BASE/"runs"/cfg["previous"]/"config.json").read_text())["source"]["sha256"]
    for name,value in expected.items():
        if digest((CLEAN/name).read_bytes())!=value:
            raise ValueError(name)
    if not df.speaker.eq(df.name.str.split("_").str[0]).all():
        raise ValueError("Kimlikler uyumsuz")
    return df,smile


def schedule(df):
    # Bir (i,j) çifti hem i dış / j iç hem de j dış / i iç için aynı dört kişide eğitilir.
    people = sorted(df.speaker.unique())
    if len(people)!=6:
        raise ValueError("Konuşmacı sayısı")
    for i,person in enumerate(people):
        for held in [(person,),*((person,other) for other in people[i+1:])]:
            mask = df.speaker.isin(held).to_numpy()
            a,b = np.flatnonzero(~mask),np.flatnonzero(mask)
            for col in ["speaker","source_hash","pcm_hash"]:
                if set(df[col].iloc[a]) & set(df[col].iloc[b]):
                    raise ValueError(col)
            if set(df.label.iloc[a])!=set(range(4)):
                raise ValueError("Eksik eğitim sınıfı")
            yield "_".join(held),a,b


def train(out,component):
    df,smile = check_data()
    y = df.label.to_numpy()
    if component=="lora":
        import torch
        import stage6_lora as lora
        torch.set_num_threads(4)
        _,frames,x = lora.inputs()
        block = lora.load_encoder(True).encoder.layers[-1]
        targets = torch.tensor(y,dtype=torch.long)
    elif component=="acoustic":
        from stack_models import matrix,fit_base
        from wav_stack import features,train_audio,audio_predict,merge
        import stage6_hubert as hub
        _,hx = hub.inputs()
        with np.load(CLEAN/"wav_base.npz") as wav:
            np.testing.assert_array_equal(wav["ids"],df.pcm_hash.to_numpy(str))
            blocks = features(smile.astype("float32"),wav["X"].reshape(len(df),-1))
    else:
        raise ValueError(component)
    out.mkdir(parents=True,exist_ok=True)
    for tag,a,b in schedule(df):
        path = out/f"{component}_{tag}.npz"
        if path.exists():
            raise FileExistsError(path)
        print(component,tag,len(a),len(b),flush=True)
        if component=="lora":
            state,loss,logits,_ = lora.fit(block,frames,x,targets,a,b)
            if "_" not in tag:
                torch.save(state,out/f"adapter_{tag}.pt")
            z = logits.numpy()
        else:
            tree = matrix(fit_base(smile[a],y[a]),smile[b])
            ridge = audio_predict(train_audio(blocks,a,y),[v[b] for v in blocks])
            hu = hub.predict(hub.fit(hx[a],y[a]),hx[b])
            z = np.column_stack([merge(tree,ridge),hu])
        if not np.isfinite(z).all():
            raise ValueError(tag)
        np.savez(path,train=a,test=b,z=z)


if __name__=="__main__":
    train(Path(sys.argv[1]),sys.argv[2])
