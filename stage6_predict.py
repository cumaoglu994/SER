"""Yerel eğitim çıktılarını yükleyerek hazır temsillerden tahmin."""
import joblib
import numpy as np
import torch
from stage6_hubert import PRIOR, predict as hubert_predict
from stage6_lora import LoRA, WAV, ALPHA, RANK, load_encoder, batch
from stage6_stack import concat,GROUPS


def restore(block,path):
    state = torch.load(path,map_location="cpu",weights_only=True)
    if (state["source"],state["rank"],state["alpha"])!=(WAV,RANK,ALPHA):
        raise ValueError("LoRA sürümü farklı")
    net = LoRA(block,state["mu"],state["sd"])
    if set(state["weights"])!={k for k,p in net.named_parameters() if p.requires_grad}:
        raise ValueError("Eksik LoRA katsayıları")
    net.load_state_dict(state["weights"],strict=False)
    return net.eval()


class Predictor:
    def __init__(self,out):
        self.net = restore(load_encoder(True).encoder.layers[-1],out/"lora_full.pt")
        self.hub = joblib.load(out/"hubert.joblib")
        self.rbf = joblib.load(out/"rbf.joblib")
        self.stack = joblib.load(out/"stack.joblib")
        self.prior = joblib.load(PRIOR/"full_model.joblib")

    @torch.inference_mode()
    def predict(self,frames,hubert,smile,wav,kind="rbf"):
        from wav_stack import merge,audio_predict,features
        from stack_models import matrix
        z = merge(matrix(self.prior["base"],smile),
                  audio_predict(self.prior["audio"],features(smile,wav)))
        d = dict(old=z,hub=hubert_predict(self.hub,hubert),
                 lora=self.net(*batch(frames,range(len(frames)))).numpy())
        if kind=="rbf":
            return self.rbf.predict(concat(d,GROUPS["combined"]))
        if kind not in ("combined","prior_hubert","hubert","hubert_lora"):
            raise ValueError(kind)
        return self.stack[kind].predict_proba(concat(d,GROUPS[kind]))
