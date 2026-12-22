"""Kaydedilmiş ağları yükleme ve hazır özelliklerden duygu tahmini."""
import torch
import numpy as np
from scipy.special import softmax
from multimodal import CrossGate, PREVIOUS
from mm_evaluate import combine


class Predictor:
    def __init__(self,checkpoint,with_stack=False):
        bundle = torch.load(checkpoint,map_location="cpu",weights_only=True)
        self.labels = bundle["labels"]
        self.columns = bundle["columns"]
        self.mode = bundle["mode"]
        self.stats = bundle["stats"]
        self.models = []
        for state in bundle["states"]:
            model = CrossGate()
            model.load_state_dict(state)
            self.models.append(model.eval())
        self.stack = None
        if with_stack:
            import joblib
            from pathlib import Path
            gate_file = Path(checkpoint).with_name("adaptive.pt")
            if self.mode=="asr" and gate_file.exists():
                self.adaptive = torch.load(gate_file,map_location="cpu",weights_only=True)
            from wav_stack import predict
            self.stack = joblib.load(PREVIOUS/"full_model.joblib")
            self.stack_predict = predict
            np.testing.assert_array_equal(self.columns,self.stack["columns"])
            np.testing.assert_array_equal(self.labels,self.stack["labels"])

    @torch.inference_mode()
    def predict(self,data,adaptive=False):
        def scale(key):
            mu,sd = self.stats[key]
            return ((torch.as_tensor(data[key],dtype=torch.float32)-mu)/sd).clamp(-5,5)
        frames = scale("frames")
        text = scale(self.mode) if self.mode!="no_text" else torch.zeros(len(frames),768)
        x = (frames,text,scale("smile"),scale("pooled"))
        logits = torch.stack([m(*x) for m in self.models]).mean(0).numpy()
        if adaptive:
            if self.mode!="asr" or self.stack is None or not hasattr(self,"adaptive"):
                raise ValueError("Uyarlamalı model için asr.pt ve with_stack=True gerekir")
            from mm_adaptive import AdaptiveGate, center
            from stack_models import matrix
            from wav_stack import audio_predict, features, merge
            x,w = np.asarray(data["smile"]),np.asarray(data["pooled"])
            z = merge(matrix(self.stack["base"],x),
                      audio_predict(self.stack["audio"],features(x,w)))
            gate = AdaptiveGate()
            gate.load_state_dict(self.adaptive["state"])
            return gate(center(np.column_stack((z,logits)))/self.adaptive["scale"]).softmax(1).numpy()
        if self.stack is None:
            return softmax(logits,axis=1)
        prior = self.stack_predict(self.stack,np.asarray(data["smile"]),np.asarray(data["pooled"]))
        return combine(logits,prior)
