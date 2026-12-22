"""Tek bir 16 kHz mono PCM16 kaydını, kalibrasyon olmadan değerlendir."""
import sys
import soundfile as sf
import torch
from dann import predict
from dann_features import encoder,embed


def single(bundle,session,pcm):
    if bundle["source"]!="emotion2vec":
        raise ValueError("emotion2vec ile eğitilmiş model gerekli")
    x=torch.from_numpy(embed(session,pcm)).unsqueeze(0)
    return torch.stack([predict(s,x) for s in bundle["states"]]).mean(0)[0]


if __name__=="__main__":
    torch.set_num_threads(2)
    model=torch.load(sys.argv[1],map_location="cpu",weights_only=True)
    audio,sr=sf.read(sys.argv[2],dtype="int16")
    if sr!=16000 or audio.ndim!=1 or len(audio)<800 or audio.max()==audio.min():
        raise ValueError("16 kHz mono, sessiz olmayan bir konuşma kaydı bekleniyor")
    scores=single(model,encoder(),audio)
    print(dict(zip(model["labels"],scores.tolist())))
