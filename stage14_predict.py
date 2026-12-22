"""Apply a fitted stage14_ridge bundle to one original recording."""
import sys
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.preprocessing import normalize
from stage14_views import view, encoder, embed
from stage14_ridge import gram, representation
from veri_hazirla import preprocess


def features(path, names, session):
    raw,sr=sf.read(path,always_2d=True)
    return waveform_features(raw.mean(axis=1),sr,names,session)


def waveform_features(raw,sr,names,session):
    pcm=preprocess(raw,sr)
    if len(pcm)<3200:
        raise ValueError("Ses çok kısa")
    original=np.rint(resample_poly(raw,16000,sr)*32767).clip(-32768,32767).astype("int16")
    xs=[]
    for name in names:
        if name=="clean":
            wav=pcm
        elif name=="original":
            wav=original
        else:
            wav=view(name,pcm)
        xs.append(embed(session,wav))
    return np.mean(xs,axis=0).astype(float)


def score(x,ref,gamma,alpha):
    u=normalize(x.reshape(1,-1)[:,:ref.shape[1]])
    return (gram(u,ref,gamma)@alpha+.25)[0]


if __name__=="__main__":
    with np.load(sys.argv[1]) as model:
        x=features(sys.argv[2],model["names"],encoder())
        x=representation(x[None],str(model.get("mode","raw")))[0]
        z=score(x,model["ref"],model["gamma"],model["alpha"])
        print(model["labels"][z.argmax()],dict(zip(model["labels"].tolist(),z.tolist())))
