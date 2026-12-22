"""Hazır özellik matrislerinden tek veya kalibre edilmiş tahmin."""
import numpy as np
from sklearn.preprocessing import normalize


def predict(model,features,calibration=None):
    if model["mode"].startswith("calibrated") and calibration is None:
        raise ValueError("Aynı kişiden ayrı etiketsiz kalibrasyon kayıtları gerekiyor")
    similarity = 0.
    for name,(weight,(mu,sd,basis),refs) in model["blocks"].items():
        x = (features[name]-mu)/sd
        if model["mode"].startswith("calibrated"):
            ref = (calibration[name]-mu)/sd
            if len(ref)<2:
                raise ValueError("Yetersiz kalibrasyon verisi")
            x = (x-ref.mean(0))/np.sqrt(.85*ref.var(0)+.15)
        if basis is not None:
            x = x-(x@basis)@basis.T
        similarity += weight*(normalize(x.clip(-5,5))@refs.T).astype(float)
    score = np.exp(2*model["gamma"]*(similarity-1))@model["dual"]
    return np.array(model["labels"])[score.argmax(1)]
