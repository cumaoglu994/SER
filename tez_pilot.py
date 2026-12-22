"""TurEV-DB üzerinde sabit ayarlı, konuşmacı bazlı SVM pilotu."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def main():
    root = Path(__file__).resolve().parent / "data/raw/TurEV-DB"
    data = pd.concat([pd.read_csv(path).assign(emotion=path.stem.title())
                      for path in sorted((root / "Extracted CSV").glob("*.csv"))],
                     ignore_index=True)
    originals = {(p.name, p.parent.name) for p in (root / "Sound Source").rglob("*.wav")}
    assert len(data) == data.name.nunique() == 1735
    assert set(zip(data.name, data.emotion)) == originals
    X = data.drop(columns=["id", "name", "class", "emotion"]).to_numpy(float)
    assert X.shape == (1735, 1582) and np.isfinite(X).all()
    y = data.emotion.to_numpy()
    groups = data.name.str.split("_").str[0].to_numpy()
    assert len(set(groups)) == 6
    pred = np.empty_like(y)
    scores = []
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        model = make_pipeline(StandardScaler(), SVC(C=10, kernel="rbf", class_weight="balanced"))
        model.fit(X[train], y[train])
        pred[test] = model.predict(X[test])
        scores.append(accuracy_score(y[test], pred[test]))
        print(groups[test[0]], len(test), round(scores[-1], 4))
    print("Konuşmacı ortalaması", np.mean(scores))
    print("Toplam doğruluk", accuracy_score(y, pred), "Macro F1", f1_score(y, pred, average="macro"))
    print(classification_report(y, pred, digits=4))
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    mixed = cross_val_predict(model, X, y, cv=cv)
    print("Kayıt bazlı doğruluk", accuracy_score(y, mixed),
          "Macro F1", f1_score(y, mixed, average="macro"))


if __name__ == "__main__":
    main()
