"""Dört akustik sınıflandırıcı ve kat dışı olasılıklarla lojistik regresyon."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from joblib import Parallel, delayed

from veri_hazirla import SEED, EMOTIONS

NAMES = ["catboost", "xgboost", "lightgbm", "hgb"]


def models():
    return [
        CatBoostClassifier(iterations=350, depth=5, learning_rate=.11, l2_leaf_reg=2,
                           rsm=.10, border_count=32, random_seed=SEED, verbose=False,
                           thread_count=2, allow_writing_files=False, loss_function="MultiClass"),
        XGBClassifier(n_estimators=210, max_depth=4, learning_rate=.10, min_child_weight=1,
                      subsample=.85, colsample_bytree=.20, reg_lambda=1., tree_method="hist",
                      max_bin=48, random_state=SEED, n_jobs=2),
        LGBMClassifier(n_estimators=180, num_leaves=13, learning_rate=.09, min_child_samples=12,
                       colsample_bytree=.12, subsample=.85, subsample_freq=1, reg_lambda=.25,
                       max_bin=32, random_state=SEED, n_jobs=2, verbosity=-1, force_col_wise=True),
        HistGradientBoostingClassifier(max_iter=160, max_leaf_nodes=15, learning_rate=.12,
                       l2_regularization=.05, max_features=.08, min_samples_leaf=10, max_bins=32,
                       early_stopping=False, random_state=SEED),
    ]


def probabilities(model, X):
    if not np.array_equal(model.classes_, np.arange(len(EMOTIONS))):
        raise ValueError("Sınıf sırası farklı")
    if isinstance(model, LGBMClassifier):
        X = pd.DataFrame(X, columns=model.feature_name_)
    p = model.predict_proba(X)
    if not np.allclose(p.sum(axis=1), 1) or np.min(p) < 0:
        raise ValueError("Geçersiz olasılık")
    return p


def fit_base(X, y):
    return Parallel(n_jobs=4, prefer="threads")(delayed(m.fit)(X, y) for m in models())


def matrix(base, X):
    return np.column_stack([probabilities(m, X) for m in base])


def train_stack(X, y, ids, path):
    oof = np.full((len(y), len(NAMES)*len(EMOTIONS)), np.nan)
    fold = np.zeros(len(y), dtype=int)
    cv = StratifiedKFold(n_splits=3, random_state=SEED, shuffle=True)
    for k, (a,b) in enumerate(cv.split(X,y), 1):
        if np.intersect1d(ids[a],ids[b]).size or np.any(fold[b]):
            raise ValueError("İç kat çakışması")
        oof[b] = matrix(fit_base(X[a],y[a]), X[b])
        fold[b] = k
        print(path.stem, "iç kat", k, flush=True)
    if not np.isfinite(oof).all():
        raise ValueError("Eksik iç tahmin")
    np.savez_compressed(path, ids=ids, fold=fold, oof=oof, y=y)
    meta = LogisticRegression(C=1., max_iter=1500).fit(oof,y)
    return fit_base(X,y), meta


def predict(base, meta, X):
    Z = matrix(base,X)
    return {**dict(zip(NAMES, np.split(Z, len(NAMES), axis=1))),
            "stacking": probabilities(meta,Z)}
