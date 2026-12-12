import joblib, numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from .config import ART, SEED
from .data import xy
from .features import full_pipeline

def make(key, **kw):
    """Return (pipeline, display name)."""
    bal = dict(class_weight="balanced")
    if key == "vanilla":
        return full_pipeline(LogisticRegression(C=np.inf, max_iter=400, **bal)), "Logistic Regression (unpenalised, balanced)"
    if key == "l2":
        p = dict(C=0.01) | kw
        return full_pipeline(LogisticRegression(max_iter=400, **bal, **p)), f"L2 Logistic Regression (C={p['C']}, balanced)"
    if key == "l1":
        p = dict(C=0.01) | kw
        return full_pipeline(LogisticRegression(l1_ratio=1, solver="liblinear", tol=1e-3, **bal, **p)), f"L1 Logistic Regression (C={p['C']}, balanced)"
    if key == "tree":
        p = dict(max_depth=6) | kw
        return full_pipeline(DecisionTreeClassifier(min_samples_leaf=200, random_state=SEED, **bal, **p), False), f"Decision Tree (depth={p['max_depth']}, balanced)"
    if key == "rf":
        p = dict(n_estimators=100, max_depth=14, min_samples_leaf=50) | kw
        return full_pipeline(RandomForestClassifier(max_samples=0.4, random_state=SEED, class_weight="balanced_subsample", **p), False), f"Random Forest ({p['n_estimators']} trees, depth={p['max_depth']}, balanced)"
    if key == "hgb":
        p = dict(learning_rate=0.1, max_iter=100, max_leaf_nodes=31) | kw
        return full_pipeline(HistGradientBoostingClassifier(min_samples_leaf=100, l2_regularization=1.0, early_stopping=False, random_state=SEED, **bal, **p), False), f"Gradient Boosting (lr={p['learning_rate']}, {p['max_iter']} iters, balanced)"
    raise KeyError(key)

def tune(key, grid):
    """Fit each candidate on train, score ROC-AUC on validation (test is never touched)."""
    X, y = xy("train"); V, v = xy("valid")
    rows, fitted = [], []
    for params in grid:
        pipe, _ = make(key, **params); pipe.fit(X, y)
        rows.append({**params, "train_auc": roc_auc_score(y, pipe.predict_proba(X)[:, 1]),
                     "valid_auc": roc_auc_score(v, pipe.predict_proba(V)[:, 1])})
        fitted.append(pipe)
    return pd.DataFrame(rows), fitted

def cross_validate_and_save(key, fitted=None, **params):
    """5-fold stratified CV on train, then save the model fitted on all of train."""
    X, y = xy("train")
    pipe, name = make(key, **params)
    scores = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        m = clone(pipe).fit(X.iloc[a], y[a])
        scores.append(roc_auc_score(y[b], m.predict_proba(X.iloc[b])[:, 1]))
    fitted = fitted if fitted is not None else pipe.fit(X, y)
    joblib.dump({"name": name, "cv": scores, "model": fitted}, ART / f"{key}.joblib", compress=3)
    print(f"{name}: CV ROC-AUC {np.mean(scores):.4f} +/- {np.std(scores):.4f}")
    return fitted

def feature_names(pipe):
    return [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
