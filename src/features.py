"""Domain features and fitted preprocessing (all fitted inside each CV fold)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from .config import SEED

EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
ENGINEERED = ["CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "ANNUITY_CREDIT_RATIO",
              "CREDIT_GOODS_RATIO", "INCOME_PER_FAMILY_MEMBER", "EMPLOYED_AGE_RATIO",
              "EXT_SOURCE_MEAN", "EXT_SOURCE_MIN", "EXT_SOURCE_STD", "EXT_SOURCE_NMISSING",
              "DOCUMENT_COUNT", "BUREAU_REQUESTS_TOTAL", "BUILDING_NMISSING"]
SKEWED = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
          "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "INCOME_PER_FAMILY_MEMBER"]

def add_features(X):
    X = X.copy()
    inc = X["AMT_INCOME_TOTAL"].replace(0, np.nan)
    ext = X[EXT]
    building = [c for c in X.columns if c.endswith(("_AVG", "_MODE", "_MEDI"))]
    new = pd.DataFrame({
        "CREDIT_INCOME_RATIO": X["AMT_CREDIT"] / inc,
        "ANNUITY_INCOME_RATIO": X["AMT_ANNUITY"] / inc,
        "ANNUITY_CREDIT_RATIO": X["AMT_ANNUITY"] / X["AMT_CREDIT"],
        "CREDIT_GOODS_RATIO": X["AMT_CREDIT"] / X["AMT_GOODS_PRICE"],
        "INCOME_PER_FAMILY_MEMBER": X["AMT_INCOME_TOTAL"] / X["CNT_FAM_MEMBERS"],
        "EMPLOYED_AGE_RATIO": X["EMPLOYED_YEARS"] / X["AGE_YEARS"],
        "EXT_SOURCE_MEAN": ext.mean(axis=1),
        "EXT_SOURCE_MIN": ext.min(axis=1),
        "EXT_SOURCE_STD": ext.std(axis=1),
        "EXT_SOURCE_NMISSING": ext.isna().sum(axis=1),
        "DOCUMENT_COUNT": X.filter(like="FLAG_DOCUMENT_").sum(axis=1),
        "BUREAU_REQUESTS_TOTAL": X.filter(like="AMT_REQ_CREDIT_BUREAU_").sum(axis=1, min_count=1),
        "BUILDING_NMISSING": X[building].isna().sum(axis=1),
    }, index=X.index)
    return pd.concat([X, new], axis=1)

class Engineer(BaseEstimator, TransformerMixin):
    """Adds features, then drops columns >60% missing (learned on the fit data only)."""
    def __init__(self, max_missing=0.60, keep=("OWN_CAR_AGE",)):
        self.max_missing, self.keep = max_missing, keep
    def fit(self, X, y=None):
        miss = add_features(X).isna().mean()
        self.drop_ = [c for c in miss[miss > self.max_missing].index if c not in self.keep]
        return self
    def transform(self, X):
        return add_features(X).drop(columns=self.drop_)

class Winsorizer(BaseEstimator, TransformerMixin):
    """log1p for skewed money columns, then clip continuous columns to train quantiles."""
    def __init__(self, lower=0.005, upper=0.995):
        self.lower, self.upper = lower, upper
    def _log(self, X):
        X = X.astype(float).copy()
        for c in X.columns.intersection(SKEWED):
            X[c] = np.log1p(X[c])
        return X
    def fit(self, X, y=None):
        Z = self._log(X)
        cont = Z.nunique() > 20          # never clip binary flags or small counts
        self.lo_ = Z.quantile(self.lower).where(cont, -np.inf)
        self.hi_ = Z.quantile(self.upper).where(cont, np.inf)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self
    def transform(self, X):
        return self._log(X).clip(self.lo_, self.hi_, axis=1)
    def get_feature_names_out(self, names=None):
        return self.feature_names_in_

def _categorical(X):
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]

def numeric_cols(X):
    cat = set(_categorical(X))
    return [c for c in X.columns if c not in cat]

def low_card(X):
    return [c for c in _categorical(X) if X[c].nunique() <= 10]

def high_card(X):
    return [c for c in _categorical(X) if X[c].nunique() > 10]

def preprocessor(linear=True):
    if linear:
        num = Pipeline([("winsor", Winsorizer()),
                        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler())])
    else:   # trees are invariant to monotone transforms: impute + flag only
        num = SimpleImputer(strategy="median", add_indicator=True)
    low = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                             min_frequency=0.005, sparse_output=False))])
    high_steps = [("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                  ("target", TargetEncoder(target_type="binary",
                                           cv=StratifiedKFold(5, shuffle=True, random_state=SEED)))]
    if linear:
        high_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([("num", num, numeric_cols), ("low", low, low_card),
                              ("high", Pipeline(high_steps), high_card)])

def full_pipeline(model, linear=True):
    return Pipeline([("engineer", Engineer()), ("prep", preprocessor(linear)), ("model", model)])
