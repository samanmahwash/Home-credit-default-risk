"""Loading, stateless (row-wise) cleaning and the stratified 70/15/15 split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .config import DATA, PROC, SEED, TARGET

def load_raw():
    train = pd.read_csv(DATA / "application_train.csv")
    test = pd.read_csv(DATA / "application_test.csv")
    assert train.shape == (307511, 122), train.shape
    assert test.shape == (48744, 121), test.shape
    return train, test

def clean_rows(df):
    """Fixes that use only the values of the row itself, so they cannot leak."""
    df = df.copy()
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype("int8")
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    for col, new in [("DAYS_BIRTH", "AGE_YEARS"), ("DAYS_EMPLOYED", "EMPLOYED_YEARS"),
                     ("DAYS_ID_PUBLISH", "ID_PUBLISH_YEARS"),
                     ("DAYS_REGISTRATION", "REGISTRATION_YEARS"),
                     ("DAYS_LAST_PHONE_CHANGE", "PHONE_CHANGE_YEARS")]:
        df[new] = -df[col] / 365.25
        df = df.drop(columns=col)
    df["CODE_GENDER"] = df["CODE_GENDER"].replace("XNA", np.nan)
    df["ORGANIZATION_TYPE"] = df["ORGANIZATION_TYPE"].replace("XNA", "Not_Employed")
    df["NAME_FAMILY_STATUS"] = df["NAME_FAMILY_STATUS"].replace("Unknown", np.nan)
    df.loc[df["REGION_RATING_CLIENT_W_CITY"] < 0, "REGION_RATING_CLIENT_W_CITY"] = np.nan
    return df

def make_splits():
    """Stratified 70/15/15 split, done before ANY fitted transformation."""
    train, _ = load_raw()
    df = clean_rows(train)
    tr, rest = train_test_split(df, test_size=0.30, stratify=df[TARGET], random_state=SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest[TARGET], random_state=SEED)
    for name, part in [("train", tr), ("valid", va), ("test", te)]:
        part.to_pickle(PROC / f"{name}.pkl")
        part.to_csv(PROC / f"{name}_clean.csv.gz", index=False, compression={"method": "gzip", "compresslevel": 4})
    return tr, va, te

def get_split(name):
    path = PROC / f"{name}.pkl"
    if not path.exists():
        make_splits()
    return pd.read_pickle(path)

def xy(name):
    df = get_split(name)
    return df.drop(columns=[TARGET, "SK_ID_CURR"]), df[TARGET].to_numpy()
