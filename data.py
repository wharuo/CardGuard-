
import pandas as pd
from typing import Tuple, List, Optional
from sklearn.model_selection import train_test_split

def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def split_data(df: pd.DataFrame, target: str, test_size: float, val_size: float, seed: int, stratify: bool=True):
    y = df[target]
    X = df.drop(columns=[target])
    strat = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)
    # validation split from train
    strat_v = y_train if stratify else None
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=val_size, random_state=seed, stratify=strat_v)
    return (X_tr, y_tr), (X_val, y_val), (X_test, y_test)
