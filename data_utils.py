"""
data_utils.py  -  loading the dataset and splitting it into train / test.
"""
import os
import numpy as np
import pandas as pd
import config


def load_dataset(use_demo_if_missing=True):
    """
    Load Porto Seguro train.csv.  If it is not there yet, fall back to the
    demo file (fake data with the same columns) so the code can still run.
    Returns: DataFrame, and a flag telling you which file was used.
    """
    if os.path.exists(config.DATA_PATH):
        df = pd.read_csv(config.DATA_PATH)
        # Preprocessing: drop the 20 'ps_calc_*' features. They are widely reported to
        # carry no signal, and the OpenML copy leaves them out, so Kaggle and OpenML
        # downloads give the same 37-feature table.
        df = df.drop(columns=[c for c in df.columns if c.startswith("ps_calc_")])
        return df, "REAL Porto Seguro data"
    if use_demo_if_missing:
        if not os.path.exists(config.DEMO_DATA_PATH):
            from make_demo_data import make_demo_data
            make_demo_data()
        return pd.read_csv(config.DEMO_DATA_PATH), "DEMO data (fake!) - put train.csv in data/"
    raise FileNotFoundError("Download train.csv from Kaggle into the data/ folder.")


def features_and_target(df):
    """Split a DataFrame into the feature matrix X (float) and the target y."""
    feature_cols = [c for c in df.columns if c not in (config.ID_COL, config.TARGET_COL)]
    X = df[feature_cols].to_numpy(dtype=np.float64)   # -1 (missing) stays as a value
    y = df[config.TARGET_COL].to_numpy(dtype=np.float64)
    return X, y, feature_cols


def stratified_split(X, y, test_fraction=config.TEST_FRACTION, seed=config.RANDOM_SEED):
    """Train / test split that keeps the same claim rate (~3.6%) in both parts."""
    rng = np.random.default_rng(seed)
    test_idx = []
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        test_idx.append(idx[: int(len(idx) * test_fraction)])
    test_idx = np.concatenate(test_idx)
    mask = np.zeros(len(y), dtype=bool)
    mask[test_idx] = True
    return X[~mask], X[mask], y[~mask], y[mask]


def sample_rows(X, y, n_rows, seed=config.RANDOM_SEED):
    """Random sample of n_rows (used to keep the demo fast). None = keep everything."""
    if n_rows is None or n_rows >= len(y):
        return X, y
    idx = np.random.default_rng(seed).choice(len(y), n_rows, replace=False)
    return X[idx], y[idx]
