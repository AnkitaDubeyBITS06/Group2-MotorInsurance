"""
a2/data.py - the same data and preprocessing as Assignment 1, plus EFB.

* Porto Seguro train.csv, 595,212 rows; the 20 ps_calc_* columns are dropped (37 features)
* missing values stay coded as -1; stratified 80/20 train/test split, seed 42
* one-hot encoding of the 14 categorical columns (207 columns) and Exclusive Feature
  Bundling (EFB) to pack the mutually exclusive one-hot columns back together
  (Assignment 1, Section 5)
"""
import gzip
import os
import urllib.request

import numpy as np
import pandas as pd

from a2 import settings


def download_data():
    """Download the public OpenML copy of the Kaggle training file if data/train.csv is missing."""
    if os.path.exists(settings.DATA_PATH):
        print(f"train.csv is already in place: {settings.DATA_PATH}")
        return
    os.makedirs(os.path.dirname(settings.DATA_PATH), exist_ok=True)
    print("Downloading the dataset from OpenML (dataset 42206, about 100 MB, first time only)...")
    with urllib.request.urlopen(settings.OPENML_URL, timeout=120) as resp:
        raw = resp.read()
    if raw[:2] == b"\x1f\x8b":                                  # gzip-compressed
        raw = gzip.decompress(raw)
    text = raw.decode("utf-8", errors="replace")
    header, body = text.split("@data", 1) if "@data" in text else text.split("@DATA", 1)
    names = [ln.split()[1].strip("'\"") for ln in header.splitlines()
             if ln.strip().lower().startswith("@attribute")]
    from io import StringIO
    df = pd.read_csv(StringIO(body), header=None, names=names, na_values=["?"],
                     quotechar="'", comment="%", skipinitialspace=True, low_memory=False)
    df = df.apply(lambda c: pd.to_numeric(c.astype("object"), errors="coerce")).fillna(-1)
    for c in df.columns:                                        # whole numbers back to int
        if np.all(np.mod(df[c], 1) == 0):
            df[c] = df[c].astype(np.int64)
    if settings.ID_COL not in df.columns:
        df.insert(0, settings.ID_COL, np.arange(len(df)))
    first = [settings.ID_COL, settings.TARGET_COL]
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_csv(settings.DATA_PATH, index=False)
    print(f"Saved {len(df):,} rows to {settings.DATA_PATH}")


def stratified_split(X, y, test_fraction=settings.TEST_FRACTION, seed=settings.RANDOM_SEED):
    """Train/test split that keeps the same claim rate (3.64%) in both parts."""
    rng = np.random.default_rng(seed)
    test_idx = []
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        test_idx.append(idx[: int(len(idx) * test_fraction)])
    mask = np.zeros(len(y), dtype=bool)
    mask[np.concatenate(test_idx)] = True
    return X[~mask], X[mask], y[~mask], y[mask]


def load_split():
    """Returns X_train, X_test (float32), y_train, y_test (float64) and the feature names."""
    df = pd.read_csv(settings.DATA_PATH)
    df = df.drop(columns=[c for c in df.columns if c.startswith("ps_calc_")])   # no signal
    feats = [c for c in df.columns if c not in (settings.ID_COL, settings.TARGET_COL)]
    X = df[feats].to_numpy(dtype=np.float32)          # -1 (missing) stays as its own value
    y = df[settings.TARGET_COL].to_numpy(dtype=np.float64)
    X_tr, X_te, y_tr, y_te = stratified_split(X, y)
    return X_tr, X_te, y_tr, y_te, feats


def one_hot(X, feats):
    """One-hot encode the *_cat columns. Returns the new table and its column names."""
    df = pd.DataFrame(X, columns=feats)
    cats = [c for c in feats if c.endswith("_cat")]
    oh = pd.get_dummies(df.astype({c: "int64" for c in cats}), columns=cats, dtype=np.float32)
    return oh, list(oh.columns)


def greedy_bundles(nonzero):
    """
    Greedy EFB (LightGBM paper). Conflict graph: an edge joins two features that are
    non-zero in the same row. Visit features from most to least used and put each one in
    the first bundle it has no conflict with; otherwise open a new bundle.
    """
    order = np.argsort(-nonzero.sum(axis=0))
    bundles, masks = [], []
    for j in order:
        col = nonzero[:, j]
        for b, mask in enumerate(masks):
            if not (mask & col).any():
                bundles[b].append(int(j)); masks[b] = mask | col
                break
        else:
            bundles.append([int(j)]); masks.append(col.copy())
    return bundles


class EFB:
    """
    Exclusive Feature Bundling. For a bundle of 0/1 columns c1..ck the bundled value is
    0 if all are 0, else the position (1..k) of the column that is 1 - nothing is lost.
    Bundles are found once on the training data, before training starts.
    """

    def __init__(self, max_bundle=254):
        self.max_bundle = max_bundle            # bundle values must fit in 256 bins

    def fit(self, oh_df):
        cols = list(oh_df.columns)
        nz = (oh_df.to_numpy() != 0)
        binary = [j for j in range(len(cols)) if set(np.unique(oh_df.iloc[:, j])) <= {0.0, 1.0}
                  and nz[:, j].mean() < 0.5]
        self.dense = [j for j in range(len(cols)) if j not in set(binary)]
        self.bundles = []
        for b in greedy_bundles(nz[:, binary]):
            cols_b = [binary[i] for i in b]
            for k in range(0, len(cols_b), self.max_bundle):     # split very large bundles
                self.bundles.append(cols_b[k:k + self.max_bundle])
        self.n_in, self.n_out = len(cols), len(self.dense) + len(self.bundles)
        return self

    def transform(self, oh_df):
        A = oh_df.to_numpy(dtype=np.float32)
        out = np.empty((len(A), self.n_out), dtype=np.float32)
        out[:, :len(self.dense)] = A[:, self.dense]
        for k, b in enumerate(self.bundles):
            block = A[:, b]
            has = block.max(axis=1) > 0
            out[:, len(self.dense) + k] = np.where(has, block.argmax(axis=1) + 1, 0)
        return out
