"""
a2/data.py - the same data and preprocessing as Assignment 1, plus EFB.

* Porto Seguro train.csv, 595,212 rows; the 20 ps_calc_* columns are dropped (37 features)
* stratified 80/20 train/test split, seed 42
* optional one-hot encoding of the 14 categorical columns (207 columns), and
  Exclusive Feature Bundling (EFB) to pack the mutually exclusive one-hot columns back
  into a few bundled columns (Assignment 1, Section 5; Session 3)
"""
import numpy as np
import pandas as pd

import config
from data_utils import load_dataset, stratified_split
from efb import greedy_bundles


def load_split():
    """Returns X_train, X_test, y_train, y_test (float32 / float64), feature names, source."""
    df, source = load_dataset()
    feats = [c for c in df.columns if c not in (config.ID_COL, config.TARGET_COL)]
    X = df[feats].to_numpy(dtype=np.float32)
    y = df[config.TARGET_COL].to_numpy(dtype=np.float64)
    X_tr, X_te, y_tr, y_te = stratified_split(X, y)
    return X_tr, X_te, y_tr, y_te, feats, source


def one_hot(X, feats):
    """One-hot encode the *_cat columns. Returns the new matrix and its column names."""
    df = pd.DataFrame(X, columns=feats)
    cats = [c for c in feats if c.endswith("_cat")]
    oh = pd.get_dummies(df.astype({c: "int64" for c in cats}), columns=cats, dtype=np.float32)
    return oh, list(oh.columns)


class EFB:
    """
    Exclusive Feature Bundling. Columns that are never non-zero in the same row
    (no edge between them in the conflict graph) are packed into one bundle.
    For a bundle of 0/1 columns c1..ck the bundled value is 0 if all are 0, else the
    position (1..k) of the column that is 1 - nothing is lost.
    Bundles are found once on the training data (like LightGBM does before training).
    """

    def __init__(self, max_bundle=254):
        self.max_bundle = max_bundle            # bundle values must fit in 256 bins

    def fit(self, oh_df):
        cols = list(oh_df.columns)
        nz = (oh_df.to_numpy() != 0)
        binary = [j for j in range(len(cols)) if set(np.unique(oh_df.iloc[:, j])) <= {0.0, 1.0}
                  and nz[:, j].mean() < 0.5]
        self.dense = [j for j in range(len(cols)) if j not in set(binary)]
        raw = greedy_bundles(nz[:, binary])
        self.bundles = []
        for b in raw:                            # split very large bundles
            cols_b = [binary[i] for i in b]
            for k in range(0, len(cols_b), self.max_bundle):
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
