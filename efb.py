"""
efb.py  -  Exclusive Feature Bundling (greedy version from the LightGBM paper).

Conflict graph (Session 3): each feature is a node; an edge joins two features
that are non-zero in the same row (a CONFLICT).
Features that never conflict can share one column ("bundle") without losing
information, e.g. the one-hot columns of the same categorical variable.
"""
import numpy as np
import pandas as pd


def one_hot(df_features, cat_cols):
    """One-hot encode the categorical columns (this is what creates sparsity)."""
    return pd.get_dummies(df_features, columns=cat_cols, dtype=np.uint8)


def greedy_bundles(nonzero, max_conflict_rows=0):
    """
    nonzero: boolean matrix (rows x features), True where the value is not 0.
    Same as colouring the conflict graph so that no bundle contains an edge.
    Visit features from most to least used; put each into the first bundle it
    conflicts with in at most `max_conflict_rows` rows, otherwise open a new bundle.
    Returns a list of bundles (each a list of feature indices).
    """
    order = np.argsort(-nonzero.sum(axis=0))
    bundles, masks = [], []
    for j in order:
        col = nonzero[:, j]
        for b, mask in enumerate(masks):
            if (mask & col).sum() <= max_conflict_rows:
                bundles[b].append(int(j)); masks[b] = mask | col
                break
        else:
            bundles.append([int(j)]); masks.append(col.copy())
    return bundles
