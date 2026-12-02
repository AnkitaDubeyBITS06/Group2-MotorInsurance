"""
TASK 1  -  Problem Statement and Dataset

What the brief asks for, and where it is printed below:
  - dataset name, version, source URL, licence ....... part 0
  - number of rows and features ...................... parts 1-2
  - class balance .................................... part 3
  - feature sparsity (missing values, one-hot) ....... parts 4-5
  - sampling method, random seed, preprocessing ...... part 7
  - justify the final dataset size ................... part 8 (learning curve)

Run: python section1_dataset.py
"""
import os
import numpy as np
import pandas as pd
import config
from data_utils import load_dataset

df, source = load_dataset()
print("=" * 60)
print("DATASET PROFILE  -", source)
print("=" * 60)

X = df.drop(columns=[config.ID_COL, config.TARGET_COL])
y = df[config.TARGET_COL]

# 0. Dataset details (copy into the report)
print("Name    : Porto Seguro's Safe Driver Prediction (train.csv)")
print("Version : Kaggle 2017 training file; downloaded via OpenML dataset 42206 (version 2),")
print("          which is the same file without the 20 ps_calc_* features")
print("Source  : https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction/data")
print("          https://www.openml.org/d/42206")
print("Licence : Kaggle competition rules - data may be used for academic research,")
print("          education and other non-commercial purposes (our assignment fits this)")
print("Goal    : predict whether a driver will make a claim next year (target = 1)\n")

# 1. Size
print(f"Rows: {len(df):,}    Features: {X.shape[1]}")

# 2. Feature types (Porto Seguro naming rule: _bin = binary, _cat = categorical)
cat_cols = [c for c in X.columns if c.endswith("_cat")]
bin_cols = [c for c in X.columns if c.endswith("_bin")]
num_cols = [c for c in X.columns if c not in cat_cols + bin_cols]
print(f"Binary: {len(bin_cols)}   Categorical: {len(cat_cols)}   Continuous/ordinal: {len(num_cols)}")

# 3. Class balance  (why we need many rounds / care with metrics)
pos = int(y.sum())
print(f"Claims (target=1): {pos:,}  = {100*pos/len(y):.2f}%   No claim: {len(y)-pos:,}")

# 4. Missing values are coded as -1
missing = (X == -1).sum()
missing = missing[missing > 0].sort_values(ascending=False)
print(f"\nColumns with missing values (-1): {len(missing)}")
print((missing / len(df) * 100).round(2).head(10).to_string(), "\n(percent of rows)")

# 5. Sparsity after one-hot encoding (why EFB is relevant)
levels = X[cat_cols].nunique()
one_hot_cols = int(levels.sum())
total_cols = X.shape[1] - len(cat_cols) + one_hot_cols
# each row has exactly ONE active column per categorical variable
nonzero_onehot = len(cat_cols)
nonzero_other = int((X[bin_cols + num_cols] != 0).to_numpy().sum(axis=1).mean())
zero_fraction = 1 - (nonzero_onehot + nonzero_other) / total_cols
print(f"\nCategorical levels in total: {one_hot_cols}  (largest: {levels.idxmax()} = {levels.max()})")
print(f"Columns after one-hot: {total_cols}")
print(f"Average fraction of zeros per row after one-hot: {zero_fraction:.1%}")
print(f"Binary columns: average share of 1s = {X[bin_cols].mean().mean():.1%}")

# 6. Memory of the raw matrix
print(f"\nRaw matrix as float32: {4*len(df)*X.shape[1]/1e6:.1f} MB "
      f"| binned uint8: {len(df)*X.shape[1]/1e6:.1f} MB")

# 7. Sampling, seed and preprocessing used in all other scripts
print("\nSampling / seed / preprocessing (see config.py and data_utils.py):")
print(f"  random seed = {config.RANDOM_SEED}; stratified {int((1-config.TEST_FRACTION)*100)}/"
      f"{int(config.TEST_FRACTION*100)} train/test split on '{config.TARGET_COL}'")
print("  rows shuffled with the seed, then split evenly across the P workers")
print("  -1 (missing) kept as its own value; no scaling needed for trees")
print("  the 20 ps_calc_* features are dropped (no signal; not in the OpenML copy)")

# 8. Justify the final dataset size: "sample rather than distribute?" (Session 3)
#    Train the same model on growing shares of the training data and watch test Gini.
#    If Gini keeps rising up to 100%, the full dataset is justified; if it flattens
#    early, a sample would be enough.
#    (scikit-learn's HistGradientBoosting is used here only because it is fast;
#     the question is about the DATA size, not the training system.)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from data_utils import features_and_target, stratified_split

Xa, ya, _ = features_and_target(df)
X_tr, X_te, y_tr, y_te = stratified_split(Xa, ya)
rng = np.random.default_rng(config.RANDOM_SEED)
print("\nLearning curve (test set fixed, training share grows):")
shares, ginis = [0.10, 0.25, 0.50, 1.00], []
for share in shares:
    idx = rng.permutation(len(y_tr))[: int(share * len(y_tr))]
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=config.MAX_DEPTH,
                                       early_stopping=False, random_state=config.RANDOM_SEED)
    m.fit(X_tr[idx], y_tr[idx])
    g = 2 * roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]) - 1
    ginis.append(g)
    print(f"  {share:>4.0%} of training rows ({len(idx):>7,}): test Gini = {g:.4f}")
gain_last = ginis[-1] - ginis[-2]
print(f"  Gini gain from 50% -> 100%: {gain_last:+.4f}  -> "
      f"{'still improving: use the full dataset' if gain_last > 0.002 else 'flattening: a sample could be enough'}")
plt.figure(figsize=(6, 3.5))
plt.plot([s * 100 for s in shares], ginis, "o-")
plt.xlabel("% of training rows used"); plt.ylabel("test Gini"); plt.title("Learning curve")
plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig(os.path.join(config.OUTPUT_DIR, "learning_curve.png"), dpi=150)
print("  chart saved: outputs/learning_curve.png")
