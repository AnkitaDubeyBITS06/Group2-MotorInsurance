"""
TASK 5  -  Design Options Comparison

Compares the five designs in the brief on: memory, communication volume,
synchronisation frequency and predictive accuracy, using our data.
  1. Exact greedy split finding            (estimated - needs a global sort)
  2. Histogram, uniform bins               (trained + measured)
  3. Histogram, weighted-quantile bins     (trained + measured)
  4. Histogram + Exclusive Feature Bundling (bundles computed on the one-hot data)
  5. Histogram + ReduceScatter             (same model as 3, communication modelled)
"""
import numpy as np
from sklearn.metrics import roc_auc_score
import config
from data_utils import load_dataset, features_and_target, stratified_split, sample_rows
from distributed_gbdt import SimulatedCluster
from efb import one_hot, greedy_bundles

N_ROWS, ROUNDS, BINS_FOR_ACCURACY = 100_000, 20, 32   # small B makes binning choices visible
df, source = load_dataset()
X, y, names = features_and_target(df)
n, d = X.shape
P, B, S = config.NUM_WORKERS, config.NUM_BINS, config.BYTES_PER_STAT
alpha, beta = config.ALPHA_SECONDS, config.BETA_SECONDS_PER_BYTE
print(f"Data: {source} | n = {n:,} | d = {d} | P = {P}\n")

# ---- accuracy of uniform vs weighted-quantile bins (same everything else)
Xs, ys = sample_rows(X, y, N_ROWS)
X_tr, X_te, y_tr, y_te = stratified_split(Xs, ys)
gini = {}
for binning in ["uniform", "quantile"]:
    m = SimulatedCluster(X_tr, y_tr, P, num_bins=BINS_FOR_ACCURACY, binning=binning).fit(ROUNDS)
    gini[binning] = 2 * roc_auc_score(y_te, m.predict_raw(X_te)) - 1
    print(f"trained {binning:<8} bins (B={BINS_FOR_ACCURACY}, {ROUNDS} rounds): test Gini {gini[binning]:.4f}")

# ---- EFB on the one-hot version of the data
feat_df = df.drop(columns=[config.ID_COL, config.TARGET_COL])
cats = [c for c in feat_df.columns if c.endswith("_cat")]
oh = one_hot(feat_df.sample(min(20_000, n), random_state=config.RANDOM_SEED), cats)
sparse_cols = [c for c in oh.columns if (oh[c] != 0).mean() < 0.5]      # mostly-zero columns
dense_cols = [c for c in oh.columns if c not in sparse_cols]
bundles = greedy_bundles((oh[sparse_cols] != 0).to_numpy())
d_oh, d_efb = oh.shape[1], len(dense_cols) + len(bundles)
print("\nEFB: conflict graph = edge between features non-zero in the same row; "
      "features with no edge between them share a bundle")
print(f"EFB: one-hot data has {d_oh} columns ({len(sparse_cols)} sparse) "
      f"-> {len(bundles)} conflict-free bundles -> {d_efb} columns ({d_oh/d_efb:.1f}x fewer)")

# ---- per-tree communication, ring AllReduce batched per level
def ring(m): return 2 * (P - 1) * alpha + 2 * (P - 1) / P * m * beta
def rs(m): return (P - 1) * alpha + (P - 1) / P * m * beta + (P - 1) * alpha
levels = [2 ** l for l in range(config.MAX_DEPTH)]
def comm(cols, f=ring): return sum(f(k * cols * B * 2 * S) for k in levels) * 1e3
def hist_mem(cols, share=1.0): return 2 * levels[-1] * cols * B * 2 * S * share / 1e6
rows = n / P

table = [
    ("1 Exact greedy", f"{(4*rows*d*3)/1e6:.0f} MB (raw + sorted index)",
     "O(n) per node (global sort)", "per node + per threshold", "reference", "small data, 1 machine"),
    ("2 Hist, uniform", f"{(rows*d)/1e6:.1f} MB + {hist_mem(d):.1f} MB hist", f"{comm(d):.1f} ms/tree",
     "1 per level", f"Gini {gini['uniform']:.4f}", "evenly spread features"),
    ("3 Hist, w-quantile", f"{(rows*d)/1e6:.1f} MB + {hist_mem(d):.1f} MB hist", f"{comm(d):.1f} ms/tree",
     "1 per level + 1 sketch", f"Gini {gini['quantile']:.4f}", "skewed real data (default)"),
    ("4 Hist + EFB (one-hot)", f"hist {hist_mem(d_oh):.1f} -> {hist_mem(d_efb):.1f} MB",
     f"{comm(d_oh):.1f} -> {comm(d_efb):.1f} ms/tree", "1 per level + bundling",
     "same if no conflicts", "sparse / one-hot data"),
    ("5 Hist + ReduceScatter", f"hist {hist_mem(d, 1/P):.1f} MB (1/P)", f"{comm(d, rs):.1f} ms/tree",
     "1 per level + tiny gather", "same as 3", "many features or workers"),
]
widths = [24, 30, 30, 27, 22]
header = ["Design", "Memory / worker", "Communication", "Sync", "Accuracy", "Use case"]
print("\n" + "".join(h.ljust(w) for h, w in zip(header, widths)) + header[-1])
for row in table:
    print("".join(c.ljust(w) for c, w in zip(row, widths)) + row[-1])
print("\nChoice for our data: weighted-quantile bins + EFB (one-hot categoricals) + ReduceScatter.")
