"""
TASK 4  -  Split Finding, Memory and Communication Analysis

A. Split finding : exact vs histogram candidates; uniform vs weighted-quantile bins;
                   per-worker sketches merged into global bin edges
B. Memory        : per-worker memory as a function of n, d, B, P (+ numbers for our data)
C. Communication : alpha-beta model for Gather, Ring AllReduce and ReduceScatter,
                   and which AllReduce regime (latency- or bandwidth-bound) applies
Chart: outputs/communication_vs_message_size.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from data_utils import load_dataset, features_and_target
from gbdt_core import (compute_gradients, weighted_quantile_summary,
                       merge_summaries_to_bin_edges, uniform_bin_edges)

df, source = load_dataset()
X, y, names = features_and_target(df)
n, d = X.shape
B, P = config.NUM_BINS, config.NUM_WORKERS
alpha, beta, S = config.ALPHA_SECONDS, config.BETA_SECONDS_PER_BYTE, config.BYTES_PER_STAT
print(f"Data: {source} | n = {n:,} | d = {d} | B = {B} | P = {P}\n")

# ------------------------------------------------------------------ A
print("A. SPLIT FINDING")
distinct = np.array([len(np.unique(X[:, j])) for j in range(d)])
print(f"   exact greedy candidates  : {int((distinct - 1).sum()):,} thresholds "
      f"(needs every feature globally sorted)")
print(f"   histogram candidates     : at most {d*(B-1):,} (fixed, independent of n)")
print("   exact quantiles are HOLISTIC (cannot be merged from small summaries) -> use a mergeable")
print("   weighted quantile sketch: each worker summarises, the driver merges.")

# a skewed continuous feature shows why weighted quantiles help
cont = [j for j in range(d) if not names[j].endswith(("_bin", "_cat"))]
j = max(cont, key=lambda k: distinct[k])
x = X[:, j]
# use Hessians from a simple model (p = claim rate everywhere is too flat), so take the
# Hessians after a quick logistic score on this feature -> uneven weights, like mid-training
score = np.log(y.mean() / (1 - y.mean())) + 0.8 * (x - x.mean()) / (x.std() + 1e-9)
_, h = compute_gradients(y, score)
for label, edges in [("uniform", uniform_bin_edges(x, 32)),
                     ("weighted quantile", merge_summaries_to_bin_edges(
                         [weighted_quantile_summary(x, h, 128)], 32))]:
    bins = np.searchsorted(edges, x, side="right")
    mass = np.bincount(bins, weights=h, minlength=len(edges) + 1)
    used = (mass > 0).sum()
    print(f"   {label:<18} 32 bins on '{names[j]}': bins used {used:2d}, "
          f"largest bin holds {mass.max()/mass.sum():5.1%} of the Hessian mass")

# per-worker sketches merged vs one machine
parts = np.array_split(np.random.default_rng(config.RANDOM_SEED).permutation(n), P)
merged = merge_summaries_to_bin_edges(
    [weighted_quantile_summary(x[p], h[p], 4 * B) for p in parts], B)
single = merge_summaries_to_bin_edges([weighted_quantile_summary(x, h, 4 * B)], B)
k = min(len(merged), len(single))
rank_err = np.abs(np.searchsorted(np.sort(x), merged[:k]) -
                  np.searchsorted(np.sort(x), single[:k])).max() / n
print(f"   bin edges from merging {P} workers' summaries are within {rank_err:.2%} of the rows")
print("   of the edges one machine would get from all the data (a small, safe error)")
print("   we propose candidates ONCE before training; they could also be re-proposed per tree or")
print("   after every split (more accurate, but one extra synchronisation each time)\n")

# ------------------------------------------------------------------ B
print("B. MEMORY ANALYSIS - memory needed on each worker (formula, then our numbers)")
rows = n / P
L = 2 ** (config.MAX_DEPTH - 1)              # nodes split at the deepest level
items = [
    ("raw data float32      4*(n/P)*d", 4 * rows * d),
    ("binned data uint8     1*(n/P)*d", rows * d),
    ("g and h float32       8*(n/P)", 8 * rows),
    ("F, label, node index  9*(n/P)", 9 * rows),
    ("histogram, one node   d*B*2*S", d * B * 2 * S),
    (f"histograms, level of {L} nodes", L * d * B * 2 * S),
    ("histogram pool (2 levels)", 2 * L * d * B * 2 * S),
]
for label, v in items:
    unit, div = ("KB", 1024) if v < 1e6 else ("MB", 1e6)
    print(f"   {label:<34} {v/div:9.1f} {unit}")
peak = rows * d + 17 * rows + 2 * L * d * B * 2 * S
print(f"   peak per worker (binned + stats + histogram pool) = {peak/1e6:.1f} MB "
      f"vs raw data alone {4*rows*d/1e6:.1f} MB")
print("   note: histograms do NOT shrink with P - every worker holds the full global histogram\n")

# ------------------------------------------------------------------ C
print("C. COMMUNICATION ANALYSIS - time to send a message = alpha + bytes x beta")
print(f"   assumptions: alpha = {alpha*1e6:.0f} us (start-up cost per message), "
      f"beta = {beta*1e9:.1f} ns per byte (10 Gbit/s network), P = {P}")
M = d * B * 2 * S


def gather(m, p): return (p - 1) * (alpha + m * beta)
def ring(m, p): return 2 * (p - 1) * alpha + 2 * (p - 1) / p * m * beta
def reduce_scatter(m, p): return (p - 1) * alpha + (p - 1) / p * m * beta + (p - 1) * alpha


print(f"   message per node M = d*B*2*{S} = {M:,} bytes")
print(f"   {'scheme':<16}{'one node':>12}{'per tree, per node':>22}{'per tree, per level':>22}")
nodes_per_level = [2 ** l for l in range(config.MAX_DEPTH)]
for name, f in [("Gather", gather), ("Ring AllReduce", ring), ("ReduceScatter", reduce_scatter)]:
    per_node = sum(k * f(M, P) for k in nodes_per_level)
    per_level = sum(f(k * M, P) for k in nodes_per_level)
    print(f"   {name:<16}{f(M,P)*1e6:>9.0f} us{per_node*1e3:>19.1f} ms{per_level*1e3:>19.1f} ms")
print("   ignoring alpha, ring AllReduce = 2(P-1)/P x M x beta, i.e. Session 5's T = 2(N-1)/N x S/B")
cross = P * alpha / beta
print("\n   WHICH ALLREDUCE REGIME? small messages are slowed mostly by start-up cost (latency-bound),")
print("   big messages mostly by their size (bandwidth-bound).")
print(f"   switch-over size M* = P*alpha/beta = {cross/1024:.0f} KB")
print(f"   one node ({M/1024:.0f} KB) is {'LATENCY' if M < cross else 'BANDWIDTH'}-bound; "
      f"a full deep level ({L*M/1e6:.1f} MB) is BANDWIDTH-bound")

sizes = np.logspace(3, 8, 60)
plt.figure(figsize=(7, 4))
for name, f in [("Gather", gather), ("Ring AllReduce", ring), ("ReduceScatter", reduce_scatter)]:
    plt.loglog(sizes, [f(m, P) * 1e3 for m in sizes], label=name)
plt.axvline(cross, ls="--", c="grey"); plt.text(cross * 1.1, 0.05, "M* (regime change)")
plt.axvline(M, ls=":", c="red"); plt.text(M * 1.1, 0.02, "one node histogram", color="red")
plt.xlabel("message size (bytes)"); plt.ylabel("time (ms)")
plt.title(f"alpha-beta model, P = {P}"); plt.legend(); plt.grid(alpha=0.3, which="both")
plt.tight_layout(); plt.savefig(os.path.join(config.OUTPUT_DIR, "communication_vs_message_size.png"), dpi=150)
print("\n   chart saved: outputs/communication_vs_message_size.png")
