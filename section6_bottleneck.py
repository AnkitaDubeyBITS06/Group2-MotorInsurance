"""
TASK 6  -  Bottleneck Prediction and Hypotheses

Measures time per stage (gradient computation, histogram construction,
communication, split finding, ...) for P = 1, 2, 4, 8 and shows which stage
dominates.  Then lists the hypotheses for Assignment 3 and the metric for each.
Chart: outputs/time_per_stage.png
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from data_utils import load_dataset, features_and_target, sample_rows
from distributed_gbdt import SimulatedCluster

N_ROWS, ROUNDS = 100_000, 3
df, source = load_dataset()
X, y, names = features_and_target(df)
X, y = sample_rows(X, y, N_ROWS)
print(f"Data: {source} | rows: {len(y):,} | rounds: {ROUNDS}\n")

# Session 3: runtime = computation + communication + coordination (barriers).
# Local stages are computation; 'allreduce_model' is communication; every level and
# round ends with a barrier where everyone waits for the slowest worker (coordination).
stages = ["gradients", "histograms", "allreduce_model", "split_finding",
          "partition_rows", "update_predictions"]
Ps, results = [1, 2, 4, 8], {}
for p in Ps:
    results[p] = SimulatedCluster(X, y, num_workers=p).fit(ROUNDS).timers

print(f"{'P':<4}" + "".join(f"{s:>20}" for s in stages) + f"{'dominant':>16}")
for p in Ps:
    t = results[p]
    total = sum(t.values())
    print(f"{p:<4}" + "".join(f"{t[s]:>11.3f}s {t[s]/total:>6.1%}" for s in stages)
          + f"{max(t, key=t.get):>16}")

# per-round time and the sequential floor
t4 = results[4]
per_round = sum(t4.values()) / ROUNDS
print(f"\nP=4: {per_round*1e3:.0f} ms per round on {N_ROWS:,} rows -> 500 rounds = "
      f"{500*per_round:.0f} s. Rounds are sequential, so this cannot be split further.")
print("Runtime = computation + communication + coordination: adding workers removes computation")
print("but adds coordination, so it only helps while the computation removed exceeds that cost.")
print(f"Communication share of the round: P=2 {results[2]['allreduce_model']/sum(results[2].values()):.0%}, "
      f"P=4 {t4['allreduce_model']/sum(t4.values()):.0%}, "
      f"P=8 {results[8]['allreduce_model']/sum(results[8].values()):.0%}  (grows with P)")

# stacked bar chart
plt.figure(figsize=(7, 4))
bottom = np.zeros(len(Ps))
for s in stages:
    vals = np.array([results[p][s] for p in Ps])
    plt.bar([str(p) for p in Ps], vals, bottom=bottom, label=s)
    bottom += vals
plt.xlabel("workers P"); plt.ylabel(f"seconds for {ROUNDS} rounds")
plt.title("Time per stage (local = slowest worker, comm = alpha-beta model)")
plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(config.OUTPUT_DIR, "time_per_stage.png"), dpi=150)
print("chart saved: outputs/time_per_stage.png")

print("""
EXPECTED BOTTLENECK (brief: gradients, histograms, communication or the sequential loop?)
  - Gradients: cheap (one simple formula per row).
  - Histograms: the biggest cost with few workers - every row and feature, at every level.
  - Communication: grows in share as workers are added, because it does not shrink with P.
  - Sequential loop: rounds run one after another, so their number sets a minimum time.

HYPOTHESES FOR ASSIGNMENT 3 (same as the report)
H1  Efficiency stays at or above 75% up to 4 workers but falls below 50% with more workers.
    Measure: time per round and per stage for P = 1, 2, 4, 8.
    Why: histogram work shrinks as we add workers; communication does not.
H2  Sending one message per tree level and using ReduceScatter cuts communication time
    by at least 40%, with the same trees.
    Measure: communication time per tree for: one call per node, one call per level, ReduceScatter.
    Why: per-node messages are slowed by start-up cost; ReduceScatter sends half the data.
H3  EFB on the one-hot data cuts histogram time by at least 50%, and Gini changes by less than 0.005.
    Measure: training with and without EFB, same seed and rounds.
    Why: one-hot columns from the same category never overlap, so bundling loses nothing.
""")
