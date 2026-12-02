"""
TASK 2  -  Architecture of a Distributed Boosting Round

Runs ONE boosting round on P simulated workers (rows partitioned) and prints,
for every stage in the brief:
  - data held by each worker and its local computation
  - information exchanged between workers
  - communication / synchronisation points
  - role of the driver

Stages: gradients & Hessians -> map features to bins -> local histograms
        -> AllReduce -> best split -> grow tree level by level -> update predictions
"""
import numpy as np
import config
from data_utils import load_dataset, features_and_target, sample_rows
from gbdt_core import compute_gradients, build_local_histograms, find_best_split
from distributed_gbdt import SimulatedCluster

df, source = load_dataset()
X, y, names = features_and_target(df)
X, y = sample_rows(X, y, 100_000)          # sample keeps the demo quick
P, B = config.NUM_WORKERS, config.NUM_BINS
print(f"Data: {source} | rows: {len(y):,} | features: {X.shape[1]} | workers P = {P}\n")

cluster = SimulatedCluster(X, y, num_workers=P)

print("[Driver] builds global bin edges ONCE from the workers' weighted quantile sketches")
cluster.build_bin_edges()
print(f"   exchanged: one small summary per feature per worker (~{4*B} points), edges broadcast back\n")

print("STAGE 1  Gradients and Hessians      | local only | no communication")
gs, hs = [], []
for w in cluster.workers:
    g, h = compute_gradients(w.y, w.F)
    gs.append(g); hs.append(h)
    print(f"   worker {w.id}: holds {len(w.y):,} rows + labels + predictions F; "
          f"computed g (mean {g.mean():+.3f}) and h (mean {h.mean():.3f})")

print("\nSTAGE 2  Map features to bins       | local only | no communication")
for w in cluster.workers:
    print(f"   worker {w.id}: binned matrix {w.Xb.shape} uint8 = {w.Xb.nbytes/1e6:.2f} MB "
          f"(raw float32 would be {4*w.X_raw.size/1e6:.2f} MB)")

print("\nSTAGE 3  Local histograms (root)    | local only")
local = []
for w, g, h in zip(cluster.workers, gs, hs):
    G, H = build_local_histograms(w.Xb, g, h, np.zeros(len(w.y), dtype=np.int64), [0], B)
    local.append(np.stack([G, H]))
    print(f"   worker {w.id}: G and H for {X.shape[1]} features x {B} bins = {local[-1].nbytes/1024:.0f} KB")

print("\nSTAGE 4  AllReduce                  | EXCHANGE + SYNC POINT (once per tree level)")
glob = sum(local)
print(f"   each worker sends/receives about 2(P-1)/P x {local[0].nbytes/1024:.0f} KB; "
      "afterwards every worker holds the same global histogram")

print("\nSTAGE 5  Best split                 | local, identical on every worker")
gain, feat, b = find_best_split(glob[0][0], glob[1][0], config.LAMBDA_L2, config.GAMMA,
                                config.MIN_CHILD_HESSIAN)
print(f"   root split: {names[feat]}  (left if bin <= {b}), gain {gain:.2f}  - no extra message needed")

print("\nSTAGE 6  Grow the tree level by level (stages 3-5 repeated per level)")
full = SimulatedCluster(X, y, num_workers=P)
full.fit(num_rounds=1, verbose=True)
print(f"   AllReduce calls this round: {full.num_allreduce_calls} "
      f"(one per level + one tiny call for leaf sums)")

print("\nSTAGE 7  Update predictions          | local, then END-OF-ROUND barrier")
for w in full.workers:
    print(f"   worker {w.id}: F updated for its {len(w.y):,} rows (mean F = {w.F.mean():+.4f})")
print("\n[Driver] stores the tree, checks early stopping, starts round t+1 "
      "(cannot start earlier: needs the new F).")
print(f"Modelled communication time for this round: {full.timers['allreduce_model']*1e3:.1f} ms")
