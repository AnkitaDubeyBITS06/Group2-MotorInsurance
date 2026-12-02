"""
TASK 3  -  Parallelism Classification and Synchronisation

Shows, with real numbers:
  0. Parallelism classification (Session 3: classify by dependency)
  A. Decomposability test: sum of local G,H histograms == single-machine histogram
  B. The split gain is NOT decomposable (adding per-worker gains is wrong)
  C. Synchronisation points per tree and per training run
  D. Effect of synchronisation on speed-up and parallel efficiency (Amdahl)
"""
import numpy as np
import config
from data_utils import load_dataset, features_and_target, sample_rows
from gbdt_core import compute_gradients, build_local_histograms, find_best_split
from distributed_gbdt import SimulatedCluster

df, source = load_dataset()
X, y, names = features_and_target(df)
X, y = sample_rows(X, y, 100_000)
P, B, lam = config.NUM_WORKERS, config.NUM_BINS, config.LAMBDA_L2
print(f"Data: {source} | rows: {len(y):,} | P = {P}\n")

cluster = SimulatedCluster(X, y, num_workers=P)
cluster.build_bin_edges()
root = lambda n: np.zeros(n, dtype=np.int64)
local, g_all, h_all = [], [], []
for w in cluster.workers:
    g, h = compute_gradients(w.y, w.F)
    G, H = build_local_histograms(w.Xb, g, h, root(len(g)), [0], B)
    local.append((G[0], H[0])); g_all.append(g); h_all.append(h)

# ---- 0. classification
print("0. WHY ROUNDS ARE SEQUENTIAL BUT WORK INSIDE A ROUND IS PARALLEL")
print("   Between rounds -> one after another ('inherently sequential' in Session 3).")
print("     Each new tree fixes the mistakes of the trees before it, so tree 10 must")
print("     wait for tree 9. More workers cannot reduce the number of rounds.")
print("   Inside a round -> in parallel ('data-parallel with synchronisation').")
print("     Each worker works on its own rows at the same time, then the workers")
print("     add up their results (AllReduce) and all make the same decision.\n")

# ---- A. decomposability of G and H
G_sum = sum(l[0] for l in local); H_sum = sum(l[1] for l in local)
Xb_all = np.concatenate([w.Xb for w in cluster.workers])
G1, H1 = build_local_histograms(Xb_all, np.concatenate(g_all), np.concatenate(h_all),
                                root(len(Xb_all)), [0], B)
print("A. DECOMPOSABILITY TEST for per-bin G and H")
print(f"   sum over {P} workers == one machine with all rows ?  "
      f"{np.allclose(G_sum, G1[0]) and np.allclose(H_sum, H1[0])}")
print("   -> G and H are DISTRIBUTIVE aggregates (sums): they pass the test.")
print("   (Algebraic aggregates such as a mean also pass via sum + count; HOLISTIC ones such as")
print("    exact quantiles do not - that is why bin edges need a weighted quantile SKETCH.)\n")

# ---- B. gain is not decomposable
gain, f, b = find_best_split(G_sum, H_sum, lam, config.GAMMA, config.MIN_CHILD_HESSIAN)


def gain_of(Gh, Hh):
    GL, HL = Gh[f, :b + 1].sum(), Hh[f, :b + 1].sum()
    Gt, Ht = Gh[f].sum(), Hh[f].sum()
    return 0.5 * (GL**2/(HL+lam) + (Gt-GL)**2/(Ht-HL+lam) - Gt**2/(Ht+lam))


print("B. Split gain for the best root split")
print(f"   from the AllReduced histogram      : {gain:.3f}  (correct)")
print(f"   per-worker gains added together    : {sum(gain_of(*l) for l in local):.3f}  (wrong)")
print("   -> gain squares the sums, so it must be computed AFTER aggregation.\n")

# ---- C. synchronisation points
rounds = 500
print("C. WHERE WORKERS MUST WAIT FOR EACH OTHER (synchronisation points)")
print("   1. Bin edges - once per job")
print("      why: everyone must use the same bins, or their histograms cannot be added")
print(f"   2. Histogram AllReduce - once per tree level ({config.MAX_DEPTH} per tree)")
print("      why: a split is only correct if it is chosen from ALL workers' data, and")
print("      every worker must apply the same split before the next level can start")
print("   3. End of round - once per tree")
print("      why: the next tree needs everyone's updated predictions to work out new gradients")
print(f"   for {rounds} rounds: {rounds*config.MAX_DEPTH:,} AllReduce barriers + {rounds} round barriers\n")

# ---- D. effect on execution time: measured local work, modelled communication
print("D. HOW WAITING AFFECTS SPEED (6 rounds; local time = slowest worker)")
print("   speed-up = time with 1 worker / time with P workers;  efficiency = speed-up / P")
base = None
speedups = {}
for p in [1, 2, 4, 8]:
    c = SimulatedCluster(X, y, num_workers=p).fit(6)
    t = c.timers
    compute = sum(v for k, v in t.items() if k != "allreduce_model")
    total = compute + t["allreduce_model"]
    base = base or total
    print(f"   P={p}: compute {compute:6.3f} s + communication {t['allreduce_model']:6.3f} s "
          f"-> speed-up {base/total:4.2f}x, efficiency {base/total/p:5.1%}")
    speedups[p] = base / total

# Amdahl's law: S(P) = 1 / (s + (1 - s)/P).  Solve for the serial fraction s
# that explains each measured speed-up, and the ceiling 1/s it implies.
print("\n   AMDAHL'S LAW  S(P) = 1 / (s + (1-s)/P)")
for p, sp in speedups.items():
    if p == 1:
        continue
    s_frac = (1 / sp - 1 / p) / (1 - 1 / p)
    if s_frac <= 0.005:          # timing noise can make a run look 'better than perfect'
        print(f"   P={p}: part that does not speed up is too small to measure (timing noise)")
        continue
    print(f"   P={p}: part that does not speed up s = {s_frac:5.1%} -> best possible speed-up 1/s = {1/s_frac:5.1f}x")
print("   Communication and waiting act as the part that does not speed up, and it grows")
print("   as we add workers - so each extra worker helps less (Amdahl's law, Session 3).")
