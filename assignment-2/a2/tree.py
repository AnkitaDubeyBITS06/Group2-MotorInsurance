"""
a2/tree.py - the training engine shared by the baseline and the distributed workers.

The same function, train_rounds(), runs:
  * in ONE process with LocalComm        -> single-machine baseline (Task 1)
  * in EACH of P worker processes with RingComm / StarComm -> distributed (Task 2)
Only the communication object differs, so if the distributed logic is right, both
must build the same trees (Task 5).

Per boosting round (Assignment 1, Figure 1):
  1 gradients g, h for my rows            (local)
  2 rows are already binned (uint8)       (done once before round 1)
  3 local histograms for the nodes of this level
  4 AllReduce / ReduceScatter              (communication, once per level)
  5 best split from the global totals
  6 move my rows to the left/right child
  7 update my predictions
Efficiency techniques (Task 3), all switchable for comparison:
  * uint8 bins            - 1 byte per value instead of 4 (memory)
  * histogram subtraction - build and send only the SMALLER child; larger child =
                            parent - smaller (about half the computation and communication)
  * batch per level       - one message per tree level instead of one per node
  * reduce_scatter        - each worker receives only its own feature slice (~half the bytes)
  * compress (optional)   - send histograms as 32-bit floats: half the bytes
"""
import time
import tracemalloc
import numpy as np

from a2.settings import NUM_BINS

NBINS = NUM_BINS                 # histogram width (bins 0..255 fit in uint8)


# ------------------------------------------------------------------ gradients (step 1)
def compute_gradients(y, F):
    """Log-loss: p = sigmoid(F), g = p - y, h = p(1 - p). Each row needs only its own y and F."""
    p = 1.0 / (1.0 + np.exp(-F))
    return p - y, p * (1.0 - p)


# ------------------------------------------------------------------ weighted quantile sketch
def weighted_quantile_summary(values, weights, num_points):
    """
    One worker summarises one feature with at most num_points (value, weight) pairs:
    sort the values, add up the Hessian weights, keep a point each time 1/num_points of
    the total weight is collected. Rows with larger h get finer bins.
    """
    order = np.argsort(values, kind="stable")
    v, cum = values[order], np.cumsum(weights[order])
    idx = np.unique(np.clip(np.searchsorted(cum, np.linspace(0, cum[-1], num_points + 1)[1:]),
                            0, len(v) - 1))
    return v[idx], np.diff(np.concatenate(([0.0], cum[idx])))


def merge_summaries_to_bin_edges(summaries, num_bins):
    """Pool the workers' summaries and cut where the cumulative weight reaches 1/B, 2/B, ..."""
    vals = np.concatenate([s[0] for s in summaries])
    wts = np.concatenate([s[1] for s in summaries])
    order = np.argsort(vals, kind="stable")
    vals, cum = vals[order], np.cumsum(wts[order])
    idx = np.clip(np.searchsorted(cum, np.linspace(0, cum[-1], num_bins + 1)[1:-1]), 0, len(vals) - 1)
    return np.unique(vals[idx])


# ------------------------------------------------------------------ binning (Stage 0)
def bin_edges_distributed(X_local, comm, max_bins=NBINS):
    """
    Weighted quantile sketch (Assignment 1, Section 4A). Each worker summarises its own
    rows (weights = Hessians; before round 1 every h = 0.25), the small summaries are
    exchanged, and every worker merges them the same way -> identical global edges.
    """
    h0 = np.full(X_local.shape[0], 0.25)
    summaries = [weighted_quantile_summary(X_local[:, j], h0, 4 * max_bins)
                 for j in range(X_local.shape[1])]
    all_summaries = comm.allgather_obj(summaries)
    return [merge_summaries_to_bin_edges([s[j] for s in all_summaries], max_bins)
            for j in range(X_local.shape[1])]


def apply_bins(X, edges):
    """Replace every value with its bin number (uint8: 1 byte per value)."""
    Xb = np.empty(X.shape, dtype=np.uint8)
    for j, e in enumerate(edges):
        Xb[:, j] = np.searchsorted(e, X[:, j], side="right")
    return Xb


# ------------------------------------------------------------------ histograms (step 3)
def local_histograms(Xb, g, h, node_of_row, nodes):
    """
    For each node in `nodes`: per feature and bin, the sum of g and of h over MY rows.
    Returns an array of shape (len(nodes), d, NBINS, 2)  [last axis: G, H].
    One np.bincount per feature handles all nodes at once.
    """
    L, d = len(nodes), Xb.shape[1]
    hist = np.zeros((L, d, NBINS, 2))
    if L == 0:
        return hist
    slot = np.full(node_of_row.max() + 2 if len(node_of_row) else 1, -1, dtype=np.int64)
    for k, n in enumerate(nodes):
        if n < len(slot):
            slot[n] = k
    pos = slot[node_of_row]
    rows = np.nonzero(pos >= 0)[0]
    if rows.size == 0:
        return hist
    base = pos[rows] * NBINS
    gr, hr = g[rows], h[rows]
    for j in range(d):
        idx = base + Xb[rows, j]
        hist[:, j, :, 0] = np.bincount(idx, gr, L * NBINS).reshape(L, NBINS)
        hist[:, j, :, 1] = np.bincount(idx, hr, L * NBINS).reshape(L, NBINS)
    return hist


# ------------------------------------------------------------------ split finding (step 5)
def best_split_in(hist, G_tot, H_tot, lam, gamma, min_child_h, feature_offset=0):
    """
    hist: (d_slice, NBINS, 2) global totals for one node (all features or my slice).
    Gain (XGBoost) for 'left = bins <= b':
        1/2 [ GL^2/(HL+lam) + GR^2/(HR+lam) - G^2/(H+lam) ] - gamma
    Returns (gain, feature, bin, GL, HL); gain = -inf if no valid split.
    Ties are broken by the smallest feature, then the smallest bin, so every worker
    (and every number of workers) picks the same split.
    """
    GL = np.cumsum(hist[:, :, 0], axis=1)[:, :-1]
    HL = np.cumsum(hist[:, :, 1], axis=1)[:, :-1]
    GR, HR = G_tot - GL, H_tot - HL
    gain = 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - G_tot ** 2 / (H_tot + lam)) - gamma
    gain[(HL < min_child_h) | (HR < min_child_h)] = -np.inf
    gain = np.round(gain, 8)              # equal gains must compare equal on every worker
    if gain.size == 0 or not np.isfinite(gain).any():
        return (-np.inf, -1, -1, 0.0, 0.0)
    j, b = np.unravel_index(np.argmax(gain), gain.shape)
    return (float(gain[j, b]), int(j) + feature_offset, int(b), float(GL[j, b]), float(HL[j, b]))


def pick_best(candidates):
    """Best of the workers' candidates: highest gain, then smallest feature, then bin."""
    return max(candidates, key=lambda c: (c[0], -c[1], -c[2]))


# ------------------------------------------------------------------ one tree
class Tree:
    """Arrays indexed by node id (root 0, children 2n+1 and 2n+2)."""

    def __init__(self, max_depth):
        size = 2 ** (max_depth + 1) - 1
        self.feature = np.full(size, -1, dtype=np.int64)     # -1 = leaf
        self.threshold = np.zeros(size, dtype=np.int64)     # go left if bin <= threshold
        self.value = np.zeros(size)                         # leaf weight
        self.max_depth = max_depth

    def predict_binned(self, Xb):
        node = np.zeros(len(Xb), dtype=np.int64)
        for _ in range(self.max_depth):
            f = self.feature[node]
            inner = f >= 0
            if not inner.any():
                break
            rows = np.nonzero(inner)[0]
            left = Xb[rows, f[rows]] <= self.threshold[node[rows]]
            node[rows] = np.where(left, 2 * node[rows] + 1, 2 * node[rows] + 2)
        return self.value[node]


def build_tree(Xb, g, h, comm, p, timers):
    """
    Grow one tree level by level. Every worker runs this with its own rows; the
    collectives in `comm` make all workers take identical decisions.
    p: dict of settings (max_depth, lam, gamma, min_child_h, mode, subtraction, batching)
    """
    lam, gamma, mch = p["lam"], p["gamma"], p["min_child_h"]
    tree = Tree(p["max_depth"])
    node_of_row = np.zeros(len(g), dtype=np.int64)

    # node totals (G, H): root from a tiny allreduce, children from the split statistics
    t0 = time.perf_counter()
    tot = comm.allreduce(np.array([[g.sum(), h.sum()]]).reshape(1, 1, 1, 2))
    timers["communication"] += time.perf_counter() - t0
    totals = {0: (float(tot[0, 0, 0, 0]), float(tot[0, 0, 0, 1]))}

    parent_hist = {}            # node -> global histogram (full, or my feature slice)
    to_build = [0]              # nodes whose histograms must be computed this level
    derive = []                 # (node, parent, sibling) to get by subtraction
    level_nodes = [0]

    for depth in range(p["max_depth"]):
        # ---- 3. local histograms (only for nodes we must build)
        t0 = time.perf_counter()
        local = local_histograms(Xb, g, h, node_of_row, to_build)
        timers["histograms"] += time.perf_counter() - t0

        # ---- 4. communication: one message per level, or one per node
        t0 = time.perf_counter()
        if p["batching"] == "level":
            batches = [local]
        else:
            batches = [local[k:k + 1] for k in range(len(to_build))]
        glob_parts, offset = [], 0
        if p.get("compress"):                      # quantise to 32-bit before sending
            batches = [b.astype(np.float32) for b in batches]
        for part in batches:
            if p["mode"] == "reduce_scatter":
                part_g, (f0, f1) = comm.reduce_scatter(part)
                offset = f0
            else:
                part_g = comm.allreduce(part)
            glob_parts.append(part_g)
        glob = np.concatenate(glob_parts, axis=0).astype(np.float64) if glob_parts else local
        timers["communication"] += time.perf_counter() - t0

        # ---- histogram subtraction: larger child = parent - smaller child
        t0 = time.perf_counter()
        hist_of = {n: glob[k] for k, n in enumerate(to_build)}
        for n, parent, sib in derive:
            hist_of[n] = parent_hist[parent] - hist_of[sib]
        timers["histograms"] += time.perf_counter() - t0

        # ---- 5. best split for every node of this level
        t0 = time.perf_counter()
        local_best = {n: best_split_in(hist_of[n], *totals[n], lam, gamma, mch, offset)
                      for n in level_nodes}
        if p["mode"] == "reduce_scatter":           # each worker saw only its features
            t1 = time.perf_counter()
            gathered = comm.allgather_obj(local_best)
            timers["communication"] += time.perf_counter() - t1
            best = {n: pick_best([w[n] for w in gathered]) for n in level_nodes}
        else:
            best = local_best
        timers["split_finding"] += time.perf_counter() - t0

        # ---- 6. apply the splits: move my rows, plan the next level
        t0 = time.perf_counter()
        next_nodes, to_build, derive, parent_hist = [], [], [], {}
        feat_map = {}
        for n in level_nodes:
            gain, f, b, GL, HL = best[n]
            if not (gain > 0 and np.isfinite(gain)):
                continue
            tree.feature[n], tree.threshold[n] = f, b
            G, H = totals[n]
            l, r = 2 * n + 1, 2 * n + 2
            totals[l], totals[r] = (GL, HL), (G - GL, H - HL)
            next_nodes += [l, r]
            feat_map[n] = (f, b, l, r)
            if p["subtraction"]:
                small, large = (l, r) if HL <= H - HL else (r, l)
                to_build.append(small)
                derive.append((large, n, small))
                parent_hist[n] = hist_of[n]
            else:
                to_build += [l, r]
        if feat_map:
            split_nodes = np.array(list(feat_map))
            lookup = np.full(2 ** (p["max_depth"] + 1), -1, dtype=np.int64)
            lookup[split_nodes] = np.arange(len(split_nodes))
            k = lookup[node_of_row]
            rows = np.nonzero(k >= 0)[0]
            info = np.array([feat_map[n] for n in split_nodes])      # f, b, l, r
            kr = k[rows]
            go_left = Xb[rows, info[kr, 0]] <= info[kr, 1]
            node_of_row[rows] = np.where(go_left, info[kr, 2], info[kr, 3])
        timers["partition"] += time.perf_counter() - t0
        level_nodes = next_nodes
        if not level_nodes:
            break

    # ---- leaves: every node that was not split gets  w = -G / (H + lambda)
    for n, (G, H) in totals.items():
        if tree.feature[n] < 0:
            tree.value[n] = -G / (H + lam)
    return tree, node_of_row


# ------------------------------------------------------------------ the training loop
def train_rounds(X_local, y_local, comm, p, edges=None):
    """
    Runs the whole training on one worker (or the single machine).
    Returns (trees, edges, base_score, timers, extra).
    """
    timers = {k: 0.0 for k in ["binning", "gradients", "histograms", "communication",
                               "split_finding", "partition", "update"]}
    # memory: tracemalloc records the peak memory allocated BY TRAINING in this process
    # (numpy arrays included), so the baseline and each worker are measured the same way
    started_here = not tracemalloc.is_tracing()
    if started_here:
        tracemalloc.start()
    tracemalloc.reset_peak()
    t_start = time.perf_counter()

    # Stage 0: bin edges (sketch) and binning - once per job
    t0 = time.perf_counter()
    if edges is None:
        edges = bin_edges_distributed(X_local, comm)
    Xb = apply_bins(X_local, edges)
    timers["binning"] += time.perf_counter() - t0

    # starting prediction = log-odds of the overall claim rate (needs a global sum)
    t0 = time.perf_counter()
    s = comm.allreduce(np.array([[y_local.sum(), len(y_local)]], dtype=float).reshape(1, 1, 1, 2))
    timers["communication"] += time.perf_counter() - t0
    rate = s[0, 0, 0, 0] / s[0, 0, 0, 1]
    base = float(np.log(rate / (1 - rate)))
    F = np.full(len(y_local), base)

    trees = []
    for _ in range(p["rounds"]):
        t0 = time.perf_counter()
        g, h = compute_gradients(y_local, F)                       # step 1
        timers["gradients"] += time.perf_counter() - t0
        tree, node_of_row = build_tree(Xb, g, h, comm, p, timers)  # steps 3-6
        t0 = time.perf_counter()
        F += p["eta"] * tree.value[node_of_row]                    # step 7
        tree.value *= p["eta"]
        timers["update"] += time.perf_counter() - t0
        trees.append(tree)
    peak_alloc = tracemalloc.get_traced_memory()[1]
    if started_here:
        tracemalloc.stop()
    extra = {"train_seconds": time.perf_counter() - t_start,
             "peak_train_alloc": peak_alloc,
             "binned_bytes": Xb.nbytes, "raw_bytes": X_local.nbytes, "rows": len(y_local)}
    return trees, edges, base, timers, extra


def predict_raw(trees, edges, base, X):
    Xb = apply_bins(X, edges)
    out = np.full(len(X), base)
    for t in trees:
        out += t.predict_binned(Xb)
    return out
