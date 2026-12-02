"""
gbdt_core.py  -  the building blocks of histogram-based Gradient Boosting.

Every function here matches one box in our architecture diagram (Section 2):

    (1) compute_gradients()       -> gradients g and Hessians h
    (0) weighted_quantile_summary / merge_summaries_to_bin_edges
                                  -> bin edges (done ONCE, before round 1)
    (2) map_to_bins()             -> replace values by bin numbers 0..B-1
    (3) build_local_histograms()  -> per-bin sums of g and h on ONE worker
    (4) allreduce_sum()           -> add the workers' histograms together
    (5) find_best_split()         -> score every bin boundary, keep the best
    (6) leaf_weight()             -> value stored in a leaf

Only numpy is used, so you can read every line.
"""
import numpy as np


# ------------------------------------------------------------------
# (1) Gradients and Hessians for binary log-loss
# ------------------------------------------------------------------
def sigmoid(z):
    """Turn a raw score into a probability between 0 and 1."""
    return 1.0 / (1.0 + np.exp(-z))


def compute_gradients(y, raw_score):
    """
    Log-loss gradients.
        p = sigmoid(F)          predicted claim probability
        g = p - y               first derivative  (how wrong we are, and in which direction)
        h = p * (1 - p)         second derivative (how confident we are; small when p is near 0 or 1)
    Each row only needs ITS OWN y and F -> fully local, no communication.
    """
    p = sigmoid(raw_score)
    g = p - y
    h = p * (1.0 - p)
    return g, h


# ------------------------------------------------------------------
# (0) Weighted quantile sketch (simplified, easy-to-read version)
# ------------------------------------------------------------------
def weighted_quantile_summary(values, weights, num_points):
    """
    A worker summarises ONE feature with at most `num_points` (value, weight) pairs.

    Idea: sort the values, walk along them adding up the Hessian weights,
    and keep a point every time we have collected 1/num_points of the total weight.
    Each kept point carries the weight of the rows it represents.

    Why weights = Hessians?  Each boosting round is a weighted least-squares
    problem with weight h_i, so rows with large h matter more and deserve
    finer bins.

    (Real XGBoost uses a mergeable 'GK sketch' with error guarantees.
     This simple version shows the same idea.)
    """
    order = np.argsort(values, kind="stable")
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w)
    total = cum[-1]
    # target cumulative weights: total/num_points, 2*total/num_points, ...
    targets = np.linspace(0, total, num_points + 1)[1:]
    idx = np.searchsorted(cum, targets, side="left")
    idx = np.clip(idx, 0, len(v) - 1)
    idx = np.unique(idx)
    summary_values = v[idx]
    # weight carried by each kept point = weight collected since the previous point
    cum_at = cum[idx]
    summary_weights = np.diff(np.concatenate(([0.0], cum_at)))
    return summary_values, summary_weights


def merge_summaries_to_bin_edges(summaries, num_bins):
    """
    The DRIVER merges the workers' small summaries into global bin edges.

    summaries: list of (values, weights), one pair per worker.
    We pool all the points, sort them, and cut where the cumulative weight
    reaches 1/B, 2/B, ... of the total.  Only these small summaries crossed
    the network, never the raw data.
    """
    vals = np.concatenate([s[0] for s in summaries])
    wts = np.concatenate([s[1] for s in summaries])
    order = np.argsort(vals, kind="stable")
    vals, wts = vals[order], wts[order]
    cum = np.cumsum(wts)
    targets = np.linspace(0, cum[-1], num_bins + 1)[1:-1]   # B-1 inner cut points
    idx = np.clip(np.searchsorted(cum, targets), 0, len(vals) - 1)
    edges = np.unique(vals[idx])            # duplicates removed (e.g. binary features)
    return edges


def uniform_bin_edges(values, num_bins):
    """Baseline: equally spaced edges between min and max (ignores the data's shape)."""
    lo, hi = np.min(values), np.max(values)
    if lo == hi:
        return np.array([lo])
    return np.unique(np.linspace(lo, hi, num_bins + 1)[1:-1])


# ------------------------------------------------------------------
# (2) Map raw values to bin numbers
# ------------------------------------------------------------------
def map_to_bins(X, all_edges):
    """
    Replace every value by the number of the bin it falls in.
    Result is uint8 (1 byte per value) when B <= 256 -> 4x smaller than float32.
    Done once; reused in every boosting round.
    """
    n, d = X.shape
    Xb = np.empty((n, d), dtype=np.uint8)
    for j in range(d):
        Xb[:, j] = np.searchsorted(all_edges[j], X[:, j], side="right")
    return Xb


# ------------------------------------------------------------------
# (3) Local histograms on one worker
# ------------------------------------------------------------------
def build_local_histograms(Xb, g, h, node_of_row, active_nodes, num_bins):
    """
    For every (node, feature, bin) add up g and h of THIS worker's rows.

    Returns two arrays of shape (num_active_nodes, d, B):
        G[k, j, b] = sum of g over rows in node k whose feature j is in bin b
        H[k, j, b] = same for h

    Work is O(rows_on_this_worker * d)  -> this is the expensive stage.
    """
    n, d = Xb.shape
    L = len(active_nodes)
    G = np.zeros((L, d, num_bins))
    H = np.zeros((L, d, num_bins))
    position = {node: k for k, node in enumerate(active_nodes)}
    for node, k in position.items():
        rows = np.where(node_of_row == node)[0]
        if rows.size == 0:
            continue
        g_r, h_r = g[rows], h[rows]
        for j in range(d):
            bins = Xb[rows, j]
            G[k, j] = np.bincount(bins, weights=g_r, minlength=num_bins)[:num_bins]
            H[k, j] = np.bincount(bins, weights=h_r, minlength=num_bins)[:num_bins]
    return G, H


# ------------------------------------------------------------------
# (4) AllReduce = element-wise SUM across workers
# ------------------------------------------------------------------
def allreduce_sum(list_of_arrays):
    """
    Simulated AllReduce: every worker ends up with the SAME global array.

    This works because G and H are DISTRIBUTIVE aggregates (Session 3):
    a sum of sums is the total sum, in any order.  That is the
    'decomposability test' passing.
    """
    total = np.zeros_like(list_of_arrays[0])
    for arr in list_of_arrays:
        total += arr
    return total


# ------------------------------------------------------------------
# (5) Split finding from the GLOBAL histograms
# ------------------------------------------------------------------
def leaf_weight(G, H, lam):
    """Best value for a leaf:  w = -G / (H + lambda)."""
    return -G / (H + lam)


def find_best_split(G_hist, H_hist, lam, gamma, min_child_h):
    """
    G_hist, H_hist: shape (d, B) for ONE node.
    Scan bins left to right with running totals; every bin boundary is a
    candidate split.  Gain formula (XGBoost):

      gain = 1/2 * [ GL^2/(HL+lam) + GR^2/(HR+lam) - G^2/(H+lam) ] - gamma

    NOTE: gain is NOT decomposable (it squares the sums), so it must be
    computed AFTER the AllReduce, never summed across workers.

    Returns (best_gain, feature, bin) ; bin means "go left if bin <= this".
    """
    G_tot = G_hist[0].sum()
    H_tot = H_hist[0].sum()
    GL = np.cumsum(G_hist, axis=1)[:, :-1]        # left side if we cut after bin b
    HL = np.cumsum(H_hist, axis=1)[:, :-1]
    GR = G_tot - GL
    HR = H_tot - HL
    parent = G_tot ** 2 / (H_tot + lam)
    gain = 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - parent) - gamma
    gain[(HL < min_child_h) | (HR < min_child_h)] = -np.inf   # child too small
    # Two candidates can have mathematically EQUAL gain (e.g. they split the rows the
    # same way). Summing in a different order (P=1 vs P=4) changes the last digits,
    # which could flip the winner. Rounding makes every worker count pick the same one.
    gain = np.round(gain, 8)
    j, b = np.unravel_index(np.argmax(gain), gain.shape)
    return gain[j, b], int(j), int(b)
