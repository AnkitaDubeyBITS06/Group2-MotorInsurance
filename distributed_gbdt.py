"""
distributed_gbdt.py  -  a SIMULATED distributed GBDT trainer.

"Simulated" means: the P workers run one after another inside one Python
process, but each worker only ever touches ITS OWN rows, and workers only
share data through allreduce_sum().  So the logic is exactly the logic of a
real cluster; only the network is pretend.

For the network we do not measure real time (there is no real network);
we use the alpha-beta model from the report:
        ring AllReduce time = 2(P-1)*alpha + 2(P-1)/P * M * beta
and we COUNT the bytes every worker would send.

For local stages we measure real time per worker and take the MAXIMUM,
because in a real cluster the workers run at the same time and everybody
waits for the slowest one (the straggler effect).
"""
import time
import numpy as np

import config
from gbdt_core import (compute_gradients, weighted_quantile_summary,
                       merge_summaries_to_bin_edges, uniform_bin_edges,
                       map_to_bins, build_local_histograms, allreduce_sum,
                       find_best_split, leaf_weight)


def ring_allreduce_seconds(message_bytes, P, alpha, beta):
    """alpha-beta cost of one ring AllReduce of `message_bytes` bytes."""
    if P == 1:
        return 0.0                      # one worker: nothing to send
    return 2 * (P - 1) * alpha + 2 * (P - 1) / P * message_bytes * beta


class Worker:
    """One worker = one shard of rows + its local state."""

    def __init__(self, worker_id, X_raw, y):
        self.id = worker_id
        self.X_raw = X_raw              # this worker's rows only
        self.y = y
        self.Xb = None                  # binned rows (uint8), filled later
        self.F = np.zeros(len(y))       # current raw prediction for each row
        self.node_of_row = None         # which tree node each row is in


class SimulatedCluster:
    def __init__(self, X, y, num_workers, num_bins=config.NUM_BINS,
                 binning="quantile", seed=config.RANDOM_SEED):
        self.P = num_workers
        self.B = num_bins
        self.d = X.shape[1]
        self.binning = binning
        # ---- row partitioning: shuffle once, then cut into P equal pieces
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(y))
        shards = np.array_split(order, num_workers)
        self.workers = [Worker(p, X[idx], y[idx]) for p, idx in enumerate(shards)]
        # ---- bookkeeping for the report
        self.timers = {k: 0.0 for k in ["gradients", "histograms", "allreduce_model",
                                         "split_finding", "partition_rows", "update_predictions"]}
        self.bytes_sent_per_worker = 0
        self.num_allreduce_calls = 0
        self.trees = []
        self.edges = None

    # --------------------------------------------------------------
    # Stage 0 (once): global bin edges via sketches merged at the driver
    # --------------------------------------------------------------
    def build_bin_edges(self):
        edges = []
        for j in range(self.d):
            if self.binning == "uniform":
                col = np.concatenate([w.X_raw[:, j] for w in self.workers])
                edges.append(uniform_bin_edges(col, self.B))
                continue
            summaries = []
            for w in self.workers:
                # before round 1 every prediction is 0 -> p = 0.5 -> h = 0.25 for all rows
                h0 = np.full(len(w.y), 0.25)
                summaries.append(weighted_quantile_summary(w.X_raw[:, j], h0, 4 * self.B))
            edges.append(merge_summaries_to_bin_edges(summaries, self.B))
        self.edges = edges
        for w in self.workers:
            w.Xb = map_to_bins(w.X_raw, edges)

    # --------------------------------------------------------------
    # The communication step (simulated)
    # --------------------------------------------------------------
    def _allreduce(self, arrays):
        msg_bytes = arrays[0].size * 8                       # float64 = 8 bytes
        self.timers["allreduce_model"] += ring_allreduce_seconds(
            msg_bytes, self.P, config.ALPHA_SECONDS, config.BETA_SECONDS_PER_BYTE)
        if self.P > 1:
            self.bytes_sent_per_worker += 2 * (self.P - 1) / self.P * msg_bytes
        self.num_allreduce_calls += 1
        return allreduce_sum(arrays)

    # --------------------------------------------------------------
    # One boosting round = one tree
    # --------------------------------------------------------------
    def boosting_round(self, verbose=False):
        lam, gamma, eta = config.LAMBDA_L2, config.GAMMA, config.LEARNING_RATE

        # (1) gradients, locally on every worker
        worker_g, worker_h, t_max = [], [], 0.0
        for w in self.workers:
            t0 = time.perf_counter()
            g, h = compute_gradients(w.y, w.F)
            t_max = max(t_max, time.perf_counter() - t0)
            worker_g.append(g); worker_h.append(h)
            w.node_of_row = np.zeros(len(w.y), dtype=np.int64)   # everyone starts at the root (node 0)
        self.timers["gradients"] += t_max

        tree = {}                     # node_id -> ("split", feature, bin) or ("leaf", weight)
        active = [0]
        for depth in range(config.MAX_DEPTH):
            # (3) local histograms, every worker in parallel
            local_G, local_H, t_max = [], [], 0.0
            for w, g, h in zip(self.workers, worker_g, worker_h):
                t0 = time.perf_counter()
                G, H = build_local_histograms(w.Xb, g, h, w.node_of_row, active, self.B)
                t_max = max(t_max, time.perf_counter() - t0)
                local_G.append(G); local_H.append(H)
            self.timers["histograms"] += t_max

            # (4) AllReduce: SYNC POINT once per tree level (G and H sent together)
            stacked = [np.stack([G, H]) for G, H in zip(local_G, local_H)]
            global_GH = self._allreduce(stacked)
            G_glob, H_glob = global_GH[0], global_GH[1]
            if verbose:
                print(f"   level {depth}: {len(active):2d} node(s), AllReduce message "
                      f"{stacked[0].nbytes/1024:8.1f} KB")

            # (5) best split for each node (every worker would get the same answer)
            t0 = time.perf_counter()
            next_active, splits = [], {}
            for k, node in enumerate(active):
                gain, feat, b = find_best_split(G_glob[k], H_glob[k], lam, gamma,
                                                config.MIN_CHILD_HESSIAN)
                if gain > 0 and np.isfinite(gain):
                    splits[node] = (feat, b)
                    tree[node] = ("split", feat, b)
                    next_active += [2 * node + 1, 2 * node + 2]
            self.timers["split_finding"] += time.perf_counter() - t0

            # (6) every worker routes its OWN rows to the left / right child
            t_max = 0.0
            for w in self.workers:
                t0 = time.perf_counter()
                for node, (feat, b) in splits.items():
                    rows = w.node_of_row == node
                    go_left = w.Xb[:, feat] <= b
                    w.node_of_row[rows & go_left] = 2 * node + 1
                    w.node_of_row[rows & ~go_left] = 2 * node + 2
                t_max = max(t_max, time.perf_counter() - t0)
            self.timers["partition_rows"] += t_max
            active = next_active
            if not active:
                break

        # Leaves: every row now sits in a node that is not split.
        # Leaf weight needs the GLOBAL G and H of the leaf -> one more (tiny) AllReduce.
        leaves = np.unique(np.concatenate([w.node_of_row for w in self.workers]))
        local_sums = []
        for w, g, h in zip(self.workers, worker_g, worker_h):
            idx = np.searchsorted(leaves, w.node_of_row)      # leaf position of each row
            local_sums.append(np.stack([np.bincount(idx, g, len(leaves)),
                                        np.bincount(idx, h, len(leaves))]))
        sums = self._allreduce(local_sums)
        leaf_values = leaf_weight(sums[0], sums[1], lam)      # one weight per leaf
        for i, n in enumerate(leaves):
            tree[int(n)] = ("leaf", leaf_values[i])

        # (7) update predictions locally:  F_t = F_{t-1} + eta * leaf weight
        t_max = 0.0
        for w in self.workers:
            t0 = time.perf_counter()
            w.F += eta * leaf_values[np.searchsorted(leaves, w.node_of_row)]
            t_max = max(t_max, time.perf_counter() - t0)
        self.timers["update_predictions"] += t_max
        self.trees.append(tree)
        # END-OF-ROUND barrier: round t+1 cannot start before every F is updated.
        return tree

    def fit(self, num_rounds, verbose=False, edges=None):
        """Train. Pass `edges` to reuse bin edges from another run (fair comparison)."""
        if edges is None:
            self.build_bin_edges()
        else:
            self.edges = edges
            for w in self.workers:
                w.Xb = map_to_bins(w.X_raw, edges)
        for t in range(num_rounds):
            self.boosting_round(verbose=verbose and t == 0)
        return self

    # --------------------------------------------------------------
    # Prediction on new data (uses the same bin edges)
    # --------------------------------------------------------------
    def predict_raw(self, X):
        Xb = map_to_bins(X, self.edges)
        F = np.zeros(len(X))
        for tree in self.trees:
            node = np.zeros(len(X), dtype=np.int64)
            for _ in range(config.MAX_DEPTH + 1):
                for n in np.unique(node):
                    info = tree[int(n)]
                    if info[0] == "split":
                        rows = node == n
                        left = Xb[:, info[1]] <= info[2]
                        node[rows & left] = 2 * n + 1
                        node[rows & ~left] = 2 * n + 2
            F += config.LEARNING_RATE * np.array([tree[int(n)][1] for n in node])
        return F
