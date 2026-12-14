"""
a2/trainer.py - the single-machine baseline and the distributed trainer (the driver).

SingleMachineGBDT  - Task 1: one process, LocalComm, all rows.
DistributedGBDT    - Task 2: the DRIVER
    1. splits the training rows into P shards and saves each shard to disk
    2. starts P worker processes (multiprocessing); each loads ONLY its own shard
    3. workers train together, talking through RingComm (peer-to-peer ring) or
       StarComm (parameter-server style: everything goes through the driver)
    4. collects the trees and each worker's measurements

Workers are started with the 'spawn' method, which is what Windows always uses, so the
same code behaves the same way on Windows, Linux and Mac. That is also why the worker
function lives in this .py file and not inside the notebook.
"""
import os
import time
import tempfile
import multiprocessing as mp
import numpy as np

from a2.comm import LocalComm, RingComm, StarComm, run_star_driver
from a2.tree import train_rounds, predict_raw

DEFAULTS = dict(rounds=100, eta=0.1, max_depth=6, lam=1.0, gamma=0.0, min_child_h=1.0,
                mode="allreduce", subtraction=True, batching="level", compress=False)


def _rss_bytes():
    """Memory currently used by this process (resident set size)."""
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss
    except Exception:
        return 0


# ----------------------------------------------------------------------------- Task 1
class SingleMachineGBDT:
    """Our own histogram GBDT on one machine: the same engine with LocalComm."""

    def __init__(self, **params):
        self.p = {**DEFAULTS, **params}
        self.p["mode"] = "allreduce"

    def fit(self, X, y, edges=None):
        t0 = time.perf_counter()
        comm = LocalComm()
        self.trees, self.edges, self.base, timers, extra = train_rounds(
            np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float64),
            comm, self.p, edges=edges, memory_probe=_rss_bytes)
        self.wall_seconds = time.perf_counter() - t0
        self.workers = [{"rank": 0, "timers": timers, **extra, **comm.stats.as_dict()}]
        return self

    def predict_raw(self, X):
        return predict_raw(self.trees, self.edges, self.base, np.asarray(X, dtype=np.float32))


# ----------------------------------------------------------------------------- Task 2
def worker_main(rank, P, shard_dir, params, comm_kind, inboxes, driver_queue, results, edges):
    """
    One worker process. It loads only its own shard of rows, then runs the same
    training loop as the baseline, communicating through `comm`.
    """
    X = np.load(os.path.join(shard_dir, f"X_{rank}.npy"))
    y = np.load(os.path.join(shard_dir, f"y_{rank}.npy"))
    if comm_kind == "star":
        comm = StarComm(rank, P, inboxes, driver_queue)
    else:
        comm = RingComm(rank, P, inboxes)
    trees, edges_out, base, timers, extra = train_rounds(X, y, comm, params, edges=edges,
                                                         memory_probe=_rss_bytes)
    comm.close()
    out = {"rank": rank, "timers": timers, **extra, **comm.stats.as_dict()}
    if rank == 0:                         # every worker holds the same model; one copy is enough
        out.update(trees=trees, edges=edges_out, base=base)
    results.put(out)


class DistributedGBDT:
    """
    The driver.
    comm: "ring" (peer-to-peer ring AllReduce / ReduceScatter) or
          "star" (parameter-server style: gather at the driver, add, send back)
    mode: "allreduce" or "reduce_scatter" (reduce_scatter needs comm="ring")
    """

    def __init__(self, n_workers=4, comm="ring", seed=42, **params):
        self.P, self.comm_kind, self.seed = n_workers, comm, seed
        self.p = {**DEFAULTS, **params}
        if comm == "star" and self.p["mode"] != "allreduce":
            raise ValueError("star (gather at driver) supports mode='allreduce' only")

    def fit(self, X, y, edges=None):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        t_all = time.perf_counter()
        # 1. row partitioning: shuffle once (fixed seed), cut into P equal shards
        order = np.random.default_rng(self.seed).permutation(len(y))
        shards = np.array_split(order, self.P)
        with tempfile.TemporaryDirectory(prefix="gbdt_shards_") as shard_dir:
            for r, idx in enumerate(shards):
                np.save(os.path.join(shard_dir, f"X_{r}.npy"), X[idx])
                np.save(os.path.join(shard_dir, f"y_{r}.npy"), y[idx])
            # 2. start the workers
            ctx = mp.get_context("spawn")
            inboxes = [ctx.Queue() for _ in range(self.P)]
            driver_queue = ctx.Queue()
            results = ctx.Queue()
            procs = [ctx.Process(target=worker_main,
                                 args=(r, self.P, shard_dir, self.p, self.comm_kind,
                                       inboxes, driver_queue, results, edges))
                     for r in range(self.P)]
            t_train = time.perf_counter()
            for pr in procs:
                pr.start()
            # 3. the driver's own job: coordinate (and, in star mode, do the adding)
            self.driver_bytes_received = 0
            if self.comm_kind == "star":
                self.driver_bytes_received = run_star_driver(self.P, inboxes, driver_queue)
            # 4. collect results
            outs = [results.get() for _ in range(self.P)]
            for pr in procs:
                pr.join()
            self.train_wall_seconds = time.perf_counter() - t_train
        self.wall_seconds = time.perf_counter() - t_all
        outs.sort(key=lambda o: o["rank"])
        lead = outs[0]
        self.trees, self.edges, self.base = lead.pop("trees"), lead.pop("edges"), lead.pop("base")
        self.workers = outs
        return self

    def predict_raw(self, X):
        return predict_raw(self.trees, self.edges, self.base, np.asarray(X, dtype=np.float32))
