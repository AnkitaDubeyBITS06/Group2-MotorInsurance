"""
a2/report.py - measurement (Task 4) and run tracking.

summarise(model)  -> one row of numbers for a trained model:
    training time, time per stage (slowest worker, as everyone waits for it),
    communication (bytes sent per worker, number of collectives, time inside them),
    memory (peak allocated by training per worker), throughput and accuracy.
log_run(...)      -> appends the run to outputs/a2_runs.jsonl with its settings, seed,
                     code version (git commit), data version (file hash) and environment,
                     so every number in the notebook can be traced and reproduced.
"""
import os
import sys
import json
import time
import hashlib
import platform
import subprocess
import numpy as np
from sklearn.metrics import roc_auc_score

from a2 import settings as cfg

STAGES = ["binning", "gradients", "histograms", "communication", "split_finding",
          "partition", "update"]


def gini(y, score):
    return 2 * roc_auc_score(y, score) - 1


def summarise(name, model, y_test, score, rounds, n_train):
    ws = model.workers
    P = len(ws)
    slowest = {s: max(w["timers"][s] for w in ws) for s in STAGES}
    compute = {w["rank"]: sum(w["timers"][s] for s in STAGES if s != "communication") for w in ws}
    train_s = max(w["train_seconds"] for w in ws)
    row = {
        "model": name, "workers": P,
        "train_seconds": train_s,
        "wall_seconds": model.wall_seconds,              # includes starting processes
        "throughput_rows_per_s": n_train * rounds / train_s,
        **{f"t_{s}": slowest[s] for s in STAGES},
        "compute_seconds_max": max(compute.values()),
        "comm_seconds_max": max(w["comm_seconds"] for w in ws),
        "MB_sent_per_worker": np.mean([w["bytes_sent"] for w in ws]) / 1e6,
        "MB_sent_total": sum(w["bytes_sent"] for w in ws) / 1e6,
        "collectives": ws[0]["calls"],
        "peak_train_MB_per_worker": max(w["peak_train_alloc"] for w in ws) / 1e6,
        "binned_MB_per_worker": max(w["binned_bytes"] for w in ws) / 1e6,
        "raw_MB_per_worker": max(w["raw_bytes"] for w in ws) / 1e6,
        "test_gini": gini(y_test, score),
    }
    return row


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, cwd=cfg.PROJECT_DIR, timeout=5).stdout.strip() or "n/a"
    except Exception:
        return "n/a"


def data_version(path=cfg.DATA_PATH):
    """Short SHA-256 of the data file: changes if the data changes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:12]


def environment():
    return {"python": sys.version.split()[0], "numpy": np.__version__,
            "os": platform.platform(), "cpu_count": os.cpu_count(),
            "processor": platform.processor() or platform.machine()}


def log_run(row, settings, path=os.path.join(cfg.OUTPUT_DIR, "a2_runs.jsonl"), data_hash=None):
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": _git_commit(),
           "data_sha256": data_hash, "seed": cfg.RANDOM_SEED, "settings": settings,
           "environment": environment(), "results": row}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def gini_by_round(model, X_test, y_test, every=5):
    """Test Gini after every `every` rounds (adds the trees one at a time). Used for time-to-accuracy."""
    from a2.tree import apply_bins
    Xb = apply_bins(np.asarray(X_test, dtype=np.float32), model.edges)
    score = np.full(len(X_test), model.base)
    out = []
    for r, t in enumerate(model.trees, start=1):
        score += t.predict_binned(Xb)
        if r % every == 0 or r == len(model.trees):
            out.append((r, gini(y_test, score)))
    return out
