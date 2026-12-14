# Assignment 2 – Algorithm Implementation (Group 2, PS_2 Distributed GBDT)

Everything for Assignment 2 is in this folder. It implements the design from our Assignment 1 report as a real distributed program: P separate worker processes, each holding only its own rows, combining histograms with our own ReduceScatter / ring AllReduce.

| File | Contents |
|---|---|
| `Group2_A2.ipynb` | **The submission.** Contains all the code, results and explanations (Tasks 1–6). Self-contained. |
| `a2/settings.py` | All settings (same values as the Assignment 1 report) |
| `a2/comm.py` | Our collectives: ring AllReduce, ReduceScatter, gather at the driver, with byte/time counters |
| `a2/tree.py` | Training engine used by the baseline and every worker: gradients, weighted quantile sketch, binning, histograms, split finding, tree growth |
| `a2/trainer.py` | `SingleMachineGBDT` (baseline) and `DistributedGBDT` (starts the worker processes) |
| `a2/data.py` | Data download, loading/split (same as Assignment 1), one-hot encoding, Exclusive Feature Bundling |
| `a2/report.py` | Measurements and run logging |
| `run_a2.py` | One-click run: installs missing libraries, runs the notebook, saves the outputs in it |
| `outputs/` | Charts and the run log (`a2_runs.jsonl`) |

The `a2/*.py` files are also written by the notebook's `%%writefile` cells: worker processes on Windows can only run code from importable files.

## Run

Works in any editor or terminal. From this folder:

```
pip install -r requirements.txt
python run_a2.py
```

or open `Group2_A2.ipynb` and run all cells. The data is taken from `data/train.csv` (in this folder or the repository's `data` folder) and downloaded from OpenML (dataset 42206) if missing. A full run takes about 5–10 minutes on a laptop.
