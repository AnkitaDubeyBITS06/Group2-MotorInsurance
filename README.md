# Motor_Insurance — Group 2, Assignment 1 (Distributed GBDT)

This project is the code behind our Assignment 1 report: **"Distributed Gradient Boosted Decision Trees for Motor-Insurance Claim Prediction"** on the Porto Seguro dataset.

You don't need a cluster. The code **simulates** P workers inside one Python program. Each worker only touches its own rows, and workers only share data through an AllReduce function. The logic is the same as on a real cluster; only the network is pretend, and its cost is calculated with the α–β model.

---

## 1. Set-up (one time)

Works in any editor or terminal (VS Code, PyCharm, Jupyter, command line). Needs Python 3.10 or newer.

1. Open a terminal in this project folder and install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. Download the dataset (one command, no account needed):
   ```
   python download_data.py
   ```
   It saves `data/train.csv` (595,212 rows). If you have a Kaggle API key (`kaggle.json` in `~/.kaggle/`) and have accepted the competition rules, it downloads from Kaggle. Otherwise it automatically uses the public OpenML copy of the same file (dataset 42206), so it works with no sign-in.

   You can also download by hand: go to https://www.kaggle.com/competitions/porto-seguro-safe-driver-prediction/data, accept the rules, download **train.csv** and put it in the **`data`** folder as `data/train.csv`.

   The competition rules allow use for academic research and education.

   If `train.csv` is missing, the code creates **fake demo data** so it can still be tested. Numbers from demo data are not real results. Every script prints which data it used.

## 2. Run the scripts (one per task in the assignment brief)

Run them from the project folder, for example:
```
python section1_dataset.py
```
or run everything at once with `python run_all.py`.

| Script | Brief task | What it produces |
|---|---|---|
| `section1_dataset.py` | 1. Problem Statement and Dataset | Rows, features, feature types, class balance, missing values, sparsity after one-hot, seed and preprocessing, learning curve |
| `section2_architecture.py` | 2. Architecture of a Distributed Boosting Round | One round on P workers, stage by stage: data held, local work, what is exchanged, sync points, driver role |
| `section3_parallelism_sync.py` | 3. Parallelism Classification and Synchronisation | Why rounds are sequential, decomposability test for G and H, sync points, speed-up and efficiency vs P |
| `section4_split_memory_comm.py` | 4. Split Finding, Memory and Communication | Exact vs histogram candidates, uniform vs weighted-quantile bins, merged sketches, memory per worker, α–β costs for Gather / Ring AllReduce / ReduceScatter, regime |
| `section5_design_comparison.py` | 5. Design Options Comparison | The 5-design table (memory, communication, sync, accuracy, use case) using our data |
| `section6_bottleneck.py` | 6. Bottleneck Prediction and Hypotheses | Time per stage for P = 1, 2, 4, 8; dominant bottleneck; hypotheses H1–H3 |
| `run_all.py` | All | Runs sections 1–6 in order |

Charts are saved in the **`outputs`** folder. Each script runs in seconds to about a minute.

## 3. Supporting files

| File | Role |
|---|---|
| `config.py` | All settings (P, B, depth, α, β, seed). Change them here only. |
| `gbdt_core.py` | Building blocks: gradients, weighted quantile sketch, binning, histograms, AllReduce, split gain |
| `distributed_gbdt.py` | The simulated cluster: workers, one boosting round, stage timers, bytes counter |
| `efb.py` | Exclusive Feature Bundling (greedy bundling of non-conflicting sparse columns) |
| `data_utils.py` | Load the CSV, stratified split, sampling |
| `download_data.py` | Downloads train.csv into `data/` (Kaggle if you have a key, otherwise the public OpenML copy) |
| `make_demo_data.py` | Fake Porto-Seguro-shaped data, only for testing the code |

## 4. Settings used (all in `config.py`)

All values are set once in `config.py`, so every script uses the same numbers. The assignment brief asks us to state our assumptions; these are the values we chose.

| Symbol | Meaning | Value | Setting in `config.py` |
|---|---|---|---|
| **P** | Number of workers | 4 | `NUM_WORKERS = 4` |
| **B** | Histogram bins per feature (fits in 1 byte) | 256 | `NUM_BINS = 256` |
| depth | Maximum tree depth (levels of splitting) | 6 | `MAX_DEPTH = 6` |
| S | Bytes per histogram value (float64) | 8 | `BYTES_PER_STAT = 8` |
| **α (alpha)** | Start-up cost per message (latency) | 50 µs | `ALPHA_SECONDS = 50e-6` |
| **β (beta)** | Cost per byte sent (10 Gbit/s network = 1.25 GB/s) | 0.8 ns/byte | `BETA_SECONDS_PER_BYTE = 0.8e-9` |
| η (eta) | Learning rate | 0.1 | `LEARNING_RATE = 0.1` |
| λ (lambda) | L2 regularisation on leaf weights | 1.0 | `LAMBDA_L2 = 1.0` |
| γ (gamma) | Minimum gain needed to split | 0.0 | `GAMMA = 0.0` |
| — | Minimum Hessian in a child node | 1.0 | `MIN_CHILD_HESSIAN = 1.0` |
| — | Boosting rounds in training demos | 30 | `NUM_ROUNDS = 30` |
| — | Random seed | 42 | `RANDOM_SEED = 42` |
| — | Hold-out test share | 20% | `TEST_FRACTION = 0.20` |

**Taken from the data, not set by hand:** n = 595,212 rows and d = 37 features (read from `data/train.csv`).

**Communication model:** time to send a message of M bytes = α + M × β.

**Note:** `section3_parallelism_sync.py` and `section6_bottleneck.py` try P = 1, 2, 4 and 8 to show how speed changes with more workers. `section5_design_comparison.py` and `section6_bottleneck.py` use a 100,000-row sample to keep them quick.

To try other values (for example P = 8 or a slower network), change them in `config.py` and run the scripts again.

## 5. How the code maps to the architecture diagram

```
Driver: bin edges (Stage 0) ──► Workers 1..P
   each worker:  (1) gradients g,h        compute_gradients()
                 (2) values → bins        map_to_bins()
                 (3) local histograms     build_local_histograms()
   ALL workers:  (4) AllReduce  ◄── SYNC POINT per level     allreduce_sum()
   each worker:  (5) best split           find_best_split()
                 (6) route rows to children
   repeat (3)–(6) for each level, then leaf values
                 (7) update predictions F  ◄── END-OF-ROUND barrier
```

## 6. Ideas for Assignments 2 and 3

- Run real parallel workers with Python `multiprocessing` (or Ray/Dask) and measure real communication instead of the α–β model.
- Add EFB (bundle the one-hot columns) and ReduceScatter, then test hypotheses H1–H3 from the report.
- Compare against LightGBM/XGBoost as the baseline (`pip install lightgbm`).
