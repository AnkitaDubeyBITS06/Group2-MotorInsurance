# Motor_Insurance — Group 2, Assignments 1 and 2 (Distributed GBDT)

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

## 2. Run the scripts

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

## 5. Results on the real data

These are the results from running `python run_all.py` on the real dataset (595,212 rows, 37 features). Timing results (speed-up, efficiency, time per stage) change slightly from run to run, because they depend on what else the computer is doing; all other numbers are exactly repeatable.

### Task 1: Dataset (`section1_dataset.py`)
| Item | Result |
|---|---|
| Rows and features | 595,212 rows; 37 features (11 binary, 14 categorical, 12 numeric) |
| Class balance | 21,694 claims (3.64%) vs 573,518 no-claims |
| Missing values (coded −1) | In 13 columns; worst: `ps_car_03_cat` 69.1%, `ps_car_05_cat` 44.8%, `ps_reg_03` 18.1% |
| Sparsity after one-hot | 184 categories → 207 columns; on average 87.4% of a row's values are zero |
| Data size | 88.1 MB as float32 vs 22.0 MB after binning (1 byte per value) |

Learning curve (chart: `outputs/learning_curve.png`). Test Gini keeps rising as more rows are used, so the full dataset is justified:

| Share of training rows | 10% | 25% | 50% | 100% |
|---|---|---|---|---|
| Training rows | 47,617 | 119,042 | 238,085 | 476,171 |
| Test Gini | 0.209 | 0.247 | 0.263 | 0.273 |

### Task 2: One distributed boosting round (`section2_architecture.py`, 100,000-row sample, P = 4)
- Root split chosen: `ps_car_13`, gain 10.28, the same on every worker.
- AllReduce message per level grows with the number of nodes: 148 KB (level 0) → 296 KB → 592 KB → 1.2 MB → 2.4 MB → 3.6 MB (level 5).
- 7 AllReduce calls per tree (one per level plus one small call for leaf values); modelled communication time 12.1 ms per round.

### Task 3: Parallelism and synchronisation (`section3_parallelism_sync.py`)
- **Decomposability test passed:** the sum of the 4 workers' histograms equals the one-machine histogram exactly, so G and H are distributive.
- **Split gain is not decomposable:** correct gain from the combined histogram = 10.28; adding the workers' own gains gives 5.44 (wrong).
- **Wait points for 500 rounds:** 3,000 AllReduce waits (6 per tree) + 500 end-of-round waits.

Speed-up with more workers (6 rounds, 100,000-row sample):

| Workers (P) | Speed-up | Efficiency | Part that doesn't speed up (Amdahl) |
|---|---|---|---|
| 1 | 1.00× | 100% | — |
| 2 | 1.91× | 96% | 4.7% |
| 4 | 3.39× | 85% | 6.0% |
| 8 | 4.30× | 54% | 12.3% |

### Task 4: Split finding, memory and communication (`section4_split_memory_comm.py`)
- **Split candidates:** exact greedy 75,760 vs histograms at most 9,435.
- **Bins on `ps_car_13` (32 bins):** uniform bins put 17.5% of the Hessian weight in one bin; weighted-quantile bins keep each bin at about 3.1%.
- **Merged sketches:** bin edges from 4 workers' summaries are within 0.12% of the one-machine edges.

Memory per worker (P = 4):

| Item | Size |
|---|---|
| Raw data (float32) | 22.0 MB |
| Binned data (uint8) | 5.5 MB |
| Gradients and Hessians | 1.2 MB |
| Predictions, labels, node index | 1.3 MB |
| Histogram for one node | 148 KB |
| Histograms for the deepest level (32 nodes) | 4.8 MB |
| Estimated peak | 17.7 MB |

Communication per tree (chart: `outputs/communication_vs_message_size.png`):

| Method | One node | Per tree, one call per node | Per tree, one call per level |
|---|---|---|---|
| Gather at the driver | 514 µs | 32.4 ms | 23.8 ms |
| Ring AllReduce | 482 µs | 30.4 ms | 13.3 ms |
| ReduceScatter | 391 µs | 24.6 ms | 7.5 ms |

Switch-over size M* = 244 KB: one node's histogram (148 KB) is latency-bound; a whole deep level (4.8 MB) is bandwidth-bound.

### Task 5: Design comparison (`section5_design_comparison.py`)
| Design | Memory per worker | Communication | Accuracy |
|---|---|---|---|
| 1. Exact greedy | 66 MB (raw + sorted copies) | Grows with rows (global sort) | Reference |
| 2. Histogram, uniform bins | 5.5 MB + 9.7 MB histograms | 13.3 ms/tree | Gini 0.215 (B = 32, 20 rounds) |
| 3. Histogram, weighted-quantile bins | 5.5 MB + 9.7 MB histograms | 13.3 ms/tree | Gini 0.229 (B = 32, 20 rounds) |
| 4. Histogram + EFB (one-hot data) | Histograms 54.0 → 10.7 MB | 65.6 → 14.5 ms/tree | Same when bundled columns don't overlap |
| 5. Histogram + ReduceScatter | Histograms 2.4 MB (÷ P) | 7.5 ms/tree | Same as 3 |

EFB: 206 one-hot columns (184 sparse) → 19 conflict-free bundles → 41 columns (5× fewer).
**Choice:** weighted-quantile bins + EFB + ReduceScatter.

### Task 6: Bottleneck (`section6_bottleneck.py`, chart: `outputs/time_per_stage.png`)
Share of time per stage (100,000-row sample, 3 rounds):

| Workers (P) | Gradients | Building histograms | Communication | Split finding | Other |
|---|---|---|---|---|---|
| 1 | 0.3% | 90.5% | 0% | 3.5% | 5.7% |
| 2 | 0.3% | 80.2% | 8.0% | 7.0% | 4.6% |
| 4 | 0.3% | 63.4% | 21.3% | 11.5% | 3.5% |
| 8 | 0.2% | 44.9% | 36.8% | 15.6% | 2.6% |

- **Bottleneck:** building histograms at every worker count, but its share falls as workers are added while communication's share rises (8% → 37%).
- **Sequential loop:** about 54 ms per round at P = 4 on 100,000 rows, so 500 rounds take about 27 s, and that can't be split further.
- **Hypotheses H1–H3** for Assignment 3 are printed at the end of the script and listed in the report.

## 6. How the code maps to the architecture diagram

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

## 7. Ideas for Assignments 2 and 3

- Run real parallel workers with Python `multiprocessing` (or Ray/Dask) and measure real communication instead of the α–β model.
- Add EFB (bundle the one-hot columns) and ReduceScatter, then test hypotheses H1–H3 from the report.
- Compare against LightGBM/XGBoost as the baseline (`pip install lightgbm`).

---

## 8. Assignment 2 – Algorithm Implementation (`Group2_A2.ipynb`)

Assignment 2 turns the Assignment 1 design into a **real distributed program**: P separate worker processes, each holding only its own rows, talking through our own ring AllReduce. The notebook `Group2_A2.ipynb` is self-contained: it holds all of the code (each code cell saves itself to a `.py` file when run), downloads the data if needed, runs every experiment and contains all results and explanations. It implements the design chosen in the Assignment 1 report: weighted-quantile bins + ReduceScatter, with EFB for one-hot data.

**Extra libraries:** `pip install -r requirements.txt` (now includes `lightgbm` and `jupyter`). Assignment 2 does not use the Assignment 1 scripts; everything it needs is in the `a2` folder and the notebook.

**Run (easiest):** in PyCharm, right-click `run_a2.py` → **Run** (or `python run_a2.py` in any terminal). It installs any missing libraries, runs the whole notebook and saves the outputs inside it.

**Or:** open `Group2_A2.ipynb` in any notebook tool (Jupyter, VS Code, PyCharm) from this project folder and run all cells, or from a terminal:
```
jupyter nbconvert --to notebook --execute --inplace Group2_A2.ipynb
```
It takes a few minutes. Every run is logged to `outputs/a2_runs.jsonl` (settings, seed, Git commit, data hash, environment).

| File | Contents |
|---|---|
| `a2/settings.py` | All Assignment 2 settings (same values as the Assignment 1 report) |
| `a2/tree.py` | Training engine used by both the baseline and every worker: gradients, weighted quantile sketch, binning, histograms, split finding, tree growth |
| `a2/comm.py` | Our collectives: ring AllReduce, ReduceScatter, parameter server, with byte/time counters |
| `a2/trainer.py` | `SingleMachineGBDT` (baseline) and `DistributedGBDT` (starts the worker processes) |
| `a2/data.py` | Data download, loading/split (same as Assignment 1), one-hot encoding, Exclusive Feature Bundling |
| `a2/report.py` | Measurement summary and run logging |

The worker code is in `.py` files (not in the notebook) because new processes on Windows can only run functions from importable files.
