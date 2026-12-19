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

| Item | Size | Note |
|---|---|---|
| Raw data (float32) | 22.0 MB | Storage estimate used in Task 4 |
| Raw data (float64, current code) | 44.0 MB | `features_and_target()` currently creates a float64 matrix |
| Binned data (uint8) | 5.5 MB | 4× smaller than float32 input |
| Gradients and Hessians (float64) | 2.4 MB | Hessian and gradient arrays in the implementation |
| Predictions, labels, node index (float64/int64) | 3.6 MB | Current three-state storage estimate |
| Histogram for one node | 148 KB | d × B × 2 × float64 |
| Histograms for the deepest level (32 nodes) | 4.8 MB | Full global histogram pool |
| Estimated implementation peak | 21.2 MB | Binned data + float64 state + a two-level histogram pool |

Communication per tree (chart: `outputs/communication_vs_message_size.png`):

| Method | One node | Per tree, one call per node | Per tree, one call per level |
|---|---|---|---|
| Gather at the driver | 514 µs | 32.4 ms | 23.8 ms |
| Ring AllReduce | 482 µs | 30.4 ms | 13.3 ms |
| ReduceScatter | 391 µs | 24.6 ms | 7.5 ms |

Switch-over size M* = 244 KB: one node's histogram (148 KB) is latency-bound; a whole deep level (4.8 MB) is bandwidth-bound.

### Task 5: Design comparison (`section5_design_comparison.py`)

We evaluate five split-finding and histogram designs against memory, communication, synchronisation, accuracy and suitability for this dataset. The implementation is a simulated distributed GBDT: P workers use one Python process and exchange only modelled histograms; no real cluster or network is used.

| Design | Memory per worker | Communication | Synchronisation | Accuracy | Suitable use case |
|---|---|---|---|---|---|
| 1. Exact greedy | Highest; raw float32/float64 values plus sorted feature copies and gradients | Grows with the number of rows; requires global sorting or exchanging candidate values | Barrier for every split/global sort | Exact threshold candidates, but can overfit a noisy sample | Small data or a single node |
| 2. Histogram, uniform bins | 5.5 MB uint8 binned data; 148 KB histogram for one node with B = 256 | 13.3 ms/tree in the P = 4 alpha–beta estimate | AllReduce once per tree level | Gini 0.215 on the 100,000-row, 32-bin, 20-round test | Evenly distributed features; useful baseline |
| 3. Histogram, weighted-quantile bins | Same low bin and histogram memory as Design 2 | 13.3 ms/tree in the P = 4 alpha–beta estimate | Bin-edge sketch once, then AllReduce once per level | Gini 0.229 on the same test: 0.014 higher than uniform bins | Skewed/heavy-tailed features |
| 4. Histogram + EFB | Bundled sparse histograms reduce the one-hot feature dimension | Estimated 65.6 → 14.5 ms/tree for 206 → 41 one-hot columns | One operation per level, plus one bundling step | Lossless only when bundled features do not conflict; no bundled model is trained yet | Sparse, high-dimensional one-hot data |
| 5. Histogram + ReduceScatter | Feature-partitioned histogram state; only owned feature partitions are retained per worker | 7.5 ms/tree in the P = 4 alpha–beta estimate, about half of ring AllReduce | One ReduceScatter operation per level plus leaf/partition coordination | Same histogram approximation as Design 3 | Larger worker counts or many features |

For our base configuration (595,212 rows, 37 features, P = 4, B = 256), exact greedy considers 75,760 distinct thresholds, while histograms consider at most 9,435 bin boundaries. The weighted-quantile test used a 100,000-row sample, 32 bins and 20 rounds; 32 bins were used to make binning choices visible. The implementation currently uses constant Hessian weight `h = 0.25` while constructing the initial edges, so this is quantile-style binning rather than dynamically reweighted quantiles.

EFB is relevant because Porto Seguro has many sparse categorical columns. In the 20,000-row one-hot sample, 206 columns are grouped into 41 columns (19 conflict-free bundles and five dense columns), about 5× fewer. This is a lossless representation only where mutually exclusive columns never share a bundle conflict. The repository currently estimates bundling and communication but does not yet train or measure the bundled GBDT model. ReduceScatter is likewise modelled with the alpha–beta formula and is not yet implemented by a real network operation.

**Choice:** weighted-quantile bins + EFB + ReduceScatter. Weighted bins reduce discretisation error on skewed features, EFB removes redundant sparse one-hot columns, and feature-partitioned ReduceScatter lowers communication as P grows. Exact greedy is too costly for a distributed implementation, and uniform bins provide a less detailed baseline.

### Task 6: Bottleneck (`section6_bottleneck.py`, chart: `outputs/time_per_stage.png`)

The stage times below use the 100,000-row sample, 3 rounds and the simulated P-worker setup. Local work is measured on this machine and communication is calculated with the alpha–beta model; absolute times vary, while the relative stage pattern is the prediction being tested.

| Workers (P) | Gradients | Building histograms | Communication | Split finding | Other |
|---|---|---|---|---|---|
| 1 | 0.3% | 90.5% | 0% | 3.5% | 5.7% |
| 2 | 0.3% | 80.2% | 8.0% | 7.0% | 4.6% |
| 4 | 0.3% | 63.4% | 21.3% | 11.5% | 3.5% |
| 8 | 0.2% | 44.9% | 36.8% | 15.6% | 2.6% |

- **Dominant bottleneck:** building histograms. Each worker scans its local rows and adds gradients and Hessians to every active node, feature and bin. With 256 bins and six tree levels, this remains more expensive than the single formula used for gradient computation; gradients use less than 1% of runtime.
- **Communication trend:** local histogram work decreases as P increases, while AllReduce communication and waiting rise from 8% at P = 2 to 37% at P = 8. Communication may become dominant at larger P, but that crossover has not yet been measured and is therefore a prediction.
- **Sequential floor:** boosting rounds depend on the previous round's predictions. At P = 4, the 100,000-row sample takes about 54 ms per round, so 500 rounds take about 27 s of sample workload. This time cannot be parallelised across rounds.

#### Testable hypotheses for Assignment 3

**H1 — Scaling efficiency.** Efficiency will stay at or above 75% through P = 4, but will fall below 60% by P = 8 or P = 16.
- **Experiment:** run fixed-row, fixed-bin, fixed-depth rounds at P = 1, 2, 4, 8 and 16; record wall-clock time per round, speed-up and efficiency.
- **Reason:** local histogram work shrinks with P, while AllReduce startup costs and barriers do not shrink proportionally.
- **Falsify:** efficiency remains at or above 60% at P = 8 and P = 16. The existing P = 8 simulation measures approximately 54% efficiency, not below 50%.

**H2 — Per-level ReduceScatter.** Batching histogram exchange once per level and using feature-partitioned ReduceScatter will reduce communication time per tree by at least 40% relative to one message per node.
- **Experiment:** compare per-node Ring AllReduce, per-level Ring AllReduce and per-level ReduceScatter under the same P, d and B; measure communication time and verify identical trees.
- **Reason:** per-node calls are latency-heavy, batching removes repeated startup costs, and ReduceScatter sends feature-owned partitions rather than the complete histogram.
- **Falsify:** measured communication improvement is below 40% or the final model/splits differ unexpectedly.

**H3 — EFB.** Lossless EFB on mutually exclusive one-hot categorical columns will reduce histogram construction time by at least 50% and validation Gini by less than 0.005.
- **Experiment:** implement bundle offsets and train the same custom GBDT with and without EFB, using the same seed, bins, rounds and train/test split; compare histogram time and test Gini/AUC.
- **Reason:** bundling removes duplicate sparse feature-bin work; in the sample, 206 one-hot columns become 41 columns, and mutually exclusive columns should preserve split information.
- **Falsify:** histogram time falls by less than 50%, or absolute Gini change is at least 0.005. The current repository estimates EFB memory and communication but does not yet contain bundled training, so this hypothesis remains to be implemented.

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

## Assignment 2

All Assignment 2 work (code, notebook, outputs) is in the [`assignment-2`](assignment-2/) folder. See its README.
