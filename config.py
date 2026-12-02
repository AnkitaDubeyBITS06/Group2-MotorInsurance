"""
config.py  -  ALL settings for the project live here.

Change a number here and every script uses the new value.
(This is why the numbers in our report stay consistent.)
"""

import os

# Paths are built from this file's location, so the code works the same
# from any editor, terminal or notebook.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")       # charts are saved here
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------
# 1. Dataset
# ---------------------------------------------------------------
DATA_PATH = os.path.join(PROJECT_DIR, "data", "train.csv")        # Porto Seguro file from Kaggle
DEMO_DATA_PATH = os.path.join(PROJECT_DIR, "data", "demo_train.csv")  # fake data, testing only
TARGET_COL = "target"             # 1 = driver filed a claim, 0 = no claim
ID_COL = "id"                     # row id, not a feature
RANDOM_SEED = 42                  # same seed everywhere -> results are reproducible
TEST_FRACTION = 0.20              # 20% hold-out test set

# ---------------------------------------------------------------
# 2. Distributed set-up (used by the calculator and the simulation)
# ---------------------------------------------------------------
NUM_WORKERS = 4                   # P  = number of workers (machines / processes)
NUM_BINS = 256                    # B  = histogram bins per feature (fits in 1 byte)
MAX_DEPTH = 6                     # tree depth -> 6 levels of splitting
BYTES_PER_STAT = 8                # G and H stored as float64 in histograms

# ---------------------------------------------------------------
# 3. Network model (alpha-beta model):  time = alpha + bytes * beta
# ---------------------------------------------------------------
ALPHA_SECONDS = 50e-6             # alpha = 50 microseconds start-up cost per message
BETA_SECONDS_PER_BYTE = 0.8e-9    # beta  = 0.8 ns per byte  (10 Gbit/s network)

# ---------------------------------------------------------------
# 4. Boosting hyper-parameters (used by the mini GBDT)
# ---------------------------------------------------------------
LEARNING_RATE = 0.1               # eta: how much each tree is trusted
LAMBDA_L2 = 1.0                   # lambda: L2 regularisation on leaf weights
GAMMA = 0.0                       # gamma: minimum gain needed to make a split
MIN_CHILD_HESSIAN = 1.0           # do not create a child with too little Hessian mass
NUM_ROUNDS = 30                   # boosting rounds for the mini training demo
