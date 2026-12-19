"""
a2/settings.py - every setting used in Assignment 2, in one place.

The values are the ones from our Assignment 1 report (Section 1 and Section 4B),
so both assignments describe the same system.
"""
import os

# paths (built from this file's location, so they work from any editor or notebook)
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))    # the assignment-2 folder
DATA_PATH = os.path.join(PROJECT_DIR, "data", "train.csv")
_SHARED = os.path.join(os.path.dirname(PROJECT_DIR), "data", "train.csv")    # repo's data folder (Assignment 1)
if not os.path.exists(DATA_PATH) and os.path.exists(_SHARED):
    DATA_PATH = _SHARED                                                       # reuse it, no second download
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# dataset: Porto Seguro's Safe Driver Prediction (OpenML 42206 = Kaggle file without ps_calc_*)
OPENML_URL = "https://www.openml.org/data/download/21770028/file1f931f47795.arff"
TARGET_COL = "target"          # 1 = policyholder claimed, 0 = no claim
ID_COL = "id"
RANDOM_SEED = 42               # same seed everywhere
TEST_FRACTION = 0.20           # stratified 80/20 split

# distributed set-up and model (Assignment 1, Sections 2 and 4)
NUM_WORKERS = 4                # P in our examples
NUM_BINS = 256                 # bins per feature (fits in one byte)
MAX_DEPTH = 6
NUM_ROUNDS = 100
LEARNING_RATE = 0.1
LAMBDA_L2 = 1.0
GAMMA = 0.0
MIN_CHILD_HESSIAN = 1.0
