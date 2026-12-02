"""
download_data.py  -  gets Porto Seguro train.csv into data/ automatically.

Run:  python download_data.py      (or right-click -> Run in your editor)

No set-up needed. The script tries two sources:
  1. Kaggle   - only if you have a Kaggle API key (kaggle.json in ~/.kaggle/)
                and have accepted the competition rules on the website.
  2. OpenML   - public copy of the same training file (dataset 42206),
                no account needed. Used automatically if Kaggle is not set up.
Both give the same 595,212 rows. (Kaggle's file also has 20 'ps_calc_*' columns
that OpenML leaves out; the other scripts drop them, so both give the same table.)
The data may be used for academic research and education (competition rules).
"""
import os
import shutil
import subprocess
import sys
import zipfile

import config

COMPETITION = "porto-seguro-safe-driver-prediction"
OPENML_ID = 42206                 # public OpenML copy of the Kaggle training file
EXPECTED_ROWS = 595_212
DATA_DIR = os.path.dirname(config.DATA_PATH)


def already_there():
    if os.path.exists(config.DATA_PATH):
        print(f"train.csv is already in place: {config.DATA_PATH}")
        return True
    return False


def check_api_key():
    """The Kaggle library needs kaggle.json (or the KAGGLE_USERNAME / KAGGLE_KEY variables)."""
    key_file = os.path.join(os.path.expanduser("~"), ".kaggle", "kaggle.json")
    if os.path.exists(key_file) or os.environ.get("KAGGLE_USERNAME"):
        return True
    print("No Kaggle API key found -> using the public OpenML copy instead.")
    return False


def download():
    """Download all competition files as one zip into data/."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        print("The 'kaggle' package is not installed -> using OpenML instead.")
        return False
    api = KaggleApi()
    api.authenticate()
    print("Downloading from Kaggle (about 80 MB)...")
    try:
        api.competition_download_files(COMPETITION, path=DATA_DIR, quiet=False)
    except Exception as err:                       # most common cause: rules not accepted
        print(f"Download failed: {err}")
        if "403" in str(err) or "Forbidden" in str(err):
            print("This usually means the competition rules are not accepted yet.")
            print(f"Open https://www.kaggle.com/competitions/{COMPETITION} , accept the rules,")
        print("Using the public OpenML copy instead.")
        return False
    return True


def unpack():
    """Unzip the download; if it contains train.7z, extract that too."""
    for name in os.listdir(DATA_DIR):
        if name.endswith(".zip"):
            with zipfile.ZipFile(os.path.join(DATA_DIR, name)) as z:
                z.extractall(DATA_DIR)
            print(f"Unzipped {name}")
    seven_z = os.path.join(DATA_DIR, "train.7z")
    if not os.path.exists(config.DATA_PATH) and os.path.exists(seven_z):
        # Windows 10+ has a built-in 'tar' that can open .7z files
        if shutil.which("tar"):
            subprocess.run(["tar", "-xf", seven_z, "-C", DATA_DIR], check=False)
        if not os.path.exists(config.DATA_PATH):
            print("train.7z needs to be extracted by hand (for example with 7-Zip)")
            print(f"into the folder: {DATA_DIR}")


OPENML_URL = "https://www.openml.org/data/download/21770028/file1f931f47795.arff"


def download_from_openml():
    """
    Download the same training file from OpenML (no account needed) and save it
    as data/train.csv in Kaggle's format, so every other script works unchanged.

    OpenML stores it as an ARFF file: a short header listing the column names
    (@attribute lines), then '@data', then plain comma-separated rows ('?' = missing).
    We download it with urllib and read it with pandas - no special library needed.
    """
    import gzip
    import io
    import urllib.request
    import pandas as pd

    cache_dir = os.path.join(DATA_DIR, "openml_cache")
    os.makedirs(cache_dir, exist_ok=True)
    arff_path = os.path.join(cache_dir, "porto-seguro.arff")

    if not os.path.exists(arff_path):
        print(f"Downloading from OpenML (dataset {OPENML_ID}, about 100 MB, first time only)...")
        try:
            with urllib.request.urlopen(OPENML_URL, timeout=60) as resp:
                raw = resp.read()
        except Exception as err:
            print(f"Could not download from OpenML: {err}")
            print("Check your internet connection and run the script again, or download")
            print("train.csv by hand from Kaggle (see README) and put it in the data folder.")
            sys.exit(1)
        if raw[:2] == b"\x1f\x8b":                 # gzip-compressed -> unpack
            raw = gzip.decompress(raw)
        with open(arff_path, "wb") as f:
            f.write(raw)

    # read the header for the column names, then the data part with pandas
    names, data_start = [], 0
    with open(arff_path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            low = line.strip().lower()
            if low.startswith("@attribute"):
                names.append(line.split()[1].strip("'\""))
            elif low.startswith("@data"):
                data_start = i + 1
                break
    print(f"Reading {len(names)} columns from the OpenML file...")
    frame = pd.read_csv(arff_path, skiprows=data_start, header=None, names=names,
                        na_values=["?"], quotechar="'", comment="%",
                        skipinitialspace=True, low_memory=False)
    df = to_kaggle_format(frame)
    df.to_csv(config.DATA_PATH, index=False)
    print(f"Saved {len(df):,} rows and {df.shape[1] - 2} features to {config.DATA_PATH}")
    print("(37 features = Kaggle's file without its 20 ps_calc_* columns - this is expected)")
    if len(df) != EXPECTED_ROWS:
        print(f"Warning: expected {EXPECTED_ROWS:,} rows - please check the file.")


def to_kaggle_format(frame):
    """Make the OpenML table look exactly like Kaggle's train.csv."""
    import numpy as np
    import pandas as pd
    df = frame.copy()
    for col in df.columns:                         # categories / text -> numbers
        df[col] = pd.to_numeric(df[col].astype("object"), errors="coerce")
    df = df.fillna(-1)                             # Kaggle codes missing values as -1
    for col in df.columns:                         # whole numbers back to int
        if np.all(np.mod(df[col], 1) == 0):
            df[col] = df[col].astype(np.int64)
    if config.ID_COL not in df.columns:            # add an id column if the file has none
        df.insert(0, config.ID_COL, np.arange(len(df)))
    first = [config.ID_COL, config.TARGET_COL]     # Kaggle order: id, target, features
    df = df[first + [c for c in df.columns if c not in first]]
    return df


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    if already_there():
        return
    if check_api_key() and download():
        unpack()
    if not os.path.exists(config.DATA_PATH):
        download_from_openml()
    if os.path.exists(config.DATA_PATH):
        demo = config.DEMO_DATA_PATH
        if os.path.exists(demo):
            os.remove(demo)                         # avoid mixing fake and real data
        print(f"Done: {config.DATA_PATH}")
        print("Next: python section1_dataset.py  (should say 'REAL Porto Seguro data')")
    else:
        print("Download finished but train.csv was not found - check the data folder.")
        sys.exit(1)


if __name__ == "__main__":
    main()
