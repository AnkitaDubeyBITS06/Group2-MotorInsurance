"""
make_demo_data.py  -  creates FAKE data shaped like Porto Seguro.

Use it only to check that the code runs before you download the real file.
NEVER report numbers from this fake data in the assignment.
Same column names and types: _bin (0/1), _cat (categories, -1 = missing),
others continuous / ordinal; target is ~3.6% ones.
"""
import os
import numpy as np
import pandas as pd
import config

CAT_LEVELS = {"ps_ind_02_cat": 4, "ps_ind_04_cat": 2, "ps_ind_05_cat": 7, "ps_car_01_cat": 12,
              "ps_car_02_cat": 2, "ps_car_03_cat": 2, "ps_car_04_cat": 10, "ps_car_05_cat": 2,
              "ps_car_06_cat": 18, "ps_car_07_cat": 2, "ps_car_08_cat": 2, "ps_car_09_cat": 5,
              "ps_car_10_cat": 3, "ps_car_11_cat": 104}


def make_demo_data(n_rows=200_000, seed=config.RANDOM_SEED):
    rng = np.random.default_rng(seed)
    data = {"id": np.arange(n_rows)}
    for i in range(17):                                   # 17 binary features
        data[f"ps_bin_{i:02d}_bin"] = (rng.random(n_rows) < rng.uniform(0.05, 0.4)).astype(int)
    for name, k in CAT_LEVELS.items():                    # 14 categorical features
        col = rng.integers(0, k, n_rows)
        col[rng.random(n_rows) < 0.02] = -1               # some missing values
        data[name] = col
    for i in range(26):                                   # 26 continuous / ordinal features
        data[f"ps_num_{i:02d}"] = rng.gamma(2.0, 1.0, n_rows).round(3)
    df = pd.DataFrame(data)
    # hidden "true" risk -> target with ~3.6% claims
    risk = (0.8 * df["ps_bin_00_bin"] + 0.5 * (df["ps_car_11_cat"] % 7 == 0)
            + 0.3 * np.log1p(df["ps_num_00"]) - 0.2 * df["ps_num_01"] + rng.normal(0, 1, n_rows))
    threshold = np.quantile(risk, 1 - 0.0364)
    df["target"] = (risk > threshold).astype(int)
    os.makedirs(os.path.dirname(config.DEMO_DATA_PATH), exist_ok=True)
    df.to_csv(config.DEMO_DATA_PATH, index=False)
    print(f"Demo data written to {config.DEMO_DATA_PATH}: {df.shape}")


if __name__ == "__main__":
    make_demo_data()
