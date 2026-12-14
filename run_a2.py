"""Assignment 2 - one-click run (works from PyCharm's Run button or any terminal).

1. Installs any missing libraries into the current Python environment.
2. Runs Group2_A2.ipynb from top to bottom and saves all outputs inside it.

Run:  python run_a2.py
"""
import importlib.util
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = os.path.join(HERE, "Group2_A2.ipynb")

NEEDED = {  # import name -> pip name
    "numpy": "numpy", "pandas": "pandas", "matplotlib": "matplotlib", "sklearn": "scikit-learn",
    "psutil": "psutil", "lightgbm": "lightgbm",
    "nbformat": "nbformat", "nbclient": "nbclient", "ipykernel": "ipykernel",
}


def install_missing():
    missing = [pip for mod, pip in NEEDED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("Installing:", ", ".join(missing))
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
    else:
        print("All libraries already installed.")


def run_notebook():
    import nbformat
    from nbclient import NotebookClient

    if not os.path.exists(os.path.join(HERE, "data", "train.csv")):
        sys.exit("data/train.csv not found - run download_data.py first.")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    print(f"Running {os.path.basename(NOTEBOOK)} ({len(nb.cells)} cells). This takes a few minutes...")
    t0 = time.time()
    client = NotebookClient(nb, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": HERE}})
    try:
        client.execute()
    finally:
        nbformat.write(nb, NOTEBOOK)  # save outputs even if a cell fails, so the error is visible
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Outputs saved in {NOTEBOOK}")


if __name__ == "__main__":
    os.chdir(HERE)
    install_missing()
    run_notebook()
