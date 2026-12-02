"""Run all six task scripts in order (same as running each file yourself)."""
import os
import runpy

HERE = os.path.dirname(os.path.abspath(__file__))

for script in ["section1_dataset.py", "section2_architecture.py", "section3_parallelism_sync.py",
               "section4_split_memory_comm.py", "section5_design_comparison.py",
               "section6_bottleneck.py"]:
    print("\n" + "#" * 80 + f"\n# {script}\n" + "#" * 80)
    runpy.run_path(os.path.join(HERE, script), run_name="__main__")
