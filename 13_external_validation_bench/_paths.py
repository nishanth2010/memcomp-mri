"""Adds the earlier weeks' script folders to the import path (they sit next to this folder)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in ("11_fpga_parallel_core", "10_selection_hw_etable", "09_rtl_reference_cores", "08_fixed_point_dmm_mlp", "07_models_qat_pruning",
          "06_dmm_benchmarks", "05_selection_cost_sweep", "04_selection_holdout", "03_selection_qubo", "02_split_baselines"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
