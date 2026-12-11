"""Runs the simple-baseline experiments in the order they were run for the paper, in ONE shared namespace
(the scripts were notebook cells: later ones reuse functions and data loaded by earlier ones).

Run from the folder that holds BGL.log, TB_10M.log, Spirit1G.log and NeuralLog.zip:
    python /path/to/01_baselines/run_all.py            # all steps
    python /path/to/01_baselines/run_all.py 1 2 5      # only some steps (1 must come first in a fresh run)
Each step writes its results_*.csv to the current folder and copies it to ./results/.
Expect hours on CPU for the full set (loading three logs and embedding distinct messages dominate).
"""
import os, sys, time, runpy
HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["01_v3_category_and_fewshot.py", "02_v4_threshold_free.py", "03_spirit_pairs.py",
         "04_label_free_thresholds.py", "05_exact_1pct_tie_aware.py", "06_timing.py", "07_types_ge5.py",
         "08_bootstrap_distinct.py", "09_bootstrap_time_blocks.py", "10_fewshot_spirit.py", "11_tb2_pairs.py",
         "12_keyword_rule.py", "13_fewshot_spread.py", "14_type_overlap_and_neighbours.py", "15_label_conflicts.py"]
pick = [int(a) for a in sys.argv[1:]] or range(1, len(STEPS) + 1)
ns = {"__name__": "__main__"}
try:                                    # the scripts were notebook cells and call display(); outside Jupyter, print instead
    from IPython.display import display as _display
except ImportError:
    def _display(x):
        print(x.to_string() if hasattr(x, "to_string") else x, flush=True)
ns["display"] = _display
os.makedirs("results", exist_ok=True)
for k in pick:
    f = STEPS[k - 1]; t0 = time.time(); print(f"\n===== step {k}: {f} =====", flush=True)
    code = compile(open(os.path.join(HERE, f)).read(), f, "exec"); exec(code, ns)
    print(f"===== step {k} done in {(time.time()-t0)/60:.1f} min =====", flush=True)
