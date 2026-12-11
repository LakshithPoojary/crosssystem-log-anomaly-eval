# ===== Few-shot spread over seeds (BGL <-> TB): mean / min / max per setting (paper: few-shot paragraph, Section 4.2) =====
# Notebook cell 50, unchanged except the input path: it reads results_v3_fewshot.csv written by step 1.
import os, pandas as pd
src = "results_v3_fewshot.csv" if os.path.exists("results_v3_fewshot.csv") else "results/results_v3_fewshot.csv"
few = pd.read_csv(src)
spread = (few.groupby(["setting", "frac", "mode", "method"])
             .agg(F1_mean=("F1", "mean"), F1_min=("F1", "min"), F1_max=("F1", "max"),
                  typeR_mean=("cat_macro_R", "mean"), typeR_sd=("cat_macro_R", "std"),
                  typeR_min=("cat_macro_R", "min"), typeR_max=("cat_macro_R", "max"),
                  TNR_mean=("TNR", "mean"), TNR_min=("TNR", "min"),
                  cats_per_seed=("cats_caught", lambda s: " | ".join(s)))
             .round(3).reset_index())
spread.to_csv("results_fewshot_spread.csv", index=False)
_sh("mkdir -p results && cp results_fewshot_spread.csv results/")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(spread.to_string())
