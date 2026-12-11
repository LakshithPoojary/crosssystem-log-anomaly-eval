# Notebook cell 40: an EARLIER keyword rule with a longer, self-chosen list of 18 words (whole-word match).
# NOT used in the paper; the paper uses the cited list (01_baselines/12_keyword_rule.py). Kept for the record.
# Needs the shared state of steps 1-3 (b_te, t_te, s_te, all_metrics, threshold_free).
import numpy as np, pandas as pd

# Fixed list chosen BEFORE looking at keyword results (stated in the paper; not tuned).
KW = ["error", "errors", "fail", "failed", "failure", "fatal", "panic", "critical",
      "exception", "timeout", "abort", "aborted", "unable", "cannot", "denied",
      "refused", "corrupt", "killed"]

def kw_score(TE):
    return np.array([sum(w in set(str(t).split()) for w in KW) for t in TE["txt"]], dtype=float)

rows_kw = []
for name, TE in [("BGL", b_te), ("TB", t_te), ("Spirit", s_te)]:
    s = kw_score(TE)
    fixed = all_metrics(TE, (s > 0).astype(int))   # rule: any keyword -> anomaly
    free  = threshold_free(TE, s)                  # score = number of keywords
    r = dict(target=name, method="keyword rule (no training)",
             F1=fixed["F1"], TNR=fixed["TNR"], cat_macro_R=fixed["cat_macro_R"],
             cats_caught=fixed["cats_caught"], AP_line=free["AP_line"], AP_uniq=free["AP_uniq"],
             at1pct_R=free["at1pct_R"], at1pct_cats=free["at1pct_cats"], per_cat=fixed["per_cat"])
    rows_kw.append(r)
    print(name, {k: r[k] for k in ["F1", "TNR", "cats_caught", "AP_line", "at1pct_R", "at1pct_cats"]})

res_kw = pd.DataFrame(rows_kw); res_kw.to_csv("results_keyword_baseline.csv", index=False)
print(res_kw.drop(columns=["per_cat"]).to_string())