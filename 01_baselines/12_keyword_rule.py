# ===== Keyword rule with the cited keyword list (paper: Table "keyword", Section 4.2) =====
# Notebook cell 47 of crosssys_first_experiment.ipynb, unchanged except the "!" copy line.
# Needs: b_te, t_te, s_te (step 1/3), all_metrics (step 1), exact_point (step 5).
# Substring match, as in Chen et al.'s list: "error" also matches "errors"; the rule needs no training data.
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

LISTS = {"Chen et al. (failed, exception, error)": ["failed", "exception", "error"],
         "+ LogAnomaly (fail)":                    ["fail", "exception", "error"]}

def kw_sub_score(TE, words):
    return np.array([sum(w in str(t) for w in words) for t in TE["txt"]], dtype=float)  # substring match

rows_k2 = []
for lname, words in LISTS.items():
    for name, TE in [("BGL", b_te), ("TB", t_te), ("Spirit", s_te)]:
        s = kw_sub_score(TE, words)
        fixed = all_metrics(TE, (s > 0).astype(int))                  # fixed rule: any keyword -> anomaly
        R1, P1, _, C1 = exact_point(TE, s, 0.01, normals_only=True)   # score = number of keywords, exactly 1% false alarms
        rows_k2.append(dict(list=lname, target=name, F1=fixed["F1"], TNR=fixed["TNR"], cats_caught=fixed["cats_caught"],
                            AP_line=round(average_precision_score(TE.y, s, sample_weight=TE.n), 4),
                            fa1_R=R1, fa1_P=P1, fa1_cats=C1))
        print(rows_k2[-1], flush=True)
res_k2 = pd.DataFrame(rows_k2); res_k2.to_csv("results_keyword_cited.csv", index=False)
_sh("mkdir -p results && cp results_keyword_cited.csv results/")
display(res_k2)
