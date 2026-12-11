import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== Second Thunderbird window (NeuralLog's Thunderbird10M.log, starts May 2006; ours starts Nov 2005) =====
# Needs the session variables. Extracts ~1.6 GB, loads it, embeds new messages, runs all pairs that involve TB2.
import os as _os
if not _os.path.exists("Thunderbird10M.log"):              # extract once from the NeuralLog archive
    _sh("unzip -o -j NeuralLog.zip data/raw/Thunderbird10M.log -d . > /dev/null")
_sh("wc -l Thunderbird10M.log")
from sklearn.metrics import average_precision_score
MIN_LINES = 5
t2_tr, t2_te = load3("Thunderbird10M.log", "tb")          # same layout as TB
ensure_emb([t2_tr, t2_te])

def exact_flags(s, y, w, frac=0.01):
    u, inv = np.unique(-s, return_inverse=True)
    norm_g = np.bincount(inv, weights=w * (y == 0), minlength=len(u))
    budget = frac * norm_g.sum(); before = np.cumsum(norm_g) - norm_g
    f_g = np.clip((budget - before) / np.where(norm_g > 0, norm_g, 1), 0, 1)
    f_g[(norm_g == 0) & (before < budget)] = 1.0
    return f_g[inv]

def eval_scores(TE, s):
    s = s.astype(float).copy(); s[(TE.txt == "").values] = s.min() - 1
    y, w = TE.y.values, TE.n.values.astype(float); aw = w * (y == 1)
    fl = exact_flags(s, y, w)
    an = TE[y == 1].assign(h=fl[y == 1])
    pc = an.groupby("cat").apply(lambda d: (d.h * d.n).sum() / d.n.sum(), include_groups=False)
    sizes = an.groupby("cat").n.sum(); big = sizes[sizes >= MIN_LINES].index
    return dict(AP_line=round(average_precision_score(y, s, sample_weight=w), 4),
                fa1_R=round((fl * aw).sum() / aw.sum(), 4),
                fa1_cats_ge5=f"{int((pc[big] >= 0.5).sum())}/{len(big)}",
                fa1_typeR_ge5=round(float(pc[big].mean()), 4) if len(big) else float("nan"))

ALL = {"BGL": (b_tr, b_te), "TB": (t_tr, t_te), "Spirit": (s_tr, s_te), "TB2": (t2_tr, t2_te)}
pairs = [("TB2", "TB2"), ("TB", "TB2"), ("TB2", "TB"), ("BGL", "TB2"), ("TB2", "BGL"), ("Spirit", "TB2"), ("TB2", "Spirit")]
rows_t2 = []
for sn, tn in pairs:
    S_TR, T_TE = ALL[sn][0], ALL[tn][1]
    for m in METHODS:
        fixed = all_metrics(T_TE, METHODS[m](S_TR, T_TE))
        r = dict(setting=f"{sn} -> {tn}", method=m, F1=fixed["F1"], TNR=fixed["TNR"], cats_all=fixed["cats_caught"],
                 **eval_scores(T_TE, SCORERS[m](S_TR, T_TE)), per_cat=fixed["per_cat"])
        rows_t2.append(r); print({k: v for k, v in r.items() if k != "per_cat"}, flush=True)

res_t2 = pd.DataFrame(rows_t2); res_t2.to_csv("results_tb2_pairs.csv", index=False)
_sh(f"""mkdir -p results && cp results_tb2_pairs.csv results/""")   # was a notebook "!" line
display(res_t2.drop(columns=["per_cat"]))
