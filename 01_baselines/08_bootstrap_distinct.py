import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== bootstrap 95% confidence intervals (resampling DISTINCT test messages with their line counts) =====
# Model is trained once per pair/method; only the test set is resampled. Needs the session variables (or RESUME).
# Caveat: this captures uncertainty over which messages/templates appear, NOT temporal burstiness
# (a time-block bootstrap would be stricter; lines were de-duplicated, so order is not kept).
from sklearn.metrics import average_precision_score
B, SEED, MIN_LINES = 200, 0, 5

def exact_flags(s, y, w, frac=0.01):
    """fraction flagged per row so that exactly `frac` of normal LINES are flagged (ties split evenly)"""
    u, inv = np.unique(-s, return_inverse=True)                  # groups of equal score, highest score first
    norm_g = np.bincount(inv, weights=w * (y == 0), minlength=len(u))
    budget = frac * norm_g.sum(); cum = np.cumsum(norm_g); before = cum - norm_g
    f_g = np.clip((budget - before) / np.where(norm_g > 0, norm_g, 1), 0, 1)
    f_g[(norm_g == 0) & (before < budget)] = 1.0                 # anomaly-only groups above the cut are fully flagged
    return f_g[inv]

def point(TE_y, TE_w, cat_codes, big_codes, s):
    pos = (TE_y == 1) & (TE_w > 0)
    if pos.sum() == 0 or ((TE_y == 0) & (TE_w > 0)).sum() == 0: return np.nan, np.nan, np.nan
    ap = average_precision_score(TE_y, s, sample_weight=TE_w)
    fl = exact_flags(s, TE_y, TE_w)
    an_w = TE_w * (TE_y == 1)
    R = (fl * an_w).sum() / an_w.sum()
    tot = np.bincount(cat_codes, weights=an_w, minlength=cat_codes.max() + 1)
    hit = np.bincount(cat_codes, weights=fl * an_w, minlength=cat_codes.max() + 1)
    rec = hit[big_codes] / np.where(tot[big_codes] > 0, tot[big_codes], np.nan)
    return ap, R, np.nanmean(rec)

SYS = {"BGL": (b_tr, b_te), "TB": (t_tr, t_te), "Spirit": (s_tr, s_te)}
rng = np.random.default_rng(SEED); rows_b = []
for sn, (S_TR, _) in SYS.items():
    for tn, (_, TE) in SYS.items():
        y = TE.y.values; w = TE.n.values.astype(float)
        codes, uniq = pd.factorize(TE.cat)                       # '-' gets a code too but has no anomaly weight
        sizes = TE[TE.y == 1].groupby("cat").n.sum()
        big = np.array([list(uniq).index(c) for c in sizes[sizes >= MIN_LINES].index])
        idx_draws = [rng.integers(0, len(TE), len(TE)) for _ in range(B)]   # same resamples for every method
        for m, fn in SCORERS.items():
            s = fn(S_TR, TE).astype(float); s[(TE.txt == "").values] = s.min() - 1
            p_ap, p_R, p_mr = point(y, w, codes, big, s)
            bs = np.array([point(y, w * np.bincount(ix, minlength=len(TE)), codes, big, s) for ix in idx_draws])
            lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
            r = dict(setting=f"{sn} -> {tn}", method=m,
                     AP_line=round(p_ap, 4), AP_lo=round(lo[0], 4), AP_hi=round(hi[0], 4),
                     fa1_R=round(p_R, 4), fa1_R_lo=round(lo[1], 4), fa1_R_hi=round(hi[1], 4),
                     fa1_typeR_ge5=round(p_mr, 4), typeR_lo=round(lo[2], 4), typeR_hi=round(hi[2], 4))
            rows_b.append(r); print(r, flush=True)

res_b = pd.DataFrame(rows_b); res_b.to_csv("results_bootstrap_ci.csv", index=False)
_sh(f"""mkdir -p results && cp results_bootstrap_ci.csv results/""")   # was a notebook "!" line
display(res_b)
