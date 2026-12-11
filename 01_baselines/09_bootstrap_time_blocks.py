import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== Time-block bootstrap: resample CONTIGUOUS blocks of the test period (stricter; respects burstiness) =====
# Needs the session variables (b_tr.. s_te, SCORERS, parse3, HEADER_FIELDS). Re-reads the logs once (~5 min total).
import subprocess, collections
from sklearn.metrics import average_precision_score
K, B, SEED, MIN_LINES = 100, 200, 0, 5          # 100 contiguous blocks per test period, 200 resamples

def load_test_blocks(path, kind, K=100, train_ratio=0.8):
    n = int(subprocess.check_output(["wc", "-l", path]).split()[0]); cut = int(n * train_ratio); nt = n - cut
    C = collections.Counter()
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i < cut or len(line) < 3: continue
            k, c, txt = parse3(line, kind)
            C[(k, c, txt == "", min((i - cut) * K // nt, K - 1))] += 1
    D = pd.DataFrame([(k, c, int(c != "-"), e, b, m) for (k, c, e, b), m in C.items()],
                     columns=["t", "cat", "y", "is_empty", "block", "n"])
    print(f"{kind}: {len(D):,} (message, type, block) rows, {D.n.sum():,} test lines, "
          f"{D[D.y==1].block.nunique()} of {K} blocks contain anomalies", flush=True)
    return D

def exact_flags(s, y, w, frac=0.01):
    u, inv = np.unique(-s, return_inverse=True)
    norm_g = np.bincount(inv, weights=w * (y == 0), minlength=len(u))
    budget = frac * norm_g.sum(); before = np.cumsum(norm_g) - norm_g
    f_g = np.clip((budget - before) / np.where(norm_g > 0, norm_g, 1), 0, 1)
    f_g[(norm_g == 0) & (before < budget)] = 1.0
    return f_g[inv]

def point(y, w, codes, big, s):
    if (w * (y == 1)).sum() == 0 or (w * (y == 0)).sum() == 0: return np.nan, np.nan, np.nan
    ap = average_precision_score(y, s, sample_weight=w)
    fl = exact_flags(s, y, w); aw = w * (y == 1)
    tot = np.bincount(codes, weights=aw, minlength=codes.max() + 1)
    hit = np.bincount(codes, weights=fl * aw, minlength=codes.max() + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = hit[big] / np.where(tot[big] > 0, tot[big], np.nan)
    return ap, (fl * aw).sum() / aw.sum(), (np.nanmean(rec) if np.isfinite(rec).any() else np.nan)

BLK = {"BGL": load_test_blocks("BGL.log", "bgl"), "TB": load_test_blocks("TB_10M.log", "tb"),
       "Spirit": load_test_blocks("Spirit1G.log", "spirit")}
SYS = {"BGL": (b_tr, b_te), "TB": (t_tr, t_te), "Spirit": (s_tr, s_te)}
rng = np.random.default_rng(SEED); rows_tb = []
for tn, D in BLK.items():
    y = D.y.values; w0 = D.n.values.astype(float)
    codes, uniq = pd.factorize(D.cat)
    sizes = D[D.y == 1].groupby("cat").n.sum(); big = np.array([list(uniq).index(c) for c in sizes[sizes >= MIN_LINES].index])
    draws = [np.bincount(rng.integers(0, K, K), minlength=K) for _ in range(B)]          # block multiplicities
    for sn, (S_TR, _) in SYS.items():
        TE = SYS[tn][1]
        for m, fn in SCORERS.items():
            sc = fn(S_TR, TE).astype(float)
            smap = dict(zip(TE.t, sc))                                   # score depends only on the message
            s = np.array([smap[t] for t in D.t]); s[D.is_empty.values] = sc.min() - 1
            p = point(y, w0, codes, big, s)
            bs = np.array([point(y, w0 * d[D.block.values], codes, big, s) for d in draws])
            lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
            r = dict(setting=f"{sn} -> {tn}", method=m,
                     AP_line=round(p[0], 4), AP_lo=round(lo[0], 4), AP_hi=round(hi[0], 4),
                     fa1_R=round(p[1], 4), fa1_R_lo=round(lo[1], 4), fa1_R_hi=round(hi[1], 4),
                     typeR_ge5=round(p[2], 4), typeR_lo=round(lo[2], 4), typeR_hi=round(hi[2], 4))
            rows_tb.append(r); print(r, flush=True)

res_tb = pd.DataFrame(rows_tb); res_tb.to_csv("results_block_bootstrap_ci.csv", index=False)
_sh(f"""mkdir -p results && cp results_block_bootstrap_ci.csv results/""")   # was a notebook "!" line
display(res_tb)
