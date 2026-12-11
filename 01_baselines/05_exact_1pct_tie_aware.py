import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== Tie-aware operating points: flag EXACTLY 1% (expected value under random tie-breaking) =====
# Fixes a flaw in thr_at_fpr: it flagged only scores strictly ABOVE the cutoff, so when many lines share one score
# (one distinct message can be 100k+ lines) it flagged far less than 1%. Needs the v3 + v4 + Spirit cells (or RESUME).
def exact_point(TE, s, frac=0.01, normals_only=True):
    s = s.astype(float).copy(); s[(TE.txt == "").values] = s.min() - 1
    y, w = TE.y.values, TE.n.values.astype(float)
    base = w * (y == 0) if normals_only else w                 # what the 1% is measured against
    budget = frac * base.sum()
    order = np.argsort(-s); flag = np.zeros(len(s))
    used = 0.0; i = 0
    while i < len(order) and used < budget:
        t = s[order[i]]; grp = order[(s[order] == t)]           # all rows tied at this score
        need, have = budget - used, base[grp].sum()
        f = 1.0 if have <= need else need / have                # fraction of the tied group flagged
        flag[grp] = f; used += min(have, need); i += len(grp)
    tp = (flag * w * (y == 1)).sum(); fp = (flag * w * (y == 0)).sum()
    R = tp / (w * (y == 1)).sum(); P = tp / (tp + fp) if tp + fp else 0.0; FA = fp / (w * (y == 0)).sum()
    an = TE[y == 1].assign(h=flag[y == 1])
    pc = an.groupby("cat").apply(lambda d: (d.h * d.n).sum() / d.n.sum(), include_groups=False)
    return round(R, 4), round(P, 4), round(FA, 4), f"{int((pc >= 0.5).sum())}/{len(pc)}"

SYS = {"BGL": (b_tr, b_te), "TB": (t_tr, t_te), "Spirit": (s_tr, s_te)}
rows_x = []
for sn, (S_TR, S_TE) in SYS.items():
    for tn, (_, T_TE) in SYS.items():
        for m, fn in SCORERS.items():
            s = fn(S_TR, T_TE)
            R1, P1, F1a, C1 = exact_point(T_TE, s, 0.01, normals_only=True)    # exactly 1% false alarms (uses labels: optimistic)
            R2, P2, F2a, C2 = exact_point(T_TE, s, 0.01, normals_only=False)   # top 1% of all lines (alert budget, no labels)
            r = dict(setting=f"{sn} -> {tn}", method=m, fa1_R=R1, fa1_P=P1, fa1_cats=C1,
                     bud_R=R2, bud_P=P2, bud_FA=F2a, bud_cats=C2)
            rows_x.append(r); print(r, flush=True)
res_x = pd.DataFrame(rows_x); res_x.to_csv("results_exact_1pct.csv", index=False)
_sh(f"""mkdir -p results && cp results_exact_1pct.csv results/""")   # was a notebook "!" line
display(res_x)
