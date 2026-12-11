import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== "types caught" counting only types with >= 5 test lines (tiny types make x/27 noisy) =====
# Needs the session variables (b_tr.. s_te, METHODS, SCORERS, all_metrics). If a NameError appears, run resume_state.py first.
MIN_LINES = 5

def percat_exact(TE, s, frac=0.01):
    """per-type recall at exactly `frac` false alarms (tie-aware, same logic as exact_point)"""
    s = s.astype(float).copy(); s[(TE.txt == "").values] = s.min() - 1
    y, w = TE.y.values, TE.n.values.astype(float); base = w * (y == 0); budget = frac * base.sum()
    order = np.argsort(-s); flag = np.zeros(len(s)); used = 0.0; i = 0
    while i < len(order) and used < budget:
        t = s[order[i]]; grp = order[s[order] == t]; need, have = budget - used, base[grp].sum()
        flag[grp] = 1.0 if have <= need else need / have; used += min(have, need); i += len(grp)
    an = TE[y == 1].assign(h=flag[y == 1])
    return an.groupby("cat").apply(lambda d: (d.h * d.n).sum() / d.n.sum(), include_groups=False)

def count_big(per_cat, TE):
    sizes = TE[TE.y == 1].groupby("cat").n.sum(); big = sizes[sizes >= MIN_LINES].index
    pc = pd.Series(per_cat)[big]
    return f"{int((pc >= 0.5).sum())}/{len(big)}", round(float(pc.mean()), 4)

SYS = {"BGL": (b_tr, b_te), "TB": (t_tr, t_te), "Spirit": (s_tr, s_te)}
for name, (_, TE) in SYS.items():
    sizes = TE[TE.y == 1].groupby("cat").n.sum()
    print(f"{name}: {int((sizes >= MIN_LINES).sum())} of {len(sizes)} test types have >= {MIN_LINES} lines")

rows5 = []
for sn, (S_TR, _) in SYS.items():
    for tn, (_, T_TE) in SYS.items():
        for m in METHODS:
            fixed = all_metrics(T_TE, METHODS[m](S_TR, T_TE))
            c_fix, mr_fix = count_big(fixed["per_cat"], T_TE)
            c_fa1, mr_fa1 = count_big(percat_exact(T_TE, SCORERS[m](S_TR, T_TE)).to_dict(), T_TE)
            r = dict(setting=f"{sn} -> {tn}", method=m,
                     default_cats_all=fixed["cats_caught"], default_cats_ge5=c_fix, default_macroR_ge5=mr_fix,
                     fa1_cats_ge5=c_fa1, fa1_macroR_ge5=mr_fa1)
            rows5.append(r); print(r, flush=True)

res5 = pd.DataFrame(rows5); res5.to_csv("results_types_ge5.csv", index=False)
_sh(f"""mkdir -p results && cp results_types_ge5.csv results/""")   # was a notebook "!" line
display(res5)
