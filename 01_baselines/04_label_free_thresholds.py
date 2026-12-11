import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== operating points chosen WITHOUT target labels (cross-system pairs only) =====
# Needs the RESUME cell (or v3 + v4 + Spirit cells) in this session.
# (a) source-calibrated: threshold = 1% false alarms on the SOURCE system's own held-out test period, applied unchanged to the target
# (b) alert budget: flag the top 1% of TARGET lines by score (uses no labels; the false-alarm rate is whatever it turns out to be)
SYS = {"BGL": (b_tr, b_te), "TB": (t_tr, t_te), "Spirit": (s_tr, s_te)}

def at_threshold(TE, s, t):
    s = s.astype(float).copy(); s[(TE.txt == "").values] = s.min() - 1   # same empty-text rule as threshold_free
    m = all_metrics(TE, (s > t).astype(int))
    return m["R"], m["P"], m["TNR"], m["cats_caught"]

rows_t = []
for src_name, (S_TR, S_TE) in SYS.items():
    for tgt_name, (_, T_TE) in SYS.items():
        if src_name == tgt_name: continue
        for m, fn in SCORERS.items():
            s_src = fn(S_TR, S_TE).astype(float)                        # model trained on source train, scored on source test
            t_src = thr_at_fpr(s_src, S_TE.y.values, S_TE.n.values, 0.01)
            s_tgt = fn(S_TR, T_TE).astype(float)                        # same (deterministic) model, scored on target test
            t_bud = thr_at_fpr(s_tgt, np.zeros(len(T_TE), dtype=int), T_TE.n.values, 0.01)  # top 1% of target lines
            Ra, Pa, Ta, Ca = at_threshold(T_TE, s_tgt, t_src)
            Rb, Pb, Tb, Cb = at_threshold(T_TE, s_tgt, t_bud)
            r = dict(setting=f"{src_name} -> {tgt_name}", method=m,
                     srccal_R=Ra, srccal_P=Pa, srccal_FA=round(1 - Ta, 4), srccal_cats=Ca,
                     budget_R=Rb, budget_P=Pb, budget_FA=round(1 - Tb, 4), budget_cats=Cb)
            rows_t.append(r); print(r, flush=True)

res_t = pd.DataFrame(rows_t); res_t.to_csv("results_label_free_thresholds.csv", index=False)
_sh(f"""mkdir -p results && cp results_label_free_thresholds.csv results/""")   # was a notebook "!" line
display(res_t)
