# ===== Cross-system label conflicts: test messages that the SOURCE labels the other way (paper: RQ3, label conflicts) =====
# Notebook cell 62, unchanged except the "!" copy line. Needs all four systems loaded (steps 1, 3, 11).
import pandas as pd
rows_c = []
ALL = {"BGL": (b_tr, b_te), "TB": (t_tr, t_te), "Spirit": (s_tr, s_te), "TB2": (t2_tr, t2_te)}
for sn, (S_TR, _) in ALL.items():
    src_lab = S_TR.groupby("t").apply(lambda d: (d.y * d.n).sum() / d.n.sum(), include_groups=False)  # share anomalous per message
    for tn, (_, T_TE) in ALL.items():
        if sn == tn: continue
        T = T_TE.assign(src_anom=T_TE.t.map(src_lab))                       # NaN = message never seen in source
        seen = T.src_anom.notna()
        a, nrm = T.y == 1, T.y == 0
        rows_c.append(dict(setting=f"{sn} -> {tn}",
            anom_lines=int(T[a].n.sum()),
            anom_seen_in_src=int(T[a & seen].n.sum()),
            anom_seen_as_NORMAL_in_src=int(T[a & seen & (T.src_anom < 0.5)].n.sum()),
            normal_lines=int(T[nrm].n.sum()),
            normal_seen_as_ANOMALY_in_src=int(T[nrm & seen & (T.src_anom >= 0.5)].n.sum()),
            conflicting_messages=int(T[seen & ((a & (T.src_anom < 0.5)) | (nrm & (T.src_anom >= 0.5)))].shape[0])))
res_c = pd.DataFrame(rows_c); res_c.to_csv("results_label_conflicts.csv", index=False)
_sh("mkdir -p results && cp results_label_conflicts.csv results/")
print(res_c.to_string())
