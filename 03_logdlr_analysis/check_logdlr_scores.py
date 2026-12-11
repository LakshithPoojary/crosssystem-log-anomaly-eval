import numpy as np, sys
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
d = np.load(sys.argv[1]); s = d["target_line_scores"]; y = d["target_y"].astype(int); cats = d["target_cats"]
ws, wsc = d["target_window_starts"], d["target_window_scores"].astype(float)
CUT, W = 3770794, 20
print(f"lines {len(y):,}  anomalies {y.sum():,}  prevalence {y.mean():.4f}")
# 1) independent recomputation of line scores (max over covering windows)
rel = ws - CUT; ls = np.full(len(y), -np.inf)
for k in range(W):
    i = rel + k; ok = (i >= 0) & (i < len(y)); np.maximum.at(ls, i[ok], wsc[ok])
unc = np.isneginf(ls); ls[unc] = wsc.min() - 1
print("uncovered lines:", unc.sum(), "| recomputed == saved:", np.allclose(ls, s))
print(f"line AP {AP(y,s):.4f}   AP(-score) {AP(y,-s):.4f}   ROC-AUC {AUC(y,s):.4f}")
# 2) window level (as in step A: window anomalous if any line anomalous)
wy = np.array([y[r:r+W].any() for r in rel])
print(f"windows {len(wy):,} anomalous {wy.mean():.4f}  window AP {AP(wy,wsc):.4f}  AP(-) {AP(wy,-wsc):.4f}  AUC {AUC(wy,wsc):.4f}")
# 3) alignment check: shift labels by +-1..3 lines; a misalignment would make a shifted version much better
for sh in [-3,-1,1,3]:
    print(f"  labels shifted {sh:+d}: line AP {AP(np.roll(y,sh), s):.4f}")
# 4) score distributions
qn = np.quantile(s[y==0], [.01,.5,.99]); qa = np.quantile(s[y==1], [.01,.5,.99])
print("normal  score q1/50/99:", np.round(qn,2)); print("anomaly score q1/50/99:", np.round(qa,2))
print(f"share of anomaly lines scored below the normal median: {(s[y==1] < qn[1]).mean():.3f}")
# 5) per type (types with >=5 lines): count, median score, share above normal 99th pct, per-type AUC vs normals
print(f"{'type':10s} {'lines':>7s} {'median':>8s} {'>n99%':>6s} {'AUC':>6s}")
n_s = s[y==0]
for c in sorted(set(cats[y==1])):
    m = (cats == c) & (y == 1); n = m.sum()
    if n < 5: continue
    sa = s[m]; auc = AUC(np.r_[np.zeros(len(n_s)), np.ones(n)], np.r_[n_s, sa])
    print(f"{c:10s} {n:7d} {np.median(sa):8.2f} {(sa > qn[2]).mean():6.3f} {auc:6.3f}")
# 6) source side: score spread on TB test (no labels saved) + threshold
print("source window score q50/q99:", np.round(np.quantile(d['source_window_scores'],[.5,.99]),2), " source threshold:", float(d["source_threshold"]))
