import numpy as np, sys
from sklearn.metrics import precision_recall_curve
CUT, W = 3770794, 20
# usage: python logdlr_oracle_f1.py <scores_none.npz> <scores_normal.npz>
paths = sys.argv[1:] or ["Thunderbird-BGL-target_none_scores.npz", "Thunderbird-BGL-target_normal_scores.npz"]
for name, path in zip(["none", "normal"], paths):
    d = np.load(path); y = d["target_y"]; ws = d["target_window_starts"] - CUT; sc = d["target_window_scores"].astype(float)
    wy = np.array([y[r:r+W].any() for r in ws]).astype(int)
    p, r, t = precision_recall_curve(wy, sc); f = 2*p*r/np.maximum(p+r, 1e-12); i = np.nanargmax(f[:-1])
    # same on lines
    s = d["target_line_scores"]; p2, r2, t2 = precision_recall_curve(y, s); f2 = 2*p2*r2/np.maximum(p2+r2,1e-12); j = np.nanargmax(f2[:-1])
    print(f"{name:6s} oracle best-F1 WINDOW: P {p[i]:.3f} R {r[i]:.3f} F1 {f[i]:.3f} | LINE: P {p2[j]:.3f} R {r2[j]:.3f} F1 {f2[j]:.3f}")
