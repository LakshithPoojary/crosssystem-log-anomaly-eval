"""Line-level evaluation for window models under our protocol (numpy/sklearn only, runs on CPU)."""
import numpy as np
from sklearn.metrics import average_precision_score

def windows_to_lines(starts, scores, n_lines, offset, window_size):
    """line score = max score of any window covering the line; uncovered lines get the minimum score."""
    ls = np.full(n_lines, -np.inf)
    rel = np.asarray(starts) - offset
    for k in range(window_size):
        idx = rel + k
        ok = (idx >= 0) & (idx < n_lines)
        np.maximum.at(ls, idx[ok], np.asarray(scores)[ok])
    ls[np.isneginf(ls)] = np.min(scores) - 1.0
    return ls

def exact_flags(s, y, frac=0.01):
    """fraction flagged per line so that exactly `frac` of NORMAL lines are flagged (ties split evenly)"""
    u, inv = np.unique(-s, return_inverse=True)
    norm_g = np.bincount(inv, weights=(y == 0).astype(float), minlength=len(u))
    budget = frac * norm_g.sum(); before = np.cumsum(norm_g) - norm_g
    f_g = np.clip((budget - before) / np.where(norm_g > 0, norm_g, 1), 0, 1)
    f_g[(norm_g == 0) & (before < budget)] = 1.0
    return f_g[inv]

def type_cov(flag, y, cats, min_lines=5):
    an = y == 1
    cats_a = np.asarray(cats)[an]; fl = flag[an]
    out, big = {}, []
    for c in np.unique(cats_a):
        m = cats_a == c; out[c] = float(fl[m].mean())
        if m.sum() >= min_lines: big.append(c)
    caught = sum(out[c] >= 0.5 for c in big)
    return out, f"{caught}/{len(big)}", (float(np.mean([out[c] for c in big])) if big else float("nan"))

def thr_at_fpr(s, y, frac=0.01):
    """smallest threshold t such that the share of normal lines with score > t is <= frac"""
    sn = np.sort(s[y == 0])[::-1]
    k = int(np.floor(frac * len(sn)))
    return sn[k] if k < len(sn) else sn[-1]

def evaluate(s, y, cats, src_threshold=None):
    s = np.asarray(s, float); y = np.asarray(y, int)
    r = {"lines": int(len(y)), "anomaly_lines": int(y.sum()), "AP_line": round(float(average_precision_score(y, s)), 4)}
    fl = exact_flags(s, y)
    per, c5, mr5 = type_cov(fl, y, cats)
    tp = (fl * y).sum(); fp = (fl * (1 - y)).sum()
    r.update(fa1_R=round(float(tp / y.sum()), 4), fa1_P=round(float(tp / (tp + fp)) if tp + fp else 0.0, 4),
             fa1_cats_ge5=c5, fa1_typeR_ge5=round(mr5, 4), fa1_per_type=per)
    if src_threshold is not None:
        p = (s > src_threshold).astype(float)
        per2, c52, mr52 = type_cov(p, y, cats)
        tp, fp = (p * y).sum(), (p * (1 - y)).sum()
        r.update(srccal_R=round(float(tp / y.sum()), 4), srccal_P=round(float(tp / (tp + fp)) if tp + fp else 0.0, 4),
                 srccal_FA=round(float(fp / (1 - y).sum()), 4), srccal_cats_ge5=c52, srccal_typeR_ge5=round(mr52, 4))
    return r
