import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== Memory-efficient version: stores each distinct (message, label) once, with a count =====
import re, time, subprocess, collections
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

HEADER_FIELDS = {"bgl": 9, "tb": 8}

def tokset(line, kind):
    parts = line.rstrip("\n").split(" ")
    lab = 0 if parts[0] == "-" else 1
    msg = " ".join(parts[HEADER_FIELDS[kind]:]).lower()
    toks = {t for t in re.split(r"[^a-z0-9]+", msg) if t and not any(c.isdigit() for c in t)}
    return " ".join(sorted(toks)), lab

def load_compact(path, kind, max_lines=None, train_ratio=0.8):
    n = int(subprocess.check_output(["wc", "-l", path]).split()[0])
    if max_lines: n = min(n, max_lines)
    cut = int(n * train_ratio)
    tr, te = collections.Counter(), collections.Counter()
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= n: break
            if len(line) < 3: continue
            (tr if i < cut else te)[tokset(line, kind)] += 1
    def to_df(c):
        return pd.DataFrame([(t, y, k) for (t, y), k in c.items()], columns=["t", "y", "n"])
    TR, TE = to_df(tr), to_df(te)
    print(f"{kind}: {n:,} lines | train {TR.n.sum():,} lines -> {len(TR):,} distinct | "
          f"test {TE.n.sum():,} lines -> {len(TE):,} distinct | test anomaly lines {TE[TE.y==1].n.sum():,} "
          f"({TE[TE.y==1].t.nunique()} distinct anomaly messages)", flush=True)
    return TR, TE

def predict_1nn(TR, TE, batch=2000):
    g = TR.groupby("t").apply(lambda d: int((d.y * d.n).sum() >= (d.n.sum() / 2)), include_groups=False).reset_index(name="y")
    vec = CountVectorizer(binary=True, token_pattern=r"[a-z]+")
    A = normalize(vec.fit_transform(g.t).astype(np.float32))
    B = normalize(vec.transform(TE.t).astype(np.float32))
    pred = np.zeros(len(TE), dtype=int)
    for s in range(0, len(TE), batch):
        S = (B[s:s+batch] @ A.T).toarray()
        pred[s:s+batch] = g.y.values[S.argmax(axis=1)]
    pred[np.asarray(B.sum(axis=1)).ravel() == 0] = 0
    return pred

def predict_lr(TR, TE):
    vec = TfidfVectorizer(token_pattern=r"[a-z]+")
    X = vec.fit_transform(TR.t)
    if TR.y.nunique() < 2: return np.zeros(len(TE), dtype=int)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(X, TR.y, sample_weight=TR.n)
    return clf.predict(vec.transform(TE.t))

def scores(y, p, w):
    tp = ((p == 1) & (y == 1)) * w; fp = ((p == 1) & (y == 0)) * w
    fn = ((p == 0) & (y == 1)) * w; tn = ((p == 0) & (y == 0)) * w
    TP, FP, FN, TN = tp.sum(), fp.sum(), fn.sum(), tn.sum()
    P = TP / (TP + FP) if TP + FP else 0.0; R = TP / (TP + FN) if TP + FN else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0; TNR = TN / (TN + FP) if TN + FP else float("nan")
    return round(P, 4), round(R, 4), round(F, 4), round(TNR, 4)

def evaluate(name, TR, TE, rows):
    seen = set(TR.t)
    leak = TE[TE.t.isin(seen)].n.sum() / TE.n.sum()
    for mname, fn in [("1-NN tokens", predict_1nn), ("TF-IDF + LogReg", predict_lr)]:
        t0 = time.time(); p = fn(TR, TE); sec = round(time.time() - t0, 1)
        y = TE.y.values
        P, R, F, TNR = scores(y, p, TE.n.values)            # every log line counts
        uP, uR, uF, uTNR = scores(y, p, np.ones(len(y)))     # each distinct message counts once
        rows.append(dict(setting=name, method=mname, P=P, R=R, F1=F, TNR=TNR,
                         uniq_P=uP, uniq_R=uR, uniq_F1=uF, uniq_TNR=uTNR,
                         test_seen_in_train=round(leak, 4), seconds=sec))
        print(rows[-1], flush=True)

# ===== Run on real data: all of BGL + 10M Thunderbird =====
b_tr, b_te = load_compact("BGL.log", "bgl")
t_tr, t_te = load_compact("TB_10M.log", "tb")
rows = []
evaluate("BGL -> BGL (same system)", b_tr, b_te, rows)
evaluate("TB -> TB (same system)",   t_tr, t_te, rows)
evaluate("BGL -> TB (cross system)", b_tr, t_te, rows)
evaluate("TB -> BGL (cross system)", t_tr, b_te, rows)
res10 = pd.DataFrame(rows)
res10.to_csv("results_10M_unique.csv", index=False)
res10[["setting", "method", "P", "R", "F1", "TNR", "uniq_P", "uniq_R", "uniq_F1", "test_seen_in_train", "seconds"]]
