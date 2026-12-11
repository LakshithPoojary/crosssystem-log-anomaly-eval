import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== RESUME: rebuild everything in memory after a Colab restart (no experiments are re-run) =====
# Run this ONE cell after a restart. Takes roughly 10-20 min on CPU (loading 3 logs + embedding). Results CSVs are already on Drive.
import os
# (notebook ran: !pip -q install sentence-transformers)  -> install requirements.txt instead

import re, time, subprocess, collections
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

HEADER_FIELDS = {"bgl": 9, "tb": 8}

def parse3(line, kind):
    parts = line.rstrip("\n").split(" ")
    cat = parts[0]                                   # '-' = normal, otherwise alert category (e.g. VAPI, KERNDTLB)
    msg = " ".join(parts[HEADER_FIELDS[kind]:]).lower()
    toks = [t for t in re.split(r"[^a-z0-9]+", msg) if t and not any(c.isdigit() for c in t)]
    return " ".join(sorted(set(toks))), cat, " ".join(toks)

def load3(path, kind, train_ratio=0.8):
    n = int(subprocess.check_output(["wc", "-l", path]).split()[0]); cut = int(n * train_ratio)
    tr, te, rep = collections.Counter(), collections.Counter(), {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if len(line) < 3: continue
            k, c, txt = parse3(line, kind); rep.setdefault(k, txt)
            (tr if i < cut else te)[(k, c)] += 1
    mk = lambda C: pd.DataFrame([(k, c, int(c != "-"), m, rep[k]) for (k, c), m in C.items()],
                                columns=["t", "cat", "y", "n", "txt"])
    TR, TE = mk(tr), mk(te)
    print(f"{kind}: test anomaly categories = {TE[TE.y==1].groupby('cat').n.sum().sort_values(ascending=False).to_dict()}", flush=True)
    return TR, TE

# ---------- embeddings (reuse the ones from the MiniLM cell if still in memory) ----------
def ensure_emb(dfs):
    global EMB, model
    if "EMB" not in globals(): EMB = {}
    need = sorted(set(pd.concat([d.txt for d in dfs])) - set(EMB) - {""})
    if need:
        if "model" not in globals():
            import torch; from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                        device="cuda" if torch.cuda.is_available() else "cpu")
        E = model.encode(need, batch_size=256, normalize_embeddings=True, show_progress_bar=True)
        EMB.update(zip(need, E))
    return next(iter(EMB.values())).shape[0]

def emb(df):
    d = len(next(iter(EMB.values())))
    return np.vstack([EMB.get(x, np.zeros(d, dtype=np.float32)) for x in df.txt])

# ---------- methods (all return 0/1 per row of TE; empty-text rows forced to normal) ----------
def majority(TR):
    return TR.groupby(["t", "txt"]).apply(lambda d: int((d.y * d.n).sum() >= d.n.sum() / 2),
                                          include_groups=False).reset_index(name="y")

def words_1nn(TR, TE):
    g = majority(TR); vec = CountVectorizer(binary=True, token_pattern=r"[a-z]+")
    A = normalize(vec.fit_transform(g.t).astype(np.float32)); B = normalize(vec.transform(TE.t).astype(np.float32))
    p = g.y.values[np.asarray((B @ A.T).argmax(axis=1)).ravel()]
    p[np.asarray(B.sum(axis=1)).ravel() == 0] = 0; return p

def words_lr(TR, TE, weighted):
    if TR.y.nunique() < 2: return np.zeros(len(TE), dtype=int)
    vec = TfidfVectorizer(token_pattern=r"[a-z]+"); X = vec.fit_transform(TR.t)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(X, TR.y, sample_weight=TR.n if weighted else None)
    p = clf.predict(vec.transform(TE.t)); p[(TE.txt == "").values] = 0; return p

def mini_1nn(TR, TE):
    g = majority(TR); p = g.y.values[(emb(TE) @ emb(g).T).argmax(axis=1)]
    p[(TE.txt == "").values] = 0; return p

def mini_lr(TR, TE, weighted):
    if TR.y.nunique() < 2: return np.zeros(len(TE), dtype=int)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(emb(TR), TR.y, sample_weight=TR.n if weighted else None)
    p = clf.predict(emb(TE)); p[(TE.txt == "").values] = 0; return p

METHODS = {"words 1-NN": words_1nn,
           "words LR (count-weighted)": lambda a, b: words_lr(a, b, True),
           "words LR (unweighted)":     lambda a, b: words_lr(a, b, False),
           "MiniLM 1-NN": mini_1nn,
           "MiniLM LR (count-weighted)": lambda a, b: mini_lr(a, b, True),
           "MiniLM LR (unweighted)":     lambda a, b: mini_lr(a, b, False)}

# ---------- metrics ----------
def prf(y, p, w):
    TP = (((p==1)&(y==1))*w).sum(); FP = (((p==1)&(y==0))*w).sum()
    FN = (((p==0)&(y==1))*w).sum(); TN = (((p==0)&(y==0))*w).sum()
    P = TP/(TP+FP) if TP+FP else 0.0; R = TP/(TP+FN) if TP+FN else 0.0
    return P, R, (2*P*R/(P+R) if P+R else 0.0), (TN/(TN+FP) if TN+FP else float("nan"))

def all_metrics(TE, p):
    y = TE.y.values; P, R, F, TNR = prf(y, p, TE.n.values); _, uR, uF, uT = prf(y, p, np.ones(len(y)))
    an = TE[TE.y == 1].assign(hit=p[TE.y.values == 1])
    per_cat = an.groupby("cat").apply(lambda d: (d.hit * d.n).sum() / d.n.sum(), include_groups=False)  # line recall per category
    return dict(P=round(P,4), R=round(R,4), F1=round(F,4), TNR=round(TNR,4),
                uniq_R=round(uR,4), uniq_F1=round(uF,4), uniq_TNR=round(uT,4),
                cat_macro_R=round(per_cat.mean(),4),
                cats_caught=f"{int((per_cat >= 0.5).sum())}/{len(per_cat)}",
                per_cat={k: round(v, 2) for k, v in per_cat.items()})


#    then report which alert categories are caught at that operating point
from sklearn.metrics import average_precision_score

def score_lr(TR, TE, X_tr, X_te, weighted):
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(X_tr, TR.y, sample_weight=TR.n if weighted else None)
    return clf.predict_proba(X_te)[:, 1]

def words_X(TR, TE):
    vec = TfidfVectorizer(token_pattern=r"[a-z]+"); return vec.fit_transform(TR.t), vec.transform(TE.t)

def score_1nn(sim_to_train, g):
    """similarity to nearest ANOMALOUS training message minus similarity to nearest NORMAL one"""
    a = sim_to_train[:, g.y.values == 1].max(axis=1); n = sim_to_train[:, g.y.values == 0].max(axis=1)
    return np.asarray(a).ravel() - np.asarray(n).ravel()

def words_1nn_score(TR, TE):
    g = majority(TR); vec = CountVectorizer(binary=True, token_pattern=r"[a-z]+")
    A = normalize(vec.fit_transform(g.t).astype(np.float32)); B = normalize(vec.transform(TE.t).astype(np.float32))
    return score_1nn((B @ A.T).toarray(), g)

def mini_1nn_score(TR, TE):
    g = majority(TR); return score_1nn(emb(TE) @ emb(g).T, g)

SCORERS = {
    "words 1-NN": words_1nn_score,
    "words LR (count-weighted)": lambda TR, TE: score_lr(TR, TE, *words_X(TR, TE), True),
    "words LR (unweighted)":     lambda TR, TE: score_lr(TR, TE, *words_X(TR, TE), False),
    "MiniLM 1-NN": mini_1nn_score,
    "MiniLM LR (count-weighted)": lambda TR, TE: score_lr(TR, TE, emb(TR), emb(TE), True),
    "MiniLM LR (unweighted)":     lambda TR, TE: score_lr(TR, TE, emb(TR), emb(TE), False),
}

def thr_at_fpr(s, y, w, fpr=0.01):
    ns, nw = s[y == 0], w[y == 0]
    order = np.argsort(-ns); cum = np.cumsum(nw[order]) / nw.sum()
    k = np.searchsorted(cum, fpr, side="right")          # number of normal lines we may flag
    return ns[order][min(k, len(ns) - 1)]

def threshold_free(TE, s):
    s = s.astype(float).copy(); s[(TE.txt == "").values] = s.min() - 1   # empty text -> most normal
    y, w = TE.y.values, TE.n.values
    ap_line = average_precision_score(y, s, sample_weight=w); ap_uniq = average_precision_score(y, s)
    t = thr_at_fpr(s, y, w, 0.01); p = (s > t).astype(int)
    m = all_metrics(TE, p)
    return dict(AP_line=round(ap_line, 4), AP_uniq=round(ap_uniq, 4),
                at1pct_R=m["R"], at1pct_P=m["P"], at1pct_TNR=m["TNR"],
                at1pct_cat_macro_R=m["cat_macro_R"], at1pct_cats=m["cats_caught"], at1pct_per_cat=m["per_cat"])


# ---------- reload the three systems ----------
HEADER_FIELDS["spirit"] = 8
b_tr, b_te = load3("BGL.log", "bgl")
t_tr, t_te = load3("TB_10M.log", "tb")
s_tr, s_te = load3("Spirit1G.log", "spirit")
ensure_emb([b_tr, b_te, t_tr, t_te, s_tr, s_te])
print("READY: b_tr/b_te, t_tr/t_te, s_tr/s_te, METHODS, SCORERS, all_metrics, threshold_free are loaded")
