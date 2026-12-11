import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== v3: alert-CATEGORY metrics, empty-text fix, weighted vs unweighted LR, few-shot on 10M =====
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

# ---------- run ----------
b_tr, b_te = load3("BGL.log", "bgl")
t_tr, t_te = load3("TB_10M.log", "tb")
ensure_emb([b_tr, b_te, t_tr, t_te])

rows = []
for name, TR, TE in [("BGL -> BGL", b_tr, b_te), ("TB -> TB", t_tr, t_te),
                     ("BGL -> TB", b_tr, t_te), ("TB -> BGL", t_tr, b_te)]:
    for m, fn in METHODS.items():
        rows.append(dict(setting=name, method=m, **all_metrics(TE, fn(TR, TE))))
        print(name, "|", m, "|", {k: rows[-1][k] for k in ["F1", "uniq_F1", "cat_macro_R", "cats_caught", "TNR", "uniq_TNR"]}, flush=True)
res3 = pd.DataFrame(rows); res3.to_csv("results_v3_category.csv", index=False)
_sh("mkdir -p results && cp results_v3_category.csv results/")

# ---------- few-shot on the 10M data: sample LINES (respecting counts) from the target TRAIN period ----------
def sample_lines(TR, k, rng):
    draw = rng.multivariate_hypergeometric(TR.n.values, k)
    S = TR.assign(n=draw); return S[S.n > 0].reset_index(drop=True)

few = []
for name, SRC, TTR, TTE in [("BGL -> TB", b_tr, t_tr, t_te), ("TB -> BGL", t_tr, b_tr, b_te)]:
    N = int(TTR.n.sum())
    for frac in (0.001, 0.01):
        for seed in (0, 1, 2):
            S = sample_lines(TTR, int(N * frac), np.random.default_rng(seed))
            for mode, TR in [("target only", S), ("source + target", pd.concat([SRC, S], ignore_index=True))]:
                for m in ["words 1-NN", "words LR (unweighted)", "MiniLM 1-NN", "MiniLM LR (unweighted)"]:
                    r = all_metrics(TTE, METHODS[m](TR, TTE))
                    few.append(dict(setting=name, frac=frac, seed=seed, mode=mode, method=m,
                                    target_anomaly_lines=int((S.y*S.n).sum()), **r))
            print(f"done {name} frac={frac} seed={seed} ({int((S.y*S.n).sum())} target anomaly lines sampled)", flush=True)
few = pd.DataFrame(few); few.to_csv("results_v3_fewshot.csv", index=False)
_sh("mkdir -p results && cp results_v3_fewshot.csv results/")

print("\n=== MAIN (category-level) ===")
display(res3[["setting","method","F1","uniq_F1","cat_macro_R","cats_caught","TNR","uniq_TNR"]])
print("\n=== FEW-SHOT (mean over 3 seeds) ===")
display(few.groupby(["setting","frac","mode","method"])[["F1","uniq_F1","cat_macro_R","TNR"]].mean().round(3))
