import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== v4: threshold-free metrics (needs the v3 cell to have run in this session) =====
# 1) average precision (area under precision-recall curve), line-level and distinct-message level
# 2) "recall at 1% false alarms": pick the threshold where only 1% of normal LINES are flagged,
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

rows4 = []
for name, TR, TE in [("BGL -> BGL", b_tr, b_te), ("TB -> TB", t_tr, t_te),
                     ("BGL -> TB", b_tr, t_te), ("TB -> BGL", t_tr, b_te)]:
    for mname, fn in SCORERS.items():
        r = dict(setting=name, method=mname, **threshold_free(TE, fn(TR, TE)))
        rows4.append(r); print(name, "|", mname, "|", {k: r[k] for k in ["AP_line", "AP_uniq", "at1pct_R", "at1pct_cats"]}, flush=True)
res4 = pd.DataFrame(rows4); res4.to_csv("results_v4_threshold_free.csv", index=False)
_sh("mkdir -p results && cp results_v4_threshold_free.csv results/")
display(res4[["setting", "method", "AP_line", "AP_uniq", "at1pct_P", "at1pct_R", "at1pct_TNR", "at1pct_cat_macro_R", "at1pct_cats"]])
