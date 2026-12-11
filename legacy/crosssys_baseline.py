"""
First experiment: simple baselines, same-system vs cross-system
(BGL <-> Thunderbird), chronological split, message-level labels.

Colab usage (CPU runtime is enough; no GPU needed):
  1) Upload this file, or paste it into a cell.
  2) Get the data (see STEP A below), then run:
       !python crosssys_baseline.py --bgl BGL.log --tb TB_2M.log
  3) Results print as a table and are saved to results.csv

Preprocessing follows Yu et al. (ICSE 2024): drop header fields, lowercase,
split on non-letters, drop tokens with digits. Labels: first field '-' = normal,
anything else = anomaly (alert).
DIFFERENCE FROM Yu et al.: their KNN uses Jaccard distance; this script uses
cosine similarity on binary token vectors (much faster in sparse form).
Report this if these numbers are used.

STEP A - data (Loghub, links in github.com/logpai/loghub README -> Zenodo):
  BGL:         download BGL.tar.gz (small), then:  !tar -xzf BGL.tar.gz
  Thunderbird: the archive is very large. Do NOT fully extract it.
               Stream only the first 2,000,000 lines:
               !tar -xzOf Thunderbird.tar.gz | head -n 2000000 > TB_2M.log
"""
import argparse, re, time, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

HEADER_FIELDS = {"bgl": 9, "tb": 8}   # fields before the message text (label..component)
TOKEN = re.compile(r"[a-z]+")

def load(path, kind, max_lines=None):
    labels, texts = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break
            parts = line.rstrip("\n").split(" ")
            if len(parts) < 2:
                continue
            labels.append(0 if parts[0] == "-" else 1)
            msg = " ".join(parts[HEADER_FIELDS[kind]:]).lower()
            toks = [t for t in re.split(r"[^a-z0-9]+", msg) if t and not any(c.isdigit() for c in t)]
            texts.append(" ".join(sorted(set(toks))))   # token SET, as in Yu et al.
    y = np.array(labels)
    print(f"{kind}: {len(y):,} lines, anomalies {y.mean():.2%}", flush=True)
    return texts, y

def chrono_split(texts, y, ratio=0.8):
    k = int(len(y) * ratio)
    return texts[:k], y[:k], texts[k:], y[k:]

def knn1(train_t, train_y, test_t, batch=2000):
    """1-NN on binary token sets via cosine, computed on UNIQUE messages only."""
    tr = pd.DataFrame({"t": train_t, "y": train_y})
    # a token set that appears with both labels gets its majority label
    tr_u = tr.groupby("t")["y"].agg(lambda s: int(s.mean() >= 0.5)).reset_index()
    te_u = pd.Series(test_t).drop_duplicates().tolist()
    vec = CountVectorizer(binary=True, token_pattern=r"[a-z]+")
    A = normalize(vec.fit_transform(tr_u["t"]).astype(np.float32))
    B = normalize(vec.transform(te_u).astype(np.float32))
    zero = np.asarray(B.sum(axis=1)).ravel() == 0          # all tokens unseen in training
    pred_u = np.zeros(len(te_u), dtype=int)
    ylab = tr_u["y"].values
    for s in range(0, len(te_u), batch):
        S = (B[s:s+batch] @ A.T).toarray()
        pred_u[s:s+batch] = ylab[S.argmax(axis=1)]
    pred_u[zero] = 0      # no overlap at all -> default to normal (majority class)
    m = dict(zip(te_u, pred_u))
    exact = set(tr_u["t"])
    leak = np.mean([t in exact for t in test_t])
    return np.array([m[t] for t in test_t]), leak, zero.mean()

def tfidf_lr(train_t, train_y, test_t):
    vec = TfidfVectorizer(token_pattern=r"[a-z]+", min_df=1)
    Xtr = vec.fit_transform(train_t)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(Xtr, train_y)
    return clf.predict(vec.transform(test_t))

def metrics(y, p):
    P, R, F, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    tnr = tn / (tn + fp) if (tn + fp) else float("nan")
    return dict(P=round(P, 4), R=round(R, 4), F1=round(F, 4), TNR=round(tnr, 4))

def run(name, tr_t, tr_y, te_t, te_y, rows):
    t0 = time.time(); p, leak, unseen = knn1(tr_t, tr_y, te_t); t1 = time.time()
    rows.append(dict(setting=name, method="1-NN tokens", **metrics(te_y, p),
                     test_seen_in_train=round(leak, 4), test_all_tokens_unseen=round(unseen, 4),
                     seconds=round(t1 - t0, 1)))
    print(rows[-1], flush=True)
    t0 = time.time(); p = tfidf_lr(tr_t, tr_y, te_t); t1 = time.time()
    rows.append(dict(setting=name, method="TF-IDF + LogReg", **metrics(te_y, p),
                     test_seen_in_train=round(leak, 4), test_all_tokens_unseen=round(unseen, 4),
                     seconds=round(t1 - t0, 1)))
    print(rows[-1], flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bgl", required=True); ap.add_argument("--tb", required=True)
    ap.add_argument("--max_lines", type=int, default=None, help="limit lines per file (for a quick test)")
    a = ap.parse_args()
    bt, by = load(a.bgl, "bgl", a.max_lines)
    tt, ty = load(a.tb, "tb", a.max_lines)
    b_tr_t, b_tr_y, b_te_t, b_te_y = chrono_split(bt, by)
    t_tr_t, t_tr_y, t_te_t, t_te_y = chrono_split(tt, ty)
    rows = []
    run("BGL -> BGL (same system)", b_tr_t, b_tr_y, b_te_t, b_te_y, rows)
    run("TB -> TB (same system)", t_tr_t, t_tr_y, t_te_t, t_te_y, rows)
    run("BGL -> TB (cross system)", b_tr_t, b_tr_y, t_te_t, t_te_y, rows)
    run("TB -> BGL (cross system)", t_tr_t, t_tr_y, b_te_t, b_te_y, rows)
    df = pd.DataFrame(rows); df.to_csv("results.csv", index=False)
    print("\n", df.to_string(index=False))
