import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== small BERT-style embedding baseline (all-MiniLM-L6-v2) =====
# Works on DISTINCT messages only (~7k), so it is fast even on CPU.
# (notebook ran: !pip -q install sentence-transformers)  -> install requirements.txt instead
import re, time, subprocess, collections
import numpy as np, pandas as pd, torch
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

HEADER_FIELDS = {"bgl": 9, "tb": 8}

def parse(line, kind):
    parts = line.rstrip("\n").split(" ")
    lab = 0 if parts[0] == "-" else 1
    msg = " ".join(parts[HEADER_FIELDS[kind]:]).lower()
    toks = [t for t in re.split(r"[^a-z0-9]+", msg) if t and not any(c.isdigit() for c in t)]
    return " ".join(sorted(set(toks))), lab, " ".join(toks)   # key (token set), label, readable text (word order kept)

def load_compact2(path, kind, max_lines=None, train_ratio=0.8):
    n = int(subprocess.check_output(["wc", "-l", path]).split()[0])
    if max_lines: n = min(n, max_lines)
    cut = int(n * train_ratio)
    tr, te, rep = collections.Counter(), collections.Counter(), {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= n: break
            if len(line) < 3: continue
            k, y, txt = parse(line, kind)
            rep.setdefault(k, txt)
            (tr if i < cut else te)[(k, y)] += 1
    mk = lambda c: pd.DataFrame([(k, y, m, rep[k]) for (k, y), m in c.items()], columns=["t", "y", "n", "txt"])
    TR, TE = mk(tr), mk(te)
    print(f"{kind}: train {len(TR):,} distinct, test {len(TE):,} distinct", flush=True)
    return TR, TE

def scores(y, p, w):
    TP = (((p == 1) & (y == 1)) * w).sum(); FP = (((p == 1) & (y == 0)) * w).sum()
    FN = (((p == 0) & (y == 1)) * w).sum(); TN = (((p == 0) & (y == 0)) * w).sum()
    P = TP / (TP + FP) if TP + FP else 0.0; R = TP / (TP + FN) if TP + FN else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0; TNR = TN / (TN + FP) if TN + FP else float("nan")
    return round(float(P), 4), round(float(R), 4), round(float(F), 4), round(float(TNR), 4)

b_tr, b_te = load_compact2("BGL.log", "bgl")
t_tr, t_te = load_compact2("TB_10M.log", "tb")

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev)
texts = sorted(set(pd.concat([b_tr.txt, b_te.txt, t_tr.txt, t_te.txt])) - {""})
t0 = time.time()
E = model.encode(texts, batch_size=256, show_progress_bar=True, normalize_embeddings=True)
EMB = dict(zip(texts, E)); ZERO = np.zeros(E.shape[1], dtype=np.float32)
print(f"Embedded {len(texts):,} distinct messages on {dev} in {time.time()-t0:.0f}s")
emb = lambda df: np.vstack([EMB.get(x, ZERO) for x in df.txt])

def pred_emb_1nn(TR, TE):
    g = TR.groupby(["t", "txt"]).apply(lambda d: int((d.y * d.n).sum() >= d.n.sum() / 2), include_groups=False).reset_index(name="y")
    S = emb(TE) @ emb(g).T
    return g.y.values[S.argmax(axis=1)]

def pred_emb_lr(TR, TE):
    if TR.y.nunique() < 2: return np.zeros(len(TE), dtype=int)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(emb(TR), TR.y, sample_weight=TR.n)
    return clf.predict(emb(TE))

rows = []
for name, TR, TE in [("BGL -> BGL (same system)", b_tr, b_te), ("TB -> TB (same system)", t_tr, t_te),
                     ("BGL -> TB (cross system)", b_tr, t_te), ("TB -> BGL (cross system)", t_tr, b_te)]:
    for mname, fn in [("MiniLM 1-NN", pred_emb_1nn), ("MiniLM + LogReg", pred_emb_lr)]:
        p = fn(TR, TE); y = TE.y.values
        P, R, F, TNR = scores(y, p, TE.n.values); uP, uR, uF, uT = scores(y, p, np.ones(len(y)))
        rows.append(dict(setting=name, method=mname, P=P, R=R, F1=F, TNR=TNR, uniq_P=uP, uniq_R=uR, uniq_F1=uF, uniq_TNR=uT))
        print(rows[-1], flush=True)
resB = pd.DataFrame(rows); resB.to_csv("results_10M_minilm.csv", index=False)
resB
