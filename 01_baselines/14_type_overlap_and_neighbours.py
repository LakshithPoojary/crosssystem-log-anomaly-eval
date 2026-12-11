# ===== Diagnostics behind RQ3 ("when transfer works") and the false-alarm discussion. Prints only; no CSV. =====
# Notebook cells 38, 39, 59, 60, 61 and 26, merged in that order. Changes from the notebook:
#   * cell 38 printed res_s.loc[29, "per_cat"] (a row index valid only in that session); here the Spirit -> TB
#     row is selected by name instead;
#   * cell 26 used the older function pred_emb_1nn; here the same method is mini_1nn from step 1.
# Needs: b_/t_/s_ train/test (steps 1, 3), t2_tr/t2_te (step 11), emb, majority, mini_1nn (step 1), res_s (step 3).
import re
import numpy as np, pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
pd.set_option("display.max_colwidth", 90); pd.set_option("display.width", 250)
strip = lambda c: re.sub(r"^[NR]_", "", c)
fam = lambda c: re.sub(r"\d+$", "", re.sub(r"^[NR]_", "", c)).split("_")[0]

def overlap(pairs, key, label):
    for name, TR, TE in pairs:
        src = {key(c) for c in TR.loc[TR.y == 1, "cat"]}
        tgt = TE[TE.y == 1].groupby("cat").n.sum()
        shared = [c for c in tgt.index if key(c) in src]
        print(f"{name}: shared {label} {sorted({key(c) for c in shared})} -> {tgt[shared].sum()}/{tgt.sum()} test anomaly lines")

print("\n===== 1) anomaly types shared by name (exact) =====")
overlap([("TB -> Spirit", t_tr, s_te), ("Spirit -> TB", s_tr, t_te), ("BGL -> Spirit", b_tr, s_te),
         ("Spirit -> BGL", s_tr, b_te), ("BGL -> TB", b_tr, t_te), ("TB -> BGL", t_tr, b_te)], lambda c: c, "types")
row = res_s[(res_s.setting.str.replace(" ", "") == "Spirit->TB")]
if len(row): print("Spirit -> TB, per-type recall of each method:\n", row[["method", "per_cat"]].to_string())

print("\n===== 2) types shared after removing the N_/R_ prefix =====")
print("Spirit TRAIN types:", s_tr.loc[s_tr.y == 1].groupby("cat").n.sum().sort_values(ascending=False).head(30).to_dict())
for name, TR in [("TB train", t_tr), ("TB2 train", t2_tr)]:
    print(name, "anomaly types:", TR[TR.y == 1].groupby("cat").n.sum().sort_values(ascending=False).to_dict())
overlap([("Spirit -> TB", s_tr, t_te), ("TB -> Spirit", t_tr, s_te), ("TB2 -> Spirit", t2_tr, s_te),
         ("TB -> TB2", t_tr, t2_te), ("TB2 -> TB", t2_tr, t_te)], strip, "types")

print("\n===== 3) shared type FAMILIES (prefix and trailing digits removed; paper: family table) =====")
overlap([("TB -> Spirit", t_tr, s_te), ("TB2 -> Spirit", t2_tr, s_te), ("BGL -> Spirit", b_tr, s_te),
         ("Spirit -> TB", s_tr, t_te), ("Spirit -> TB2", s_tr, t2_te), ("TB -> TB2", t_tr, t2_te),
         ("TB2 -> TB", t2_tr, t_te), ("Spirit -> BGL", s_tr, b_te), ("TB -> BGL", t_tr, b_te),
         ("TB2 -> BGL", t2_tr, b_te)], fam, "families")

print("\n===== 4) TB VAPI test messages and their nearest Spirit training message (MiniLM cosine) =====")
v = t_te[(t_te.y == 1) & (t_te.cat == "VAPI")].sort_values("n", ascending=False).head(5)
S = cosine_similarity(emb(v), emb(s_tr))
for i, (_, r) in enumerate(v.iterrows()):
    j = S[i].argmax(); nb = s_tr.iloc[j]
    print(f"\nVAPI ({r['n']} lines): {r['txt'][:200]}")
    print(f"  nearest Spirit train [{nb['cat']}, y={nb['y']}, sim {S[i, j]:.2f}]: {nb['txt'][:200]}")
for c in ["R_HDA_STAT", "R_HDA_NR"]:
    ex = s_tr[s_tr.cat == c].sort_values("n", ascending=False)
    if len(ex): print(f"\n{c} example ({ex.iloc[0]['n']} lines):", ex.iloc[0]["txt"][:200])

print("\n===== 5) largest Spirit test anomalies: nearest message overall and nearest ANOMALY in TB / TB2 training =====")
v = s_te[s_te.y == 1].sort_values("n", ascending=False).head(5)
for SRC_name, SRC in [("TB", t_tr), ("TB2", t2_tr)]:
    S = cosine_similarity(emb(v), emb(SRC)); an = (SRC.y == 1).values
    print(f"\n---------- source: {SRC_name} ----------")
    for i, (_, r) in enumerate(v.iterrows()):
        j = S[i].argmax(); ja = np.where(an)[0][S[i, an].argmax()]
        print(f"\nSpirit {r['cat']} ({r['n']} lines): {r['txt'][:90]}")
        print(f"   nearest overall : [{SRC.iloc[j]['cat']}, sim {S[i, j]:.2f}] {SRC.iloc[j]['txt'][:90]}")
        print(f"   nearest anomaly : [{SRC.iloc[ja]['cat']}, sim {S[i, ja]:.2f}] {SRC.iloc[ja]['txt'][:90]}")

print("\n===== 6) BGL same-system MiniLM 1-NN: the 8 largest false-alarm messages and their nearest training message =====")
TE = b_te.copy(); TE["p"] = mini_1nn(b_tr, b_te)
fp = TE[(TE.p == 1) & (TE.y == 0)].sort_values("n", ascending=False).head(8).copy()
if len(fp) == 0:
    print("no false alarms")
else:
  g = majority(b_tr)
  fp["nearest_training_msg"] = g.txt.values[(emb(fp) @ emb(g).T).argmax(axis=1)]
  fp["nearest_training_label"] = g.y.values[(emb(fp) @ emb(g).T).argmax(axis=1)]
  print(fp[["txt", "n", "nearest_training_msg", "nearest_training_label"]].to_string())
