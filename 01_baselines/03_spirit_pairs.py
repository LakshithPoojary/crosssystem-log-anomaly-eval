import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== Add Spirit: same-system and cross-system pairs with BGL and Thunderbird =====
# Needs the v3 and v4 cells to have run in this session (uses load3, all_metrics, METHODS, SCORERS, threshold_free, ensure_emb).
HEADER_FIELDS["spirit"] = 8          # Spirit uses the same layout as Thunderbird (check the first lines printed earlier)
s_tr, s_te = load3("Spirit1G.log", "spirit")
ensure_emb([s_tr, s_te])             # embeds only the new distinct Spirit messages

pairs = [("Spirit -> Spirit", s_tr, s_te),
         ("BGL -> Spirit", b_tr, s_te), ("Spirit -> BGL", s_tr, b_te),
         ("TB -> Spirit", t_tr, s_te),  ("Spirit -> TB", s_tr, t_te)]

rows_s = []
for name, TR, TE in pairs:
    for m in METHODS:
        fixed = all_metrics(TE, METHODS[m](TR, TE))          # default threshold
        free  = threshold_free(TE, SCORERS[m](TR, TE))       # average precision + recall at 1% false alarms
        r = dict(setting=name, method=m,
                 F1=fixed["F1"], TNR=fixed["TNR"], cat_macro_R=fixed["cat_macro_R"], cats_caught=fixed["cats_caught"],
                 AP_line=free["AP_line"], AP_uniq=free["AP_uniq"],
                 at1pct_R=free["at1pct_R"], at1pct_cats=free["at1pct_cats"], per_cat=fixed["per_cat"])
        rows_s.append(r)
        print(name, "|", m, "|", {k: r[k] for k in ["F1", "cats_caught", "AP_line", "at1pct_R", "at1pct_cats"]}, flush=True)

res_s = pd.DataFrame(rows_s); res_s.to_csv("results_spirit_pairs.csv", index=False)
_sh("mkdir -p results && cp results_spirit_pairs.csv results/")
display(res_s.drop(columns=["per_cat"]))
