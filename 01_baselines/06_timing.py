import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== Timing: how long each method takes (CPU now; re-run the same cell on a GPU runtime later) =====
# Needs the v3 + v4 + Spirit cells (or RESUME) in this session.
import time, torch
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, "| GPU:", torch.cuda.get_device_name(0) if dev == "cuda" else "none")

def timed(f, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))

SYS = {"BGL": (b_tr, b_te), "TB": (t_tr, t_te), "Spirit": (s_tr, s_te)}
rows_time = []

# 1) train + predict, same-system, on the de-duplicated data (MiniLM embeddings are cached, so this EXCLUDES embedding time)
for sname, (TR, TE) in SYS.items():
    for m, fn in METHODS.items():
        sec = timed(lambda: fn(TR, TE))
        rows_time.append(dict(step="train+predict (dedup, embeddings cached)", system=sname, method=m, device=dev,
                              train_distinct=len(TR), test_distinct=len(TE), seconds=round(sec, 3),
                              ms_per_test_distinct=round(1000 * sec / len(TE), 3)))
        print(rows_time[-1], flush=True)
    if "kw_score" in globals():
        sec = timed(lambda: kw_score(TE))
        rows_time.append(dict(step="keyword rule (no training)", system=sname, method="keyword rule", device=dev,
                              train_distinct=0, test_distinct=len(TE), seconds=round(sec, 3),
                              ms_per_test_distinct=round(1000 * sec / len(TE), 3)))
        print(rows_time[-1], flush=True)

# 2) MiniLM embedding cost: encode all distinct non-empty test messages of the three systems once
texts = [t for t in dict.fromkeys(pd.concat([b_te.txt, t_te.txt, s_te.txt])) if t]
sec = timed(lambda: model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=False), reps=1)
rows_time.append(dict(step="MiniLM embedding", system="all test sets", method="all-MiniLM-L6-v2", device=dev,
                      train_distinct=0, test_distinct=len(texts), seconds=round(sec, 3),
                      ms_per_test_distinct=round(1000 * sec / len(texts), 3)))
print(rows_time[-1], flush=True)

# 3) Parsing + de-duplication of one raw log (BGL, 4.7M lines), once. This is often the real cost.
sec = timed(lambda: load3("BGL.log", "bgl"), reps=1)
rows_time.append(dict(step="parse + dedup raw log", system="BGL (4,747,963 lines)", method="load3", device="cpu",
                      train_distinct=0, test_distinct=0, seconds=round(sec, 1), ms_per_test_distinct=None))
print(rows_time[-1], flush=True)

res_time = pd.DataFrame(rows_time)
fname = f"results_timing_{dev}.csv"; res_time.to_csv(fname, index=False)
_sh(f"""mkdir -p results && cp {fname} results/""")   # was a notebook "!" line
display(res_time)
