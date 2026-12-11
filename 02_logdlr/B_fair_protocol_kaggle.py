import os; os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # ONE GPU only (two GPUs made Lightning use DDP)
# ===== LogDLR step B on KAGGLE, built to run unattended with "Save Version -> Save & Run All (Commit)". =====
# Settings: Accelerator = GPU T4 x2, Internet = ON.
# EVERY line printed (including errors) is also saved, time-stamped, to /kaggle/working/RUN_FULL_LOG.txt
# What this version adds (training settings are unchanged):
#   * every line the script prints is echoed to the notebook output AND to /kaggle/working/logdlr_B_<tag>.log
#   * a [watch] status line every 5 min (elapsed time, minutes since last output, GPU use, CPU use)
#   * a checkpoint after every epoch in /kaggle/working/ckpt_<tag>
#   * a watchdog: if there is no output for 20 min AND the process used almost no CPU AND the GPU is idle,
#     the run is treated as hung, killed and restarted; it resumes from the last epoch checkpoint (max 3 restarts)
#   * progress lines during the final scoring ([score] batch N)
SRC, TGT, TARGET_FILTER = "Thunderbird", "BGL", "none"
STALL_MIN, STATUS_MIN, MAX_RESTARTS = 20, 5, 3

# ---------- full log: EVERYTHING this cell prints (setup, downloads, pip, training, errors) also goes to a file ----------
import sys, time, traceback, os
FULL_LOG = "/kaggle/working/RUN_FULL_LOG.txt"
class _Tee:
    def __init__(self, stream, f): self.stream, self.f, self.bol = stream, f, True
    def write(self, s):
        try: self.stream.write(s)
        except Exception: pass
        for part in s.splitlines(True):
            if self.bol: self.f.write(time.strftime("%H:%M:%S "))
            self.f.write(part); self.bol = part.endswith("\n")
        self.f.flush(); os.fsync(self.f.fileno())
        return len(s)
    def flush(self):
        try: self.stream.flush()
        except Exception: pass
        self.f.flush()
    def __getattr__(self, a): return getattr(self.stream, a)
_full = open(FULL_LOG, "a", buffering=1)
if not isinstance(sys.stdout, _Tee): sys.stdout = _Tee(sys.stdout, _full)
if not isinstance(sys.stderr, _Tee): sys.stderr = _Tee(sys.stderr, _full)
print(f"===== cell started {time.strftime('%Y-%m-%d %H:%M:%S')} =====", flush=True)
_ok = False
try:
    import os, subprocess, sys, time, threading, queue, json
    W = "/kaggle/working"; os.chdir(W)
    def sh(cmd):
        print(">>", cmd, flush=True)
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout: print(line.rstrip("\n"), flush=True)
        if p.wait(): raise SystemExit(f"command failed (exit {p.returncode}): {cmd}")
    import torch; print("GPU:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    # 1) data, straight from Zenodo (Loghub record 8196385). Thunderbird: only the first 10,000,000 lines are kept.
    os.makedirs("data", exist_ok=True)
    if not os.path.exists("data/BGL.log"):
        sh("curl -sL -o BGL.zip 'https://zenodo.org/records/8196385/files/BGL.zip?download=1' && unzip -o -j BGL.zip '*BGL.log' -d data && rm BGL.zip")
    if not os.path.exists("data/TB_10M.log"):
        sh("curl -sL 'https://zenodo.org/records/8196385/files/Thunderbird.tar.gz?download=1' | tar -xzO --wildcards '*Thunderbird.log' | head -n 10000000 > data/TB_10M.log || true")
    sh("wc -l data/BGL.log data/TB_10M.log")   # expect 4747963 and 10000000

    # 2) code + the same patches as on Colab
    if not os.path.exists("LogDLR"):
        sh("git clone -q https://github.com/yingsw79/LogDLR.git LogDLR")
    sh("pip -q install lightning sentence-transformers")
    os.makedirs("LogDLR/gensim", exist_ok=True)
    open("LogDLR/gensim/__init__.py", "w").write("")
    open("LogDLR/gensim/utils.py", "w").write('import re\nPAT_ALPHABETIC = re.compile(r"(((?![\\d])\\w)+)", re.UNICODE)\ndef simple_preprocess(doc, deacc=False, min_len=2, max_len=15):\n    return [m.group() for m in PAT_ALPHABETIC.finditer(doc.lower())\n            if min_len <= len(m.group()) <= max_len and not m.group().startswith("_")]\n')
    for d, f in [("Thunderbird", "TB_10M.log"), ("BGL", "BGL.log")]:
        p = f"LogDLR/dataset/{d}/{d}.log"
        if os.path.lexists(p): os.remove(p)
        os.symlink(f"{W}/data/{f}", p)
    for f in ["single_system.py", "cross_system.py"]:              # same patch as on Colab
        q = f"LogDLR/{f}"; t = open(q).read().replace("torch.load(model_path)", "torch.load(model_path, weights_only=False)"); open(q, "w").write(t)

    open("LogDLR/fair_eval.py", "w").write('"""Line-level evaluation for window models under our protocol (numpy/sklearn only, runs on CPU)."""\nimport numpy as np\nfrom sklearn.metrics import average_precision_score\n\ndef windows_to_lines(starts, scores, n_lines, offset, window_size):\n    """line score = max score of any window covering the line; uncovered lines get the minimum score."""\n    ls = np.full(n_lines, -np.inf)\n    rel = np.asarray(starts) - offset\n    for k in range(window_size):\n        idx = rel + k\n        ok = (idx >= 0) & (idx < n_lines)\n        np.maximum.at(ls, idx[ok], np.asarray(scores)[ok])\n    ls[np.isneginf(ls)] = np.min(scores) - 1.0\n    return ls\n\ndef exact_flags(s, y, frac=0.01):\n    """fraction flagged per line so that exactly `frac` of NORMAL lines are flagged (ties split evenly)"""\n    u, inv = np.unique(-s, return_inverse=True)\n    norm_g = np.bincount(inv, weights=(y == 0).astype(float), minlength=len(u))\n    budget = frac * norm_g.sum(); before = np.cumsum(norm_g) - norm_g\n    f_g = np.clip((budget - before) / np.where(norm_g > 0, norm_g, 1), 0, 1)\n    f_g[(norm_g == 0) & (before < budget)] = 1.0\n    return f_g[inv]\n\ndef type_cov(flag, y, cats, min_lines=5):\n    an = y == 1\n    cats_a = np.asarray(cats)[an]; fl = flag[an]\n    out, big = {}, []\n    for c in np.unique(cats_a):\n        m = cats_a == c; out[c] = float(fl[m].mean())\n        if m.sum() >= min_lines: big.append(c)\n    caught = sum(out[c] >= 0.5 for c in big)\n    return out, f"{caught}/{len(big)}", (float(np.mean([out[c] for c in big])) if big else float("nan"))\n\ndef thr_at_fpr(s, y, frac=0.01):\n    """smallest threshold t such that the share of normal lines with score > t is <= frac"""\n    sn = np.sort(s[y == 0])[::-1]\n    k = int(np.floor(frac * len(sn)))\n    return sn[k] if k < len(sn) else sn[-1]\n\ndef evaluate(s, y, cats, src_threshold=None):\n    s = np.asarray(s, float); y = np.asarray(y, int)\n    r = {"lines": int(len(y)), "anomaly_lines": int(y.sum()), "AP_line": round(float(average_precision_score(y, s)), 4)}\n    fl = exact_flags(s, y)\n    per, c5, mr5 = type_cov(fl, y, cats)\n    tp = (fl * y).sum(); fp = (fl * (1 - y)).sum()\n    r.update(fa1_R=round(float(tp / y.sum()), 4), fa1_P=round(float(tp / (tp + fp)) if tp + fp else 0.0, 4),\n             fa1_cats_ge5=c5, fa1_typeR_ge5=round(mr5, 4), fa1_per_type=per)\n    if src_threshold is not None:\n        p = (s > src_threshold).astype(float)\n        per2, c52, mr52 = type_cov(p, y, cats)\n        tp, fp = (p * y).sum(), (p * (1 - y)).sum()\n        r.update(srccal_R=round(float(tp / y.sum()), 4), srccal_P=round(float(tp / (tp + fp)) if tp + fp else 0.0, 4),\n                 srccal_FA=round(float(fp / (1 - y).sum()), 4), srccal_cats_ge5=c52, srccal_typeR_ge5=round(mr52, 4))\n    return r\n')
    open("LogDLR/fair_logdlr.py", "w").write('"""LogDLR under our protocol (step B). The LogDLR MODEL and TRAINING settings are the repo\'s, unchanged.\nChanged (the protocol only):\n  1. chronological 80/20 split per system; windows never straddle the cut, so train and test share no lines;\n  2. source training windows = normal windows from the source\'s first 80% (source labels allowed);\n  3. target training windows = windows from the target\'s first 80% WITHOUT label filtering (--target_filter none),\n     or label-filtered like the repo (--target_filter normal) as a variant;\n  4. no target labels for the threshold: threshold = 1% false alarms on the SOURCE\'s own test period;\n  5. evaluation per LINE (line score = max over windows covering it), same metrics as the simple baselines.\nSaves raw scores (.npz) so evaluation can be redone on CPU without retraining.\nRun from /content/LogDLR:  python fair_logdlr.py --src Thunderbird --tgt BGL\n"""\nimport os, sys, time, json, random, argparse\nimport numpy as np, torch, lightning as L\nfrom torch.utils.data import DataLoader\nfrom lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint\nfrom lightning.pytorch.loggers import CSVLogger\nfrom sentence_transformers import SentenceTransformer\nfrom gensim.utils import simple_preprocess\nfrom model.logdlr.logdlr import LogDLR\nfrom utils.data import LogSeqDataset, CycleZip, Chain, sentence_embedding\nfrom utils.utils import freeze\nfrom fair_eval import windows_to_lines, thr_at_fpr, evaluate\n\nclass Heartbeat(L.Callback):\n    """prints progress so a silent hang can be told apart from slow training (no effect on training)"""\n    def __init__(self): self.t0 = time.time()\n    def _p(self, msg): print(f"[heartbeat {(time.time()-self.t0)/60:6.1f} min] {msg}", flush=True)\n    def on_fit_start(self, trainer, pl_module): self._p("fit started")\n    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):\n        if batch_idx % 500 == 0: self._p(f"epoch {trainer.current_epoch} batch {batch_idx}")\n    def on_validation_epoch_end(self, trainer, pl_module):\n        self._p(f"epoch {trainer.current_epoch} val_loss {trainer.callback_metrics.get(\'val_loss\')}")\n\nFILES = {"Thunderbird": "dataset/Thunderbird/Thunderbird.log", "BGL": "dataset/BGL/BGL.log",\n         "Spirit": "dataset/Spirit/Spirit.log"}\n\ndef args_():\n    p = argparse.ArgumentParser()\n    p.add_argument("--src", default="Thunderbird"); p.add_argument("--tgt", default="BGL")\n    p.add_argument("--target_filter", default="none", choices=["none", "normal"])\n    p.add_argument("--train_ratio", type=float, default=0.8)\n    p.add_argument("--max_score_windows", type=int, default=200000)   # cap on SOURCE test windows scored for the threshold\n    p.add_argument("--out", default="/content/drive/MyDrive/logad_results/logdlr_fair")\n    p.add_argument("--ckpt_dir", default="")   # if set (e.g. on Drive): full checkpoints saved every epoch, run resumes after a disconnect\n    # ---- repo defaults (cross_system.py), unchanged ----\n    p.add_argument("--train_size_S", type=int, default=100000); p.add_argument("--train_size_T", type=int, default=10000)\n    p.add_argument("--num_fields", type=int, default=10); p.add_argument("--nrows", type=int, default=10**7)\n    p.add_argument("--window_size", type=int, default=20); p.add_argument("--step_size", type=int, default=4)\n    p.add_argument("--max_epochs", type=int, default=50); p.add_argument("--batch_size", type=int, default=32)\n    p.add_argument("--lr", type=float, default=0.0001); p.add_argument("--weight_decay", type=float, default=0)\n    p.add_argument("--random_seed", type=int, default=8)\n    p.add_argument("--embedding_model_name", default="sentence-transformers/all-MiniLM-L6-v2")\n    p.add_argument("--embed_dim", type=int, default=384); p.add_argument("--alpha", type=float, default=0.1)\n    p.add_argument("--beta", type=float, default=1.0); p.add_argument("--num_warmup_steps", type=int, default=4000)\n    p.add_argument("--latent_dim", type=int, default=512); p.add_argument("--nhead", type=int, default=16)\n    p.add_argument("--num_layers", type=int, default=4); p.add_argument("--output_dim", type=int, default=2)\n    return p.parse_args()\n\nclass FairData:\n    def __init__(self, path, emb_model, a, role):\n        t0 = time.time()\n        self.logs, self.y, self.cats = [], [], []\n        with open(path, "r", errors="replace") as f:                  # same parsing as the repo\n            for i, row in enumerate(f):\n                if i >= a.nrows: break\n                fields = row.strip().split(maxsplit=a.num_fields - 1)\n                if len(fields) == a.num_fields:\n                    self.y.append(fields[0] != "-"); self.cats.append(fields[0])\n                    self.logs.append(" ".join(simple_preprocess(fields[-1], max_len=100)))\n        self.y = np.array(self.y, dtype=np.int8)\n        self.embedding = {log: sentence_embedding(log, emb_model).cpu() for log in set(self.logs)}   # same as repo\n        n = len(self.logs); self.cut = int(n * a.train_ratio); W, S = a.window_size, a.step_size\n        starts = np.arange(0, n - W + 1, S)\n        wy = np.array([self.y[i:i + W].any() for i in starts], dtype=np.int8)\n        tr = starts + W <= self.cut; te = starts >= self.cut           # no window straddles the cut\n        rng = np.random.RandomState(a.random_seed)\n        pool = starts[tr & (wy == 0)] if (role == "source" or a.target_filter == "normal") else starts[tr]\n        size = a.train_size_S if role == "source" else a.train_size_T\n        pick = rng.permutation(pool)[: size + size // 10]\n        self.train_x, self.eval_x = list(pick[:size]), list(pick[size:])\n        self.test_starts = starts[te]; self.n = n\n        print(f"[{role}] {path}: {n:,} lines, cut at {self.cut:,}, train pool {len(pool):,} windows "\n              f"(label-filtered={role==\'source\' or a.target_filter==\'normal\'}), train {len(self.train_x):,}, "\n              f"eval {len(self.eval_x):,}, test windows {len(self.test_starts):,}, "\n              f"test anomaly lines {int(self.y[self.cut:].sum()):,}, distinct msgs {len(self.embedding):,}, "\n              f"{(time.time()-t0)/60:.1f} min", flush=True)\n\n    def loader(self, idx, bs, shuffle):\n        return DataLoader(LogSeqDataset(list(idx), [0] * len(idx), self.logs, WSZ, self.embedding),\n                          batch_size=bs, shuffle=shuffle)\n\n@torch.no_grad()\ndef score(model, data, starts, bs=512):\n    model.eval().cuda(); out = []\n    for i, (x, _) in enumerate(data.loader(starts, bs, False)):\n        if i % 100 == 0: print(f"[score] batch {i}", flush=True)\n        x = x.cuda(); o = model(x); out.append(model.recon_loss(o["recon_x"], x).float().cpu().numpy())\n    return np.concatenate(out)\n\nif __name__ == "__main__":\n    a = args_(); WSZ = a.window_size\n    L.seed_everything(a.random_seed); os.makedirs(a.out, exist_ok=True)\n    tag = f"{a.src}-{a.tgt}-target_{a.target_filter}"\n    emb = SentenceTransformer(a.embedding_model_name, device="cuda"); freeze(emb)\n    dS = FairData(FILES[a.src], emb, a, "source"); dT = FairData(FILES[a.tgt], emb, a, "target")\n    model = LogDLR(num_training_steps=a.max_epochs * a.train_size_S / a.batch_size, **vars(a))\n    ck = a.ckpt_dir or os.path.join("saved_model", "fair_" + tag, time.strftime("%Y-%m-%d_%H-%M-%S"))\n    os.makedirs(ck, exist_ok=True)\n    checkpoint = ModelCheckpoint(dirpath=ck, filename="best-{epoch:02d}-{val_loss:.3f}", save_top_k=1,\n                                 save_last=True, save_weights_only=False, monitor="val_loss")\n    trainer = L.Trainer(logger=CSVLogger(save_dir=ck), callbacks=[checkpoint, EarlyStopping(monitor="val_loss", patience=4, verbose=True), Heartbeat()],\n                        max_epochs=a.max_epochs, enable_progress_bar=False)\n    done_marker = os.path.join(ck, "training_done.json")\n    t0 = time.time()\n    if os.path.exists(done_marker):                       # training finished in an earlier session: go straight to scoring\n        best_path = json.load(open(done_marker))["best"]; print("[step] training already done, best:", best_path, flush=True)\n    else:\n        last = os.path.join(ck, "last.ckpt")\n        resume = last if os.path.exists(last) else None\n        print(f"[step] starting trainer.fit (resume from: {resume})", flush=True)\n        trainer.fit(model, train_dataloaders=CycleZip(dS.loader(dS.train_x, a.batch_size, True), dT.loader(dT.train_x, a.batch_size, True)),\n                    val_dataloaders=Chain(dS.loader(dS.eval_x, a.batch_size, False), dT.loader(dT.eval_x, a.batch_size, False)),\n                    ckpt_path=resume)\n        best_path = checkpoint.best_model_path\n        json.dump({"best": best_path, "epochs_run": trainer.current_epoch}, open(done_marker, "w"))\n    train_min = (time.time() - t0) / 60; print(f"[step] training done in {train_min:.1f} min; scoring source test windows", flush=True)\n    model.load_state_dict(torch.load(best_path, weights_only=False)["state_dict"])\n\n    # threshold from the SOURCE\'s own test period (no target labels)\n    rs = np.random.RandomState(a.random_seed)\n    s_starts = dS.test_starts if len(dS.test_starts) <= a.max_score_windows else \\\n        np.sort(rs.choice(dS.test_starts, a.max_score_windows, replace=False))\n    s_sc = score(model, dS, s_starts)\n    s_lines = windows_to_lines(s_starts, s_sc, dS.n - dS.cut, dS.cut, WSZ)\n    covered = np.zeros(dS.n - dS.cut, bool)\n    for k in range(WSZ):\n        idx = s_starts - dS.cut + k; covered[idx[idx < len(covered)]] = True\n    thr = thr_at_fpr(s_lines[covered], dS.y[dS.cut:][covered])\n\n    print("[step] scoring target test windows", flush=True)\n    t_sc = score(model, dT, dT.test_starts)\n    t_lines = windows_to_lines(dT.test_starts, t_sc, dT.n - dT.cut, dT.cut, WSZ)\n    np.savez_compressed(os.path.join(a.out, f"{tag}_scores.npz"), target_line_scores=t_lines,\n                        target_y=dT.y[dT.cut:], target_cats=np.array(dT.cats[dT.cut:]),\n                        target_window_starts=dT.test_starts, target_window_scores=t_sc,\n                        source_window_starts=s_starts, source_window_scores=s_sc, source_threshold=thr)\n    r = evaluate(t_lines, dT.y[dT.cut:], dT.cats[dT.cut:], src_threshold=thr)\n    r.update(setting=f"{a.src} -> {a.tgt}", target_filter=a.target_filter, train_minutes=round(train_min, 1),\n             best_checkpoint=best_path, epochs_run=json.load(open(done_marker)).get("epochs_run"))\n    json.dump(r, open(os.path.join(a.out, f"{tag}_results.json"), "w"), indent=1, default=str)\n    print("RESULT", json.dumps({k: v for k, v in r.items() if k != "fa1_per_type"}, default=str), flush=True)\n')

    tag = f"{SRC}-{TGT}-target_{TARGET_FILTER}"
    LOG = f"{W}/logdlr_B_{tag}.log"; CKPT = f"{W}/ckpt_{tag}"; OUT = f"{W}/logdlr_fair"
    CMD = [sys.executable, "-u", "fair_logdlr.py", "--src", SRC, "--tgt", TGT, "--target_filter", TARGET_FILTER,
           "--out", OUT, "--ckpt_dir", CKPT]

    def gpu_status():
        try:
            q = subprocess.run("nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits",
                               shell=True, capture_output=True, text=True, timeout=30).stdout.strip().split(",")
            return int(q[0]), int(q[1])
        except Exception:
            return -1, -1

    def cpu_seconds(pid):
        try:
            f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
            return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
        except Exception:
            return 0.0

    def emit(line, logf):
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    def run_once(attempt, logf):
        emit(f"[watch] attempt {attempt} starting {time.strftime('%H:%M:%S')} :: {' '.join(CMD)}", logf)
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        p = subprocess.Popen(CMD, cwd=f"{W}/LogDLR", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, env=env)
        q = queue.Queue()
        threading.Thread(target=lambda: [q.put(l) for l in p.stdout] + [q.put(None)], daemon=True).start()
        t0 = last_out = last_status = time.time(); cpu_mark, cpu_mark_t = cpu_seconds(p.pid), time.time(); idle_gpu = 0
        while True:
            try:
                line = q.get(timeout=30)
                if line is None: break
                emit(line.rstrip("\n"), logf); last_out = time.time()
                continue
            except queue.Empty:
                pass
            now = time.time(); util, mem = gpu_status(); idle_gpu = idle_gpu + 1 if 0 <= util < 5 else 0
            if now - last_status >= STATUS_MIN * 60:
                cpu_now = cpu_seconds(p.pid)
                emit(f"[watch] {time.strftime('%H:%M')} | running {(now-t0)/60:.0f} min | last output {(now-last_out)/60:.1f} min ago"
                     f" | GPU {util}% {mem} MiB | process CPU +{cpu_now-cpu_mark:.0f}s in {(now-cpu_mark_t)/60:.0f} min", logf)
                last_status = now
            if now - last_out >= STALL_MIN * 60:
                cpu_used = cpu_seconds(p.pid) - cpu_mark
                if cpu_used < 60 and idle_gpu >= 4:      # silent, CPU nearly unused, GPU idle for 2+ min: hung
                    emit(f"[watch] HUNG: no output for {(now-last_out)/60:.0f} min, CPU +{cpu_used:.0f}s, GPU idle. Killing.", logf)
                    p.kill(); p.wait(); return "hung"
                cpu_mark, cpu_mark_t, last_out = cpu_seconds(p.pid), now, now   # busy but quiet: re-arm the timer
                emit(f"[watch] quiet for {STALL_MIN} min but still working (CPU +{cpu_used:.0f}s); waiting", logf)
        rc = p.wait(); emit(f"[watch] process exited with code {rc} at {time.strftime('%H:%M:%S')}", logf)
        return "ok" if rc == 0 else f"exit{rc}"

    with open(LOG, "a") as logf:
        for attempt in range(1, MAX_RESTARTS + 2):
            status = run_once(attempt, logf)
            if status == "ok": break
            if status != "hung" and not os.path.exists(f"{CKPT}/last.ckpt"):
                emit(f"[watch] failed ({status}) before any checkpoint existed; not retrying. See the lines above.", logf); break
            emit(f"[watch] {status}; restarting from {CKPT}/last.ckpt", logf)
        res = f"{OUT}/{tag}_results.json"
        if os.path.exists(res):
            emit("[watch] ALL DONE. Results file: " + res, logf)
            emit(open(res).read(), logf)
        else:
            emit("[watch] NO RESULTS FILE. See the error lines above.", logf)
    sh(f"ls -la {OUT} {CKPT}")

    _ok = True
except BaseException:
    print("===== ERROR =====", flush=True)
    print(traceback.format_exc(), flush=True)
    raise
finally:
    print(f"===== cell {'FINISHED' if _ok else 'FAILED'} {time.strftime('%Y-%m-%d %H:%M:%S')}; full log: {FULL_LOG} =====", flush=True)
    _full.flush()
