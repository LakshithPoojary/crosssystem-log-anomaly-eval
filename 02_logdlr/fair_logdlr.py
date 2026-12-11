"""LogDLR under our protocol (step B). The LogDLR MODEL and TRAINING settings are the repo's, unchanged.
Changed (the protocol only):
  1. chronological 80/20 split per system; windows never straddle the cut, so train and test share no lines;
  2. source training windows = normal windows from the source's first 80% (source labels allowed);
  3. target training windows = windows from the target's first 80% WITHOUT label filtering (--target_filter none),
     or label-filtered like the repo (--target_filter normal) as a variant;
  4. no target labels for the threshold: threshold = 1% false alarms on the SOURCE's own test period;
  5. evaluation per LINE (line score = max over windows covering it), same metrics as the simple baselines.
Saves raw scores (.npz) so evaluation can be redone on CPU without retraining.
Run from /content/LogDLR:  python fair_logdlr.py --src Thunderbird --tgt BGL
"""
import os, sys, time, json, random, argparse
import numpy as np, torch, lightning as L
from torch.utils.data import DataLoader
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from sentence_transformers import SentenceTransformer
from gensim.utils import simple_preprocess
from model.logdlr.logdlr import LogDLR
from utils.data import LogSeqDataset, CycleZip, Chain, sentence_embedding
from utils.utils import freeze
from fair_eval import windows_to_lines, thr_at_fpr, evaluate

class Heartbeat(L.Callback):
    """prints progress so a silent hang can be told apart from slow training (no effect on training)"""
    def __init__(self): self.t0 = time.time()
    def _p(self, msg): print(f"[heartbeat {(time.time()-self.t0)/60:6.1f} min] {msg}", flush=True)
    def on_fit_start(self, trainer, pl_module): self._p("fit started")
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if batch_idx % 500 == 0: self._p(f"epoch {trainer.current_epoch} batch {batch_idx}")
    def on_validation_epoch_end(self, trainer, pl_module):
        self._p(f"epoch {trainer.current_epoch} val_loss {trainer.callback_metrics.get('val_loss')}")

FILES = {"Thunderbird": "dataset/Thunderbird/Thunderbird.log", "BGL": "dataset/BGL/BGL.log",
         "Spirit": "dataset/Spirit/Spirit.log"}

def args_():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="Thunderbird"); p.add_argument("--tgt", default="BGL")
    p.add_argument("--target_filter", default="none", choices=["none", "normal"])
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--max_score_windows", type=int, default=200000)   # cap on SOURCE test windows scored for the threshold
    p.add_argument("--out", default="/content/drive/MyDrive/logad_results/logdlr_fair")
    p.add_argument("--ckpt_dir", default="")   # if set (e.g. on Drive): full checkpoints saved every epoch, run resumes after a disconnect
    # ---- repo defaults (cross_system.py), unchanged ----
    p.add_argument("--train_size_S", type=int, default=100000); p.add_argument("--train_size_T", type=int, default=10000)
    p.add_argument("--num_fields", type=int, default=10); p.add_argument("--nrows", type=int, default=10**7)
    p.add_argument("--window_size", type=int, default=20); p.add_argument("--step_size", type=int, default=4)
    p.add_argument("--max_epochs", type=int, default=50); p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0001); p.add_argument("--weight_decay", type=float, default=0)
    p.add_argument("--random_seed", type=int, default=8)
    p.add_argument("--embedding_model_name", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--embed_dim", type=int, default=384); p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=1.0); p.add_argument("--num_warmup_steps", type=int, default=4000)
    p.add_argument("--latent_dim", type=int, default=512); p.add_argument("--nhead", type=int, default=16)
    p.add_argument("--num_layers", type=int, default=4); p.add_argument("--output_dim", type=int, default=2)
    return p.parse_args()

class FairData:
    def __init__(self, path, emb_model, a, role):
        t0 = time.time()
        self.logs, self.y, self.cats = [], [], []
        with open(path, "r", errors="replace") as f:                  # same parsing as the repo
            for i, row in enumerate(f):
                if i >= a.nrows: break
                fields = row.strip().split(maxsplit=a.num_fields - 1)
                if len(fields) == a.num_fields:
                    self.y.append(fields[0] != "-"); self.cats.append(fields[0])
                    self.logs.append(" ".join(simple_preprocess(fields[-1], max_len=100)))
        self.y = np.array(self.y, dtype=np.int8)
        self.embedding = {log: sentence_embedding(log, emb_model).cpu() for log in set(self.logs)}   # same as repo
        n = len(self.logs); self.cut = int(n * a.train_ratio); W, S = a.window_size, a.step_size
        starts = np.arange(0, n - W + 1, S)
        wy = np.array([self.y[i:i + W].any() for i in starts], dtype=np.int8)
        tr = starts + W <= self.cut; te = starts >= self.cut           # no window straddles the cut
        rng = np.random.RandomState(a.random_seed)
        pool = starts[tr & (wy == 0)] if (role == "source" or a.target_filter == "normal") else starts[tr]
        size = a.train_size_S if role == "source" else a.train_size_T
        pick = rng.permutation(pool)[: size + size // 10]
        self.train_x, self.eval_x = list(pick[:size]), list(pick[size:])
        self.test_starts = starts[te]; self.n = n
        print(f"[{role}] {path}: {n:,} lines, cut at {self.cut:,}, train pool {len(pool):,} windows "
              f"(label-filtered={role=='source' or a.target_filter=='normal'}), train {len(self.train_x):,}, "
              f"eval {len(self.eval_x):,}, test windows {len(self.test_starts):,}, "
              f"test anomaly lines {int(self.y[self.cut:].sum()):,}, distinct msgs {len(self.embedding):,}, "
              f"{(time.time()-t0)/60:.1f} min", flush=True)

    def loader(self, idx, bs, shuffle):
        return DataLoader(LogSeqDataset(list(idx), [0] * len(idx), self.logs, WSZ, self.embedding),
                          batch_size=bs, shuffle=shuffle)

@torch.no_grad()
def score(model, data, starts, bs=512):
    model.eval().cuda(); out = []
    for i, (x, _) in enumerate(data.loader(starts, bs, False)):
        if i % 100 == 0: print(f"[score] batch {i}", flush=True)
        x = x.cuda(); o = model(x); out.append(model.recon_loss(o["recon_x"], x).float().cpu().numpy())
    return np.concatenate(out)

if __name__ == "__main__":
    a = args_(); WSZ = a.window_size
    L.seed_everything(a.random_seed); os.makedirs(a.out, exist_ok=True)
    tag = f"{a.src}-{a.tgt}-target_{a.target_filter}"
    emb = SentenceTransformer(a.embedding_model_name, device="cuda"); freeze(emb)
    dS = FairData(FILES[a.src], emb, a, "source"); dT = FairData(FILES[a.tgt], emb, a, "target")
    model = LogDLR(num_training_steps=a.max_epochs * a.train_size_S / a.batch_size, **vars(a))
    ck = a.ckpt_dir or os.path.join("saved_model", "fair_" + tag, time.strftime("%Y-%m-%d_%H-%M-%S"))
    os.makedirs(ck, exist_ok=True)
    checkpoint = ModelCheckpoint(dirpath=ck, filename="best-{epoch:02d}-{val_loss:.3f}", save_top_k=1,
                                 save_last=True, save_weights_only=False, monitor="val_loss")
    trainer = L.Trainer(logger=CSVLogger(save_dir=ck), callbacks=[checkpoint, EarlyStopping(monitor="val_loss", patience=4, verbose=True), Heartbeat()],
                        max_epochs=a.max_epochs, enable_progress_bar=False)
    done_marker = os.path.join(ck, "training_done.json")
    t0 = time.time()
    if os.path.exists(done_marker):                       # training finished in an earlier session: go straight to scoring
        best_path = json.load(open(done_marker))["best"]; print("[step] training already done, best:", best_path, flush=True)
    else:
        last = os.path.join(ck, "last.ckpt")
        resume = last if os.path.exists(last) else None
        print(f"[step] starting trainer.fit (resume from: {resume})", flush=True)
        trainer.fit(model, train_dataloaders=CycleZip(dS.loader(dS.train_x, a.batch_size, True), dT.loader(dT.train_x, a.batch_size, True)),
                    val_dataloaders=Chain(dS.loader(dS.eval_x, a.batch_size, False), dT.loader(dT.eval_x, a.batch_size, False)),
                    ckpt_path=resume)
        best_path = checkpoint.best_model_path
        json.dump({"best": best_path, "epochs_run": trainer.current_epoch}, open(done_marker, "w"))
    train_min = (time.time() - t0) / 60; print(f"[step] training done in {train_min:.1f} min; scoring source test windows", flush=True)
    model.load_state_dict(torch.load(best_path, weights_only=False)["state_dict"])

    # threshold from the SOURCE's own test period (no target labels)
    rs = np.random.RandomState(a.random_seed)
    s_starts = dS.test_starts if len(dS.test_starts) <= a.max_score_windows else \
        np.sort(rs.choice(dS.test_starts, a.max_score_windows, replace=False))
    s_sc = score(model, dS, s_starts)
    s_lines = windows_to_lines(s_starts, s_sc, dS.n - dS.cut, dS.cut, WSZ)
    covered = np.zeros(dS.n - dS.cut, bool)
    for k in range(WSZ):
        idx = s_starts - dS.cut + k; covered[idx[idx < len(covered)]] = True
    thr = thr_at_fpr(s_lines[covered], dS.y[dS.cut:][covered])

    print("[step] scoring target test windows", flush=True)
    t_sc = score(model, dT, dT.test_starts)
    t_lines = windows_to_lines(dT.test_starts, t_sc, dT.n - dT.cut, dT.cut, WSZ)
    np.savez_compressed(os.path.join(a.out, f"{tag}_scores.npz"), target_line_scores=t_lines,
                        target_y=dT.y[dT.cut:], target_cats=np.array(dT.cats[dT.cut:]),
                        target_window_starts=dT.test_starts, target_window_scores=t_sc,
                        source_window_starts=s_starts, source_window_scores=s_sc, source_threshold=thr)
    r = evaluate(t_lines, dT.y[dT.cut:], dT.cats[dT.cut:], src_threshold=thr)
    r.update(setting=f"{a.src} -> {a.tgt}", target_filter=a.target_filter, train_minutes=round(train_min, 1),
             best_checkpoint=best_path, epochs_run=json.load(open(done_marker)).get("epochs_run"))
    json.dump(r, open(os.path.join(a.out, f"{tag}_results.json"), "w"), indent=1, default=str)
    print("RESULT", json.dumps({k: v for k, v in r.items() if k != "fa1_per_type"}, default=str), flush=True)
