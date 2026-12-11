import subprocess as _subprocess
def _sh(cmd):
    print(">>", cmd, flush=True); _subprocess.run(cmd, shell=True, check=True)

# ===== Few-shot for the Spirit pairs (same design as the BGL<->TB few-shot) =====
# Needs the session variables (b_tr.. s_te, METHODS, all_metrics). 0.1% and 1% of target TRAIN lines, 3 seeds.
MIN_LINES = 5
def sample_lines(TR, k, rng):
    draw = rng.multivariate_hypergeometric(TR.n.values, k)
    S = TR.assign(n=draw); return S[S.n > 0].reset_index(drop=True)

def big_types(per_cat, TE):
    sizes = TE[TE.y == 1].groupby("cat").n.sum(); big = sizes[sizes >= MIN_LINES].index
    pc = pd.Series(per_cat)[big]; return f"{int((pc >= 0.5).sum())}/{len(big)}", round(float(pc.mean()), 4)

few_s = []
for name, SRC, TTR, TTE in [("BGL -> Spirit", b_tr, s_tr, s_te), ("TB -> Spirit", t_tr, s_tr, s_te),
                            ("Spirit -> BGL", s_tr, b_tr, b_te), ("Spirit -> TB", s_tr, t_tr, t_te)]:
    N = int(TTR.n.sum())
    for frac in (0.001, 0.01):
        for seed in (0, 1, 2):
            S = sample_lines(TTR, int(N * frac), np.random.default_rng(seed))
            sampled_types = sorted(S[S.y == 1].cat.unique())
            for mode, TR in [("target only", S), ("source + target", pd.concat([SRC, S], ignore_index=True))]:
                for m in ["words 1-NN", "words LR (unweighted)", "MiniLM 1-NN", "MiniLM LR (unweighted)"]:
                    r = all_metrics(TTE, METHODS[m](TR, TTE)); c5, mr5 = big_types(r["per_cat"], TTE)
                    few_s.append(dict(setting=name, frac=frac, seed=seed, mode=mode, method=m,
                                      target_anomaly_lines=int((S.y * S.n).sum()), sampled_types=" ".join(sampled_types),
                                      F1=r["F1"], TNR=r["TNR"], cats_caught=r["cats_caught"], cats_ge5=c5, typeR_ge5=mr5))
            print(f"done {name} frac={frac} seed={seed}: {int((S.y*S.n).sum())} target anomaly lines, types sampled: {sampled_types}", flush=True)

few_s = pd.DataFrame(few_s); few_s.to_csv("results_fewshot_spirit.csv", index=False)
_sh(f"""mkdir -p results && cp results_fewshot_spirit.csv results/""")   # was a notebook "!" line
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(few_s.groupby(["setting", "frac", "mode", "method"]).agg(
    F1=("F1", "mean"), TNR_min=("TNR", "min"), typeR_ge5_mean=("typeR_ge5", "mean"),
    typeR_ge5_min=("typeR_ge5", "min"), typeR_ge5_max=("typeR_ge5", "max"),
    cats_ge5=("cats_ge5", lambda s: " | ".join(s))).round(3).to_string())
