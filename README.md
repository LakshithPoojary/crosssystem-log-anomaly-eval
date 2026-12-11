# Cross-system log anomaly detection: code for the paper

Working title: *Same Model, Different Protocol: How Far Does Cross-System Log Anomaly Detection Really Transfer?*

This folder holds the code **as it was run** for the paper. The baseline scripts started out as Colab notebook cells. Their logic is unchanged. Two things were adapted so they run outside a notebook:
- `!shell` lines became `_sh("...")` calls.
- Copies to Google Drive now go to `./results/`.
- `run_all.py` supplies `display()` (a notebook built-in) so the cells also run as plain Python.

The original notebooks, with their printed outputs, are in `notebooks/` as the record of what was run:
`crosssys_first_experiment.ipynb` (all simple baselines and LogDLR step A, Colab) and the two Kaggle step-B runs
(`kaggle_logdlr_B_target_none.ipynb`, `kaggle_logdlr_B_target_normal.ipynb`; their code is identical to
`02_logdlr/B_fair_protocol_kaggle.py` apart from the `TARGET_FILTER` setting).

## What runs where

| Part | Hardware | Time (as measured) |
|---|---|---|
| `00_data` | any | ~10 min download |
| `01_baselines` | CPU is enough (Colab free CPU used) | hours for all steps; loading logs and embedding dominate |
| `02_logdlr` | one NVIDIA T4 (Colab or Kaggle) | step A ~1.5 h; each step B run ~2.5–2.8 h |
| `03_logdlr_analysis` | CPU, seconds | needs only the saved `.npz` score files |

## Step by step

1. **Get the data:** `bash 00_data/get_data.sh`, run inside an empty folder. It downloads BGL and the first 10M lines of Thunderbird from Loghub (Zenodo 8196385). Spirit and the second Thunderbird window come from `NeuralLog.zip` (Zenodo 5176176), which you download from the record page. The script checks line counts and md5 sums against the files used in the paper.
2. **Install:** `pip install -r requirements.txt`.
3. **Simple baselines:** from the data folder, run `python <path>/01_baselines/run_all.py`. The steps share variables, so they must run in order, in one process. Use `resume_state.py` to rebuild the shared state without re-running experiments (this is the original notebook "RESUME" cell).
4. **LogDLR step A (the paper's protocol):** on a Colab T4, run `02_logdlr/A_reproduce_paper_protocol_colab.py`. It clones LogDLR and applies two small compatibility patches: a `gensim.simple_preprocess` shim and `torch.load(weights_only=False)`. It then runs the repo's `cross_system.py` unchanged. Data paths point to Google Drive; edit them if yours differ.
5. **LogDLR step B (our fair protocol):** on Kaggle (GPU T4 x2, Internet on), paste `02_logdlr/B_fair_protocol_kaggle.py` into one cell. Set `TARGET_FILTER = "none"` for the main run or `"normal"` for the variant. Use **Save & Run All (Commit)**. It downloads the data, writes `fair_eval.py` and `fair_logdlr.py` into the repo, trains, and saves `RUN_FULL_LOG.txt`, `*_results.json` and `*_scores.npz` to the version's Output. `B_fair_protocol_colab_resumable.py` is the Colab alternative; it keeps checkpoints on Drive and resumes after a disconnect.
6. **Check and decompose the LogDLR scores (CPU):**
   - `python 03_logdlr_analysis/check_logdlr_scores.py <run>_scores.npz` runs the sanity checks.
   - `python 03_logdlr_analysis/logdlr_oracle_f1.py <none>.npz <normal>.npz` gives the paper-style best F1 under the time split.

## Script → output → finding

| Script | Output | Used in the paper for |
|---|---|---|
| `01_baselines/01_v3_category_and_fewshot.py` | `results_v3_category.csv`, `results_v3_fewshot.csv` | RQ1 same-system results; line-count weighting; BGL↔TB few-shot |
| `01_baselines/02_v4_threshold_free.py` | `results_v4_threshold_free.csv` | RQ1, RQ2 (BGL↔TB): average precision |
| `01_baselines/03_spirit_pairs.py` | `results_spirit_pairs.csv` | RQ1, RQ2 (Spirit pairs) |
| `01_baselines/04_label_free_thresholds.py` | `results_label_free_thresholds.csv` | RQ2 label-free thresholds (only the source-calibrated columns; the budget columns had a tie bug, fixed in step 05) |
| `01_baselines/05_exact_1pct_tie_aware.py` | `results_exact_1pct.csv` | RQ2 final numbers (tie-aware, exactly 1% false alarms) |
| `01_baselines/06_timing.py` | `results_timing_cpu.csv` | Implementation and cost |
| `01_baselines/07_types_ge5.py` | `results_types_ge5.csv` | Type coverage (types with ≥ 5 test lines) |
| `01_baselines/08_bootstrap_distinct.py` | `results_bootstrap_ci.csv` | Uncertainty: distinct-message bootstrap |
| `01_baselines/09_bootstrap_time_blocks.py` | `results_block_bootstrap_ci.csv` | Uncertainty: time-block bootstrap |
| `01_baselines/10_fewshot_spirit.py` | `results_fewshot_spirit.csv` | Few-shot (Spirit pairs) |
| `01_baselines/11_tb2_pairs.py` | `results_tb2_pairs.csv` | RQ3: second Thunderbird window (TB2) |
| `01_baselines/12_keyword_rule.py` | `results_keyword_cited.csv` | Keyword rule (cited list) |
| `01_baselines/13_fewshot_spread.py` | `results_fewshot_spread.csv` | Few-shot spread over seeds (BGL↔TB) |
| `01_baselines/14_type_overlap_and_neighbours.py` | printed only | RQ3: shared types and families, VAPI and Spirit nearest neighbours, BGL false-alarm messages |
| `01_baselines/15_label_conflicts.py` | `results_label_conflicts.csv` | RQ3: label conflicts |
| `02_logdlr/A_reproduce_paper_protocol_colab.py` | `logdlr_A_TB_BGL.log` | Step A: P 0.925, R 0.964, F1 0.944 |
| `02_logdlr/B_fair_protocol_kaggle.py` (`none`) | `Thunderbird-BGL-target_none_{results.json,scores.npz}` | Step B: AP 0.041, recall@1% 0.000 |
| `02_logdlr/B_fair_protocol_kaggle.py` (`normal`) | `Thunderbird-BGL-target_normal_{results.json,scores.npz}` | Step B variant: AP 0.103, recall@1% 0.002 |
| `03_logdlr_analysis/*.py` | printed tables | Score checks; protocol decomposition (0.944 → ≤0.293 → ≤0.151 → ~0) |
| `legacy/*.py` | `results_10M_unique.csv`, `results_10M_minilm.csv`, old `results.csv` | Earlier versions (first experiment on a 2M sample, then 10M). Superseded by `01_baselines`, kept for the record |

## Notebook cell → script

Steps 12–15 come from notebook cells 47, 50, 38+39+59+60+61+26 and 62. Two small changes in step 14, both noted in its header: a session-specific row index (`res_s.loc[29]`) is replaced by selecting the Spirit → TB row by name, and the older function name `pred_emb_1nn` is replaced by the identical method `mini_1nn`. `legacy/keyword_18_word_list_not_in_paper.py` is notebook cell 40, an earlier keyword list that the paper does not use.

## Known limitations of this code

- The individual cells ran, in this order, in Colab; that run produced every number in the paper.
- `run_all.py` (all 15 steps) has been executed end to end **only on small synthetic logs**, with a stand-in for the MiniLM model, to check that the steps run in sequence and write their files. It has **not** been re-run on the real logs outside the notebook, so it has not been shown to reproduce the paper's numbers exactly; small differences (e.g. library versions) are possible.
- The LogDLR scripts (`02_logdlr`) were run on Kaggle/Colab as they are; they were not re-tested here.
- The baseline steps share global variables, so running a single file on its own will fail. Use `run_all.py` or run `resume_state.py` first.
- The LogDLR runs were done once each (seed 8). The LogDLR paper averages 10 runs.
- Software versions for LogDLR on Kaggle: Python 3.13.16, torch 2.11.0+cu130, lightning 2.6.6, transformers 5.20.2, sentence-transformers 5.7.0. Step A on Colab used torch 2.14.1 and gave identical results. Exact versions for the Colab baseline runs were not recorded.
