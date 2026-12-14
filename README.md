# Code for "Learned Digital Twins for Industrial Cyberattack Monitoring: A Label-Free, Event-Aware Benchmark"

This is the code that produced every number in the revised paper. Data: HAI 21.03 and HAI 22.04 from https://github.com/icsdataset/hai (folders `hai-21.03`, `hai-22.04`; the 22.04 CSV files are Git LFS objects).

Requirements: Python 3.11+, numpy, pandas, scikit-learn, scipy, torch, matplotlib. Hardware for the reported timings: 4-core 2.1 GHz Xeon, CPU only.

## Pipeline

1. Data: `python prep.py <path>/hai-21.03 hai.npz` and `python prep22.py <path>/hai-22.04 hai22.npz`. Constant channels are dropped; min-max scaling uses training statistics; the last 10% of each training file (after a 60-s gap) is validation data. `common.py` holds the command/output split (Table I) and the eTaPR implementation. Select the release with `HAI_NPZ=hai22.npz`.
2. Label-free hyperparameter search for the GRU twin (validation MSE only): `q_hpo.sh` runs `twin2.py twin 0 60 <hidden> <lr> 15 hpo` for hidden {32, 64, 128} × lr {1e-3, 3e-3}; `hpo_eval.json` records validation MSE and (for information only) test eTaPR F1.
3. Final GRU runs: `q_final.py` / `q2.py` select the configuration and window by validation MSE and run `twin2.py {twin|ar|fc} <seed> <W> 128 0.001 15 <outdir>` (twin: commands + past outputs; ar: outputs-only ablation; fc: black-box forecaster). Each run saves residuals, a model and a meta JSON with training time and latency.
4. ARX twin: `python arx2.py <W> <outdir> auto` (ridge, λ chosen by validation MSE) for W in {5, 10, 30, 60}.
5. Static baselines: `python baselines2.py <seed> <outdir>` (PCA, autoencoder, Isolation Forest; seeds 0–4).
6. Evaluation: `python build_reg.py` writes the registries; `python bench.py reg21.json bench21.json --types --loc` (and `HAI_NPZ=hai22.npz python bench.py reg22.json bench22.json`) computes point and eTaPR metrics, block-bootstrap CIs and paired tests, matched-FPR scores, the (K, q) grid, attack types and localization. `gen_tables.py` turns the results into the paper's tables.
7. `fig_trace.py <res.npz> <prefix>`: Fig. 2.
8. `validate_etapr.py`: compares `common.etapr` with the reference package by Hwang et al. (https://github.com/saurf4ng/eTaPR, commit af9e7ae); `etapr_validation.log` shows a maximum absolute difference of 4.5e-16.

`attack_types.py` lists the attack primitives (SP/CO/PV) of the 50 HAI 21.03 test events, transcribed from the dataset's technical documentation. `results/` holds the benchmark JSONs and run metadata for the reported numbers. `legacy_v1/` contains the scripts and logs of the first submission, kept for traceability.
