#!/usr/bin/env bash
# Reproduces every number and figure of the report (about 25 minutes on one CPU core).
set -e
python tests/test_gradients.py                       # verify the hand-written gradients
python run_main.py classic                           # tune heuristics + kNN models on the validation split
python run_main.py hybrid                            # tune hybrid weights
for i in 0 1 2 3 4; do python run_main.py tt$i; done # Two-Tower hyper-parameter search (early stopping on validation)
python run_main.py final                             # final models on train+val -> test metrics
python run_main.py ablation                          # ablations + seed variance
python run_main.py improve                           # ensemble + MMR re-ranking
python run_cold.py user                              # user cold start
python run_cold.py item                              # item cold start
for f in 0 0.01 0.02 0.05 0.1; do python run_attack.py $f; done   # shilling-attack vulnerability
python run_production.py                             # latency, ANN, quantisation, drift, A/B sizing
python make_figures.py                               # figures
python export_results.py                             # JSON summaries
