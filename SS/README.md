# Music recommender system – Last.fm (HetRec 2011)

Course task **RecSys_413**: build, evaluate and analyse a recommender system for a music-streaming service.
Report: `RecSys_Report.docx`.

## What is implemented
| Group | Models |
|---|---|
| Non-model heuristics | Popularity · Co-listened ("listeners also like", seeds = top-5 played artists) · Friends' picks (social graph) |
| Classic | Content-based (tag TF-IDF) · User-based kNN · Item-based kNN (shrunk cosine) · weighted Hybrid |
| Modern | **Two-Tower** retrieval model (user tower over listening history, item tower over artist-id + tag features, in-batch sampled softmax with log-Q correction) written in **pure NumPy with manual back-propagation** (gradients verified in `tests/test_gradients.py`) |
| Improvements | Two-Tower + classic-hybrid ensemble · MMR diversity re-ranking · history-length augmentation for cold-start users |

Experiments: ablations (tags, log-Q), user/item cold start, shilling (push) attack, serving latency / ANN (IVF) / int8 quantisation,
PSI drift example, A/B-test sizing.

## Quick start
```bash
pip install -r requirements.txt
# put the 5 .dat files of hetrec2011-lastfm-2k into data/   (see data/README.md)
bash run_all.sh            # ~25 min on 1 CPU core; every stage caches its output in results/cache/
```
Each stage can also be run alone, e.g. `python run_main.py final`.

## Layout
```
recsys/data.py       loading, tag TF-IDF, per-user train/val/test split (incl. cold-item split)
recsys/models.py     heuristics, content-based, kNN models, hybrid
recsys/twotower.py   NumPy Two-Tower model (manual gradients, Adam, early stopping)
recsys/evaluate.py   Recall/Precision/NDCG/MAP/HitRate + coverage, novelty, popularity, tail, Gini, diversity; MMR
run_main.py          tuning -> final test evaluation -> ablations -> improvements (staged)
run_cold.py          cold-start experiments      run_attack.py   push-attack experiment
run_production.py    latency / ANN / quantisation / PSI / A-B sizing      make_figures.py  all figures
results/             JSON metrics + figures used in the report
```

## Evaluation protocol
Per-user random split of each user's artists: 70 % train / 10 % validation / 20 % test (seed 0). Hyper-parameters are tuned on
validation (NDCG@10); final models are refit on train+validation and evaluated on test, with already-known artists excluded from
the ranking. Implicit feedback = log(1+plays).

## Headline results (test set)
| Model | Recall@10 | NDCG@10 | Coverage@10 |
|---|---|---|---|
| Popularity | 0.071 | 0.080 | 0.001 |
| Classic hybrid | 0.187 | 0.229 | 0.099 |
| Two-Tower | 0.194 | 0.225 | 0.164 |
| Ensemble + MMR | 0.212 | 0.255 | 0.127 |

Note: the sandbox used to develop this had no PyTorch, hence the NumPy implementation; the architecture maps 1:1 to a PyTorch/TF model.
