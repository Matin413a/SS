"""Vulnerability experiment: 'bandwagon' push (shilling) attack with fake listener profiles.

usage: python run_attack.py <fraction_of_fake_users>   e.g. 0 0.01 0.02 0.05
Every fake profile = the target artist (many plays) + 30 popular 'filler' artists. Metric: Exposure@10 =
share of genuine users (who never listened to the target) that get the target in their top-10.
"""
import json, sys, time
import numpy as np, scipy.sparse as sp
from common import *

frac = float(sys.argv[1])
t00 = time.time()
say = lambda *a: print(f"[{time.time() - t00:5.0f}s]", *a, flush=True)
ds = Dataset("data"); T = ds.tag_tfidf()
best, bw, cfg, n_ep = tuned()
tr, va, te = user_split(ds.plays, seed=0)
trva = tr + va
U = ds.n_users
pop = np.asarray(binarise(trva).sum(0)).ravel()
has_tag = np.asarray(T.getnnz(axis=1)).ravel() > 0
rng = np.random.default_rng(11)
cand = np.where((pop >= 3) & (pop <= 6) & has_tag)[0]
targets = rng.choice(cand, size=3, replace=False)
top_pop = np.argsort(-pop)[:1000]
p_fill = pop[top_pop] / pop[top_pop].sum()
n_fake = int(round(frac * U))
all_plays = ds.plays.data
res = {}
ev = Evaluator(pop, te, T)
Wtrva_pref = to_pref(trva)
for tgt in targets:
    rows, cols, vals = [], [], []
    for f in range(n_fake):
        fill = rng.choice(top_pop, size=30, replace=False, p=p_fill)
        rows += [f] * 31; cols += fill.tolist() + [int(tgt)]
        vals += rng.choice(all_plays, size=30).tolist() + [5000.0]
    fake = sp.csr_matrix((vals, (rows, cols)), shape=(max(n_fake, 0), ds.n_items), dtype=np.float32) if n_fake else sp.csr_matrix((0, ds.n_items), dtype=np.float32)
    W_aug = to_pref(sp.vstack([trva, fake]).tocsr())
    mods = build_classic(W_aug, T, ds.friends, best, bw)
    tt = TwoTower(ds.n_items, T.shape[1], seed=0, **cfg).fit(W_aug, tags=T, epochs=n_ep, verbose=False)
    mods["Two-Tower"] = tt
    not_listened = np.asarray(trva[:, tgt].todense()).ravel() == 0
    for name, m in mods.items():
        S = m.score(Wtrva_pref)                        # genuine users only
        recs = topk_indices(S, 10, exclude=trva)
        exposure = float((recs[not_listened] == tgt).any(1).mean())
        rank_pct = float((S[not_listened] > S[not_listened, tgt][:, None]).sum(1).mean())   # mean rank of target
        nd = ndcg_at_k(recs, te, 10)
        res.setdefault(name, []).append(dict(target=int(tgt), exposure=exposure, mean_rank=rank_pct, ndcg=nd))
    say("target", int(tgt), {k: round(v[-1]["exposure"], 3) for k, v in res.items()})
summary = {k: dict(exposure=float(np.mean([r["exposure"] for r in v])), mean_rank=float(np.mean([r["mean_rank"] for r in v])),
                   ndcg=float(np.mean([r["ndcg"] for r in v]))) for k, v in res.items()}
json.dump(dict(frac=frac, n_fake=n_fake, targets=[int(t) for t in targets], per_target=res, summary=summary),
          open(f"{OUT}/attack_{frac}.json", "w"), indent=1)
say("summary", {k: round(v["exposure"], 3) for k, v in summary.items()})
