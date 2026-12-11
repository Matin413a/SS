"""Cold-start experiments: (a) users with very short histories, (b) brand-new artists."""
import json, time, sys
import numpy as np, scipy.sparse as sp
from common import *

t00 = time.time()
say = lambda *a: print(f"[{time.time() - t00:5.0f}s]", *a, flush=True)
ds = Dataset("data")
T = ds.tag_tfidf()
best, bw, cfg, n_ep = tuned()
part = sys.argv[1]
out = {}

if part == "user":
    tr, va, te = user_split(ds.plays, seed=0)
    trva = tr + va
    Wtrva = to_pref(trva)
    pop = np.asarray(binarise(trva).sum(0)).ravel()
    mods = build_classic(Wtrva, T, ds.friends, best, bw)
    tt = TwoTower(ds.n_items, T.shape[1], seed=0, **cfg)
    tt.p = load_cache("tt_final_params"); tt.T = T.astype(np.float32)
    mods["Two-Tower"] = tt
    tt0 = TwoTower(ds.n_items, T.shape[1], seed=0, temperature=0.1, hist_drop=0.3)
    tt0.p = load_cache("tt_final_params_noaug"); tt0.T = T.astype(np.float32)
    mods["Two-Tower (dropout only)"] = tt0
    ens_w = load_cache("improve")["ens_w"]
    rng = np.random.default_rng(0)
    ev = Evaluator(pop, te, T)
    res = {}
    for n in (1, 3, 5, 10, 20, 34):
        # truncated history: keep n random items of each user's history (all if n >= history size)
        rows, cols, vals = [], [], []
        for u in range(Wtrva.shape[0]):
            c = Wtrva.indices[Wtrva.indptr[u]:Wtrva.indptr[u + 1]]
            v = Wtrva.data[Wtrva.indptr[u]:Wtrva.indptr[u + 1]]
            sel = rng.permutation(len(c))[:n]
            rows += [u] * len(sel); cols += c[sel].tolist(); vals += v[sel].tolist()
        H = sp.csr_matrix((vals, (rows, cols)), shape=Wtrva.shape, dtype=np.float32)
        res[n] = {}
        for name, m in mods.items():
            S = m.score(H)
            res[n][name] = ndcg_at_k(topk_indices(S, 10, exclude=trva), te, 10)
        say("history", n, {k: round(v, 3) for k, v in res[n].items()})
    json.dump(res, open(f"{OUT}/cold_user.json", "w"), indent=1)

if part == "item":
    rng = np.random.default_rng(7)
    listeners = np.asarray(binarise(ds.plays).sum(0)).ravel()
    elig = np.where(listeners >= 3)[0]
    cold = rng.choice(elig, size=int(0.10 * len(elig)), replace=False)
    cold_mask = np.zeros(ds.n_items, bool); cold_mask[cold] = True
    has_tag = np.asarray(T.getnnz(axis=1)).ravel() > 0
    tr, va, te = user_split(ds.plays, seed=0, cold_items=cold)
    trva = tr + va
    Wtrva = to_pref(trva)
    pop = np.asarray(binarise(trva).sum(0)).ravel()
    say("cold items", len(cold), "tagged share", has_tag[cold].mean(), "cold test interactions", int(cold_mask[te.indices].sum()))
    mods = build_classic(Wtrva, T, ds.friends, best, bw)
    for label, kw in (("Two-Tower (ID only)", dict(use_tags=False)), ("Two-Tower (ID + tags)", {})):
        c = dict(cfg); c.update(kw)
        m = TwoTower(ds.n_items, T.shape[1], seed=0, **c).fit(Wtrva, tags=T, epochs=n_ep, verbose=False)
        m.set_cold_items(cold)
        mods[label] = m
    tei = te.tocsr()
    test_sets = [set(tei.indices[tei.indptr[u]:tei.indptr[u + 1]]) for u in range(ds.n_users)]
    ev = Evaluator(pop, te, T)
    res = {}
    for name, m in mods.items():
        S = m.score(Wtrva)
        recs = topk_indices(S, 20, exclude=trva)
        r = ev.evaluate(recs, ks=(10,))
        def crec(mask):
            h = t = 0
            for u in range(ds.n_users):
                tl = {i for i in test_sets[u] if mask[i]}
                t += len(tl); h += len(tl & set(recs[u].tolist()))
            return h / max(t, 1)
        res[name] = {"NDCG@10": r["NDCG@10"], "ColdRecall@20_all": crec(cold_mask), "ColdRecall@20_tagged": crec(cold_mask & has_tag),
                     "ColdShare@10": float(cold_mask[recs[:, :10]].mean())}
        say(f"{name:28s}", {k: round(v, 4) for k, v in res[name].items()})
    res["_info"] = {"n_cold": int(len(cold)), "tagged_share": float(has_tag[cold].mean())}
    json.dump(res, open(f"{OUT}/cold_item.json", "w"), indent=1)
