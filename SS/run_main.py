"""Main experiment, split into resumable stages (each stage caches its output in results/cache/).

usage: python run_main.py <stage>      stages: classic hybrid tt0 tt1 tt2 tt3 final ablation improve
"""
import json, sys, time, pickle, itertools, os
import numpy as np
from recsys.data import Dataset, user_split, to_pref, binarise
from recsys.models import *
from recsys.evaluate import *
from recsys.twotower import TwoTower

OUT = "results"
os.makedirs(f"{OUT}/cache", exist_ok=True)
ds = Dataset("data")
tr, va, te = user_split(ds.plays, seed=0)
trva = tr + va
T = ds.tag_tfidf()
Wtr, Wtrva = to_pref(tr), to_pref(trva)
pop_tr = np.asarray(binarise(tr).sum(0)).ravel()
pop_trva = np.asarray(binarise(trva).sum(0)).ravel()
ev_test = Evaluator(pop_trva, te, T)
t00 = time.time()
TT_CFGS = [dict(temperature=0.05, hist_drop=0.3), dict(temperature=0.1, hist_drop=0.3),
           dict(temperature=0.2, hist_drop=0.3), dict(temperature=0.1, hist_drop=0.5),
           dict(temperature=0.1, hist_drop=0.3, hist_aug="truncate")]


def say(*a):
    print(f"[{time.time() - t00:6.0f}s]", *a, flush=True)


def val_ndcg(S):
    return ndcg_at_k(topk_indices(S, 10, exclude=tr), va, 10)


def load(name, default=None):
    p = f"{OUT}/cache/{name}.pkl"
    return pickle.load(open(p, "rb")) if os.path.exists(p) else default


def save(name, obj):
    pickle.dump(obj, open(f"{OUT}/cache/{name}.pkl", "wb"))


stage = sys.argv[1]

if stage == "classic":
    tune, best = {}, {}
    for n in (1, 3, 5):
        tune[f"colisten_seeds={n}"] = val_ndcg(CoListened(n).fit(Wtr).score(Wtr))
    best["colisten"] = max((1, 3, 5), key=lambda n: tune[f"colisten_seeds={n}"])
    for k, a in itertools.product((20, 50, 100, 200), (0.0, 1.0)):
        tune[f"userknn_k={k}_alpha={a}"] = val_ndcg(UserKNN(k, a).fit(Wtr).score(Wtr))
    best["userknn"] = max(((k, a) for k in (20, 50, 100, 200) for a in (0.0, 1.0)), key=lambda x: tune[f"userknn_k={x[0]}_alpha={x[1]}"])
    for k, sh in itertools.product((20, 50, 100), (0.0, 10.0, 30.0)):
        tune[f"itemknn_k={k}_shrink={sh}"] = val_ndcg(ItemKNN(k, sh).fit(Wtr).score(Wtr))
        say("itemknn", k, sh, tune[f"itemknn_k={k}_shrink={sh}"])
    best["itemknn"] = max(((k, s) for k in (20, 50, 100) for s in (0.0, 10.0, 30.0)), key=lambda x: tune[f"itemknn_k={x[0]}_shrink={x[1]}"])
    save("classic", dict(tune=tune, best=best))
    say("best", best)

elif stage == "hybrid":
    c = load("classic"); best = c["best"]
    m_item = ItemKNN(*best["itemknn"]).fit(Wtr); m_user = UserKNN(*best["userknn"]).fit(Wtr); m_cont = ContentBased().fit(Wtr, tags=T)
    Sn = [Hybrid._norm(m.score(Wtr)) for m in (m_item, m_cont, m_user)]
    hy = {}
    for wi in range(0, 11):
        for wc in range(0, 11 - wi):
            w = (wi / 10, wc / 10, (10 - wi - wc) / 10)
            hy[w] = val_ndcg(w[0] * Sn[0] + w[1] * Sn[1] + w[2] * Sn[2])
    bw = max(hy, key=hy.get)
    save("hybrid", dict(grid=hy, best=bw))
    say("best hybrid weights (item, content, user)", bw, hy[bw])

elif stage.startswith("tt") and stage[2:].isdigit():
    i = int(stage[2:]); cfg = TT_CFGS[i]
    m = TwoTower(ds.n_items, T.shape[1], seed=0, **cfg)
    m.fit(Wtr, tags=T, epochs=20, callback=lambda mm: val_ndcg(mm.score(Wtr)), eval_every=2, patience=3, verbose=False)
    ep_best = [h["epoch"] for h in m.history if h.get("best")][-1]
    save(stage, dict(cfg=cfg, val_ndcg=m.best_val, best_epoch=ep_best, history=m.history))
    say(stage, cfg, "val ndcg", m.best_val, "best epoch", ep_best)

else:
    c = load("classic"); best = c["best"]; bw = load("hybrid")["best"]
    tt_res = [load(f"tt{i}") for i in range(5)]
    bt = max(tt_res, key=lambda r: r["val_ndcg"])
    cfg, n_ep = bt["cfg"], max(bt["best_epoch"], 2)

    def build_classic():
        mods = {}
        mods["Popularity"] = Popularity().fit(Wtrva)
        mods["Co-listened (heuristic)"] = CoListened(best["colisten"]).fit(Wtrva)
        mods["Friends' picks (heuristic)"] = FriendsPicks().fit(Wtrva, friends=ds.friends)
        mods["Content-based (tags)"] = ContentBased().fit(Wtrva, tags=T)
        mods["User-based kNN"] = UserKNN(*best["userknn"]).fit(Wtrva)
        mods["Item-based kNN"] = ItemKNN(*best["itemknn"]).fit(Wtrva)
        mods["Hybrid (classic)"] = Hybrid([mods["Item-based kNN"], mods["Content-based (tags)"], mods["User-based kNN"]], bw, "Hybrid (classic)")
        return mods

    def load_tt(params):
        m = TwoTower(ds.n_items, T.shape[1], seed=0, **cfg); m.p = params; m.T = T.astype(np.float32); return m

    if stage == "final":
        mods = build_classic()
        say("two-tower final", cfg, "epochs", n_ep)
        tt = TwoTower(ds.n_items, T.shape[1], seed=0, **cfg).fit(Wtrva, tags=T, epochs=n_ep, verbose=False)
        save("tt_final_params", tt.p); mods["Two-Tower"] = tt
        results, timing, recs = {}, {}, {}
        for name, m in mods.items():
            t = time.time(); S = m.score(Wtrva); timing[name] = time.time() - t
            recs[name] = topk_indices(S, 20, exclude=trva)
            results[name] = ev_test.evaluate(recs[name])
            say(f"{name:30s} R@10 {results[name]['Recall@10']:.4f} NDCG@10 {results[name]['NDCG@10']:.4f} "
                f"cov {results[name]['Coverage@10']:.3f} div {results[name]['Diversity@10']:.3f}")
        save("final", dict(results=results, timing=timing, recs=recs, tt_history=tt.history, cfg=cfg, n_ep=n_ep))

    elif stage == "ablation":
        abl = {}
        for label, kw in {"Two-Tower (ID only, no tags)": dict(use_tags=False),
                          "Two-Tower (no log-Q correction)": dict(logq_beta=0.0),
                          "Two-Tower (log-Q beta=0.5)": dict(logq_beta=0.5)}.items():
            c2 = dict(cfg); c2.update(kw)
            m = TwoTower(ds.n_items, T.shape[1], seed=0, **c2).fit(Wtrva, tags=T, epochs=n_ep, verbose=False)
            abl[label] = ev_test.evaluate(topk_indices(m.score(Wtrva), 20, exclude=trva))
            say(f"{label:34s} NDCG@10 {abl[label]['NDCG@10']:.4f} avgpop {abl[label]['AvgPopularity@10']:.0f} cov {abl[label]['Coverage@10']:.3f}")
        seeds = []
        for sd in (1, 2):
            m = TwoTower(ds.n_items, T.shape[1], seed=sd, **cfg).fit(Wtrva, tags=T, epochs=n_ep, verbose=False)
            seeds.append(ev_test.evaluate(topk_indices(m.score(Wtrva), 20, exclude=trva), ks=(10,))["NDCG@10"])
        abl["seeds_ndcg10"] = seeds
        save("ablation", abl); say("seeds", seeds)

    elif stage == "improve":
        fin = load("final"); results, recs = fin["results"], fin["recs"]
        mods = build_classic(); tt = load_tt(load("tt_final_params"))
        norm = Hybrid._norm
        S_tt, S_hy = norm(tt.score(Wtrva)), norm(mods["Hybrid (classic)"].score(Wtrva))
        # ensemble weight tuned on validation using train-only models
        m_item = ItemKNN(*best["itemknn"]).fit(Wtr); m_user = UserKNN(*best["userknn"]).fit(Wtr); m_cont = ContentBased().fit(Wtr, tags=T)
        tt_val = TwoTower(ds.n_items, T.shape[1], seed=0, **cfg).fit(Wtr, tags=T, epochs=n_ep, verbose=False)
        Sv_tt = norm(tt_val.score(Wtr)); Sv_hy = norm(Hybrid([m_item, m_cont, m_user], bw).score(Wtr))
        ens = {w / 10: val_ndcg(w / 10 * Sv_tt + (1 - w / 10) * Sv_hy) for w in range(0, 11)}
        bwe = max(ens, key=ens.get); say("ensemble weight", bwe, ens[bwe])
        S_ens = bwe * S_tt + (1 - bwe) * S_hy
        name = "Ensemble (Two-Tower + classic hybrid)"
        recs[name] = topk_indices(S_ens, 20, exclude=trva); results[name] = ev_test.evaluate(recs[name])
        item_emb = tt.item_embeddings()
        mmr = {}
        for lam in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
            r = mmr_rerank(S_tt, item_emb, k=20, lam=lam, exclude=trva)
            mmr[lam] = ev_test.evaluate(r)
            say(f"MMR lambda={lam}: NDCG@10 {mmr[lam]['NDCG@10']:.4f} div {mmr[lam]['Diversity@10']:.3f} cov {mmr[lam]['Coverage@10']:.3f}")
        r = mmr_rerank(S_ens, item_emb, k=20, lam=0.8, exclude=trva)
        name2 = "Ensemble + MMR (lambda=0.8)"
        recs[name2] = r; results[name2] = ev_test.evaluate(r)
        say(name, results[name]["NDCG@10"], name2, results[name2]["NDCG@10"])
        save("improve", dict(results=results, recs=recs, mmr=mmr, ens_grid=ens, ens_w=bwe))
        np.savez_compressed(f"{OUT}/cache/item_emb.npz", item_emb=item_emb, pop=pop_trva)
