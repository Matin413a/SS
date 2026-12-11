"""Production-readiness experiments: serving latency, ANN (IVF) retrieval, quantisation, drift (PSI), A/B sizing."""
import json, time
import numpy as np
from scipy import stats
from sklearn.cluster import KMeans, MiniBatchKMeans
from common import *

t00 = time.time()
say = lambda *a: print(f"[{time.time() - t00:5.0f}s]", *a, flush=True)
ds = Dataset("data"); T = ds.tag_tfidf()
best, bw, cfg, n_ep = tuned()
tr, va, te = user_split(ds.plays, seed=0); trva = tr + va
Wtrva = to_pref(trva)
pop = np.asarray(binarise(trva).sum(0)).ravel()
tt = TwoTower(ds.n_items, T.shape[1], seed=0, **cfg); tt.p = load_cache("tt_final_params"); tt.T = T.astype(np.float32)
V = tt.item_embeddings().astype(np.float32)
Uemb = tt.user_embeddings(Wtrva).astype(np.float32)
out = {}
n_params = int(sum(v.size for v in tt.p.values()))
out["n_params"] = n_params
out["item_index_MB_fp32"] = V.nbytes / 1e6

def bench(fn, reps):
    fn(); t = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t) / reps * 1000

def topk_exact(q, M, k=20):
    s = q @ M.T
    p = np.argpartition(-s, k, axis=1)[:, :k]
    return np.take_along_axis(p, np.argsort(-np.take_along_axis(s, p, 1), 1), 1)

# 1. exact retrieval latency vs catalogue size (synthetic catalogues built from real embeddings + noise)
rng = np.random.default_rng(0)
lat = []
q1, q256 = Uemb[:1], Uemb[:32]
for n in (17632, 100_000, 500_000, 1_000_000):
    M = V[rng.integers(0, len(V), n)] + 0.05 * rng.standard_normal((n, V.shape[1])).astype(np.float32)
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    lat.append(dict(n_items=n, single_ms=bench(lambda: topk_exact(q1, M), 5), batch32_ms_per_user=bench(lambda: topk_exact(q256, M), 1) / 32))
    say("exact", lat[-1])
out["exact_latency"] = lat

# 2. IVF approximate search: real catalogue and the 1M synthetic catalogue
def ivf_build(M, n_clusters, seed=0):
    km = MiniBatchKMeans(n_clusters, random_state=seed, n_init=1, batch_size=4096, max_iter=30).fit(M[rng.choice(len(M), min(len(M), 60000), replace=False)])
    C = km.cluster_centers_.astype(np.float32); C /= np.linalg.norm(C, axis=1, keepdims=True)
    assign = np.concatenate([np.argmax(M[s:s + 50000] @ C.T, 1) for s in range(0, len(M), 50000)])
    order = np.argsort(assign); bounds = np.searchsorted(assign[order], np.arange(n_clusters + 1))
    return C, order, bounds

def ivf_search(q, M, C, order, bounds, nprobe, k=20):
    cl = np.argpartition(-(q @ C.T), nprobe)[:nprobe]
    idx = np.concatenate([order[bounds[c]:bounds[c + 1]] for c in cl])
    s = M[idx] @ q
    return idx[np.argsort(-s)[:k]]

ann = []
for label, M, ncl in (("real_17k", V, 64), ("synthetic_1M", M, 1024)):
    C, order, bounds = ivf_build(M, ncl)
    qs = Uemb[:200]
    exact = topk_exact(qs, M)
    for nprobe in (1, 2, 4, 8, 16, 32):
        rec = np.mean([len(set(ivf_search(qs[i], M, C, order, bounds, nprobe)) & set(exact[i])) / 20 for i in range(len(qs))])
        ms = bench(lambda: [ivf_search(qs[i], M, C, order, bounds, nprobe) for i in range(20)], 2) / 20
        ann.append(dict(catalogue=label, n_clusters=ncl, nprobe=nprobe, recall_vs_exact=float(rec), ms_per_query=ms))
        say(ann[-1])
out["ann"] = ann

# 3. quantisation of the item index: effect on real test accuracy
ev = Evaluator(pop, te, T)
q_res = {}
for name, Vq in (("float32", V), ("float16", V.astype(np.float16).astype(np.float32)),
                 ("int8", (np.round(V / np.abs(V).max() * 127) / 127 * np.abs(V).max()).astype(np.float32))):
    S = Uemb @ Vq.T
    r = ev.evaluate(topk_indices(S, 20, exclude=trva), ks=(10,))
    q_res[name] = dict(NDCG10=r["NDCG@10"], Recall10=r["Recall@10"], index_MB=V.size * {"float32": 4, "float16": 2, "int8": 1}[name] / 1e6)
out["quantisation"] = q_res; say(q_res)

# 4. drift monitoring example: PSI of the popularity distribution of what users interact with
def psi(a, b, bins):
    pa = np.histogram(a, bins)[0] / len(a) + 1e-6; pb = np.histogram(b, bins)[0] / len(b) + 1e-6
    return float(((pa - pb) * np.log(pa / pb)).sum())
logpop = np.log1p(pop)
bins = np.quantile(logpop[trva.indices], np.linspace(0, 1, 11)); bins[0] -= 1e-6; bins[-1] += 1e-6
tei = te.indices
rng2 = np.random.default_rng(3)
fake_shift = rng2.choice(trva.indices, size=len(tei))                     # same distribution
niche_shift = np.concatenate([tei[:len(tei) // 2], rng2.choice(np.where(pop <= 2)[0], len(tei) - len(tei) // 2)])  # simulated taste drift to niche
out["psi"] = dict(train_vs_test=psi(logpop[trva.indices], logpop[tei], bins),
                  train_vs_resampled_train=psi(logpop[trva.indices], logpop[fake_shift], bins),
                  train_vs_simulated_niche_drift=psi(logpop[trva.indices], logpop[niche_shift], bins))
say(out["psi"])

# 5. A/B test sizing (two-proportion z-test), illustrative baseline rates
def n_per_arm(p0, rel_lift, alpha=0.05, power=0.8):
    p1 = p0 * (1 + rel_lift); za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pb = (p0 + p1) / 2
    return int(np.ceil(((za * np.sqrt(2 * pb * (1 - pb)) + zb * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2) / (p1 - p0) ** 2))
out["ab_sizes"] = {f"base={p0}_lift={l}": n_per_arm(p0, l) for p0 in (0.05, 0.10, 0.20) for l in (0.02, 0.05, 0.10)}
say(out["ab_sizes"])
json.dump(out, open(f"{OUT}/production.json", "w"), indent=1)
