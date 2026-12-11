"""Generate all figures and the qualitative example used in the report."""
import json, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import *

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
FIG = f"{OUT}/figures"
C = {"base": "#9aa5b1", "classic": "#4c78a8", "hyb": "#f58518", "tt": "#54a24b", "ens": "#b279a2"}
ds = Dataset("data"); T = ds.tag_tfidf()
imp = load_cache("improve"); fin = load_cache("final"); abl = load_cache("ablation")
R = imp["results"]
order = ["Popularity", "Co-listened (heuristic)", "Friends' picks (heuristic)", "Content-based (tags)", "User-based kNN", "Item-based kNN",
         "Hybrid (classic)", "Two-Tower", "Ensemble (Two-Tower + classic hybrid)", "Ensemble + MMR (lambda=0.8)"]
short = {"Popularity": "Popularity", "Co-listened (heuristic)": "Co-listened", "Friends' picks (heuristic)": "Friends' picks",
         "Content-based (tags)": "Content (tags)", "User-based kNN": "User kNN", "Item-based kNN": "Item kNN", "Hybrid (classic)": "Classic hybrid",
         "Two-Tower": "Two-Tower", "Ensemble (Two-Tower + classic hybrid)": "Ensemble", "Ensemble + MMR (lambda=0.8)": "Ensemble+MMR"}
col = {"Popularity": C["base"], "Co-listened (heuristic)": C["base"], "Friends' picks (heuristic)": C["base"], "Content-based (tags)": C["classic"],
       "User-based kNN": C["classic"], "Item-based kNN": C["classic"], "Hybrid (classic)": C["hyb"], "Two-Tower": C["tt"],
       "Ensemble (Two-Tower + classic hybrid)": C["ens"], "Ensemble + MMR (lambda=0.8)": C["ens"]}

# ---- 1. data exploration
ua = ds.plays.tocsr()
listeners = np.asarray((ua > 0).sum(0)).ravel(); per_user = np.asarray((ua > 0).sum(1)).ravel()
tags_per_art = np.asarray((ds.tag_counts > 0).sum(1)).ravel()
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
a = ax[0, 0]; s = np.sort(listeners)[::-1]; a.loglog(np.arange(1, len(s) + 1), s, color=C["classic"]); a.set_xlabel("artist rank"); a.set_ylabel("listeners"); a.set_title("Long tail of artist popularity")
a = ax[0, 1]; a.hist(np.log10(ua.data), bins=40, color=C["classic"]); a.set_xlabel("log10(play count)"); a.set_ylabel("user-artist pairs"); a.set_title("Play counts are heavy-tailed")
a = ax[0, 2]; a.hist(per_user, bins=range(0, 52, 2), color=C["classic"]); a.set_xlabel("artists per user"); a.set_title("Profile size (capped at 50)")
a = ax[1, 0]; cum = np.cumsum(s) / s.sum(); a.plot(np.arange(1, len(s) + 1) / len(s) * 100, cum * 100, color=C["hyb"]); a.set_xlabel("% of artists (most popular first)"); a.set_ylabel("% of all listens"); a.set_title("Concentration of listening")
a = ax[1, 1]; a.hist(np.minimum(tags_per_art, 60), bins=30, color=C["tt"]); a.set_xlabel("distinct tags per artist (clipped at 60)"); a.set_title(f"{(tags_per_art>0).mean()*100:.0f}% of artists have >=1 tag")
fr = np.asarray(ds.friends.sum(1)).ravel(); a = ax[1, 2]; a.hist(fr, bins=30, color=C["tt"]); a.set_xlabel("friends per user"); a.set_title("Social graph")
plt.tight_layout(); plt.savefig(f"{FIG}/01_data_exploration.png"); plt.close()

# ---- 2. accuracy comparison
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for a, m in zip(ax, ("Recall@10", "NDCG@10")):
    vals = [R[k][m] for k in order]; a.barh([short[k] for k in order][::-1], vals[::-1], color=[col[k] for k in order][::-1])
    for i, v in enumerate(vals[::-1]): a.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
    a.set_title(m + " (test set)"); a.set_xlim(0, max(vals) * 1.15)
plt.tight_layout(); plt.savefig(f"{FIG}/02_accuracy.png"); plt.close()

# ---- 3. beyond accuracy
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for a, (m, t) in zip(ax, (("Coverage@10", "Catalogue coverage@10"), ("AvgPopularity@10", "Mean popularity of recommended artists"), ("Diversity@10", "Intra-list diversity@10 (tag space)"))):
    vals = [R[k][m] for k in order]; a.barh([short[k] for k in order][::-1], vals[::-1], color=[col[k] for k in order][::-1]); a.set_title(t)
    if m == "AvgPopularity@10": a.set_xscale("log")
plt.tight_layout(); plt.savefig(f"{FIG}/03_beyond_accuracy.png"); plt.close()
fig, a = plt.subplots(figsize=(6.5, 4.5))
for k in order:
    a.scatter(R[k]["Coverage@10"], R[k]["NDCG@10"], s=70, color=col[k]); a.annotate(short[k], (R[k]["Coverage@10"], R[k]["NDCG@10"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
a.set_xlabel("Coverage@10"); a.set_ylabel("NDCG@10"); a.set_title("Accuracy vs. coverage trade-off")
plt.savefig(f"{FIG}/04_accuracy_vs_coverage.png"); plt.close()

# ---- 5. two-tower training curve
h = [x for x in fin["tt_history"]]; tune_h = load_cache("tt4")["history"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot([x["epoch"] for x in tune_h], [x["loss"] for x in tune_h], marker="o", color=C["tt"]); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("in-batch softmax loss"); ax[0].set_title("Training loss")
v = [(x["epoch"], x["val"]) for x in tune_h if "val" in x]; ax[1].plot(*zip(*v), marker="o", color=C["hyb"]); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation NDCG@10"); ax[1].set_title("Validation (early stopping at epoch 8)")
plt.tight_layout(); plt.savefig(f"{FIG}/05_twotower_training.png"); plt.close()

# ---- 6. popularity-bias ablation
labs = ["Two-Tower (no log-Q correction)", "Two-Tower (log-Q beta=0.5)", "Two-Tower"]
vals = {"Two-Tower (no log-Q correction)": abl["Two-Tower (no log-Q correction)"], "Two-Tower (log-Q beta=0.5)": abl["Two-Tower (log-Q beta=0.5)"], "Two-Tower": R["Two-Tower"]}
nm = {"Two-Tower (no log-Q correction)": "beta=0\n(no correction)", "Two-Tower (log-Q beta=0.5)": "beta=0.5", "Two-Tower": "beta=1\n(full correction)"}
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for a, (m, t) in zip(ax, (("NDCG@10", "NDCG@10"), ("AvgPopularity@10", "Mean listeners of recommended artists"), ("Coverage@10", "Coverage@10"))):
    a.bar([nm[l] for l in labs], [vals[l][m] for l in labs], color=[C["base"], C["hyb"], C["tt"]]); a.set_title(t)
    for i, l in enumerate(labs): a.text(i, vals[l][m], f"{vals[l][m]:.3g}", ha="center", va="bottom", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG}/06_logq_ablation.png"); plt.close()

# ---- 7. MMR trade-off
lam = sorted(imp["mmr"].keys(), reverse=True)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot([imp["mmr"][l]["Diversity@10"] for l in lam], [imp["mmr"][l]["NDCG@10"] for l in lam], marker="o", color=C["tt"])
for l in lam: ax[0].annotate(f"λ={l}", (imp["mmr"][l]["Diversity@10"], imp["mmr"][l]["NDCG@10"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax[0].set_xlabel("Diversity@10"); ax[0].set_ylabel("NDCG@10"); ax[0].set_title("MMR re-ranking: accuracy vs diversity")
ax[1].plot([str(l) for l in lam], [imp["mmr"][l]["Coverage@10"] for l in lam], marker="o", color=C["hyb"]); ax[1].set_xlabel("λ (1 = no re-ranking)"); ax[1].set_ylabel("Coverage@10"); ax[1].set_title("Catalogue coverage")
plt.tight_layout(); plt.savefig(f"{FIG}/07_mmr.png"); plt.close()

# ---- 8. cold-start users
cu = json.load(open(f"{OUT}/cold_user.json")); ns = list(cu.keys())
fig, a = plt.subplots(figsize=(8, 4.6))
styles = {"Popularity": ("--", C["base"]), "Co-listened (heuristic)": ("-", "#7f7f7f"), "Content-based (tags)": ("-", "#8c564b"), "User-based kNN": ("-", C["classic"]),
          "Item-based kNN": ("-", "#17becf"), "Hybrid (classic)": ("-", C["hyb"]), "Two-Tower": ("-", C["tt"]), "Two-Tower (dropout only)": ("--", C["tt"])}
for m, (ls, c) in styles.items(): a.plot(ns, [cu[n][m] for n in ns], ls=ls, color=c, marker="o", ms=4, label=m, lw=2.2 if m == "Two-Tower" else 1.4)
a.set_xlabel("number of listened artists known for the user"); a.set_ylabel("NDCG@10"); a.set_title("User cold start: accuracy vs. history length"); a.legend(fontsize=8, ncol=2)
plt.savefig(f"{FIG}/08_cold_start_users.png"); plt.close()

# ---- 9. cold-start items
ci = json.load(open(f"{OUT}/cold_item.json")); names = [k for k in ci if not k.startswith("_")]
fig, a = plt.subplots(figsize=(8, 4.4))
v = [ci[k]["ColdRecall@20_all"] for k in names]; a.barh(names[::-1], v[::-1], color=[C["tt"] if "tags" in k or "Content" in k else C["base"] for k in names][::-1])
for i, x in enumerate(v[::-1]): a.text(x + 0.005, i, f"{x:.3f}", va="center", fontsize=8)
a.set_xlabel("Recall@20 on brand-new artists (never seen in training)"); a.set_title("Item cold start")
plt.savefig(f"{FIG}/09_cold_start_items.png"); plt.close()

# ---- 10. attack
fracs = [0.0, 0.01, 0.02, 0.05, 0.1]; att = {f: json.load(open(f"{OUT}/attack_{f}.json"))["summary"] for f in fracs}
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for m in ["Popularity", "Co-listened (heuristic)", "Content-based (tags)", "User-based kNN", "Item-based kNN", "Hybrid (classic)", "Two-Tower"]:
    ax[0].plot([f * 100 for f in fracs], [att[f][m]["exposure"] * 100 for f in fracs], marker="o", label=m, lw=2.2 if m == "Two-Tower" else 1.3)
    ax[1].plot([f * 100 for f in fracs], [att[f][m]["ndcg"] for f in fracs], marker="o", label=m, lw=2.2 if m == "Two-Tower" else 1.3)
ax[0].set_xlabel("fake users (% of genuine users)"); ax[0].set_ylabel("target exposure@10 (% of users)"); ax[0].set_title("Push attack: target artist exposure"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("fake users (% of genuine users)"); ax[1].set_ylabel("NDCG@10 of genuine users"); ax[1].set_title("Collateral effect on accuracy")
plt.tight_layout(); plt.savefig(f"{FIG}/10_attack.png"); plt.close()

# ---- 11. production: latency and ANN
pr = json.load(open(f"{OUT}/production.json"))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
el = pr["exact_latency"]; ax[0].plot([e["n_items"] for e in el], [e["single_ms"] for e in el], marker="o", label="exact, 1 query"); ax[0].plot([e["n_items"] for e in el], [e["batch32_ms_per_user"] for e in el], marker="o", label="exact, batched (per user)")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("catalogue size"); ax[0].set_ylabel("ms per request"); ax[0].set_title("Exact retrieval latency (NumPy, 1 CPU core)"); ax[0].legend()
for lab, mk in (("real_17k", "o"), ("synthetic_1M", "s")):
    rows = [r for r in pr["ann"] if r["catalogue"] == lab]; ax[1].plot([r["ms_per_query"] for r in rows], [r["recall_vs_exact"] for r in rows], marker=mk, label=lab.replace("_", " "))
    for r in rows: ax[1].annotate(f"{r['nprobe']}", (r["ms_per_query"], r["recall_vs_exact"]), fontsize=7, xytext=(3, -9), textcoords="offset points")
ax[1].set_xscale("log"); ax[1].set_xlabel("ms per query"); ax[1].set_ylabel("recall@20 vs exact search"); ax[1].set_title("IVF index: recall/latency (labels = nprobe)"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{FIG}/11_latency_ann.png"); plt.close()

# ---- 12. embedding map
ie = np.load(f"{OUT}/cache/item_emb.npz"); V, pop = ie["item_emb"], ie["pop"]
tag_df = np.asarray((ds.tag_counts > 0).sum(0)).ravel()
groups = {"rock": ["rock", "alternative", "indie", "punk"], "metal": ["metal", "death metal", "black metal", "heavy metal"], "pop": ["pop", "dance", "female vocalists"],
          "electronic": ["electronic", "electronica", "ambient", "techno", "trance"], "hip-hop": ["hip-hop", "rap", "hip hop"], "jazz/classical": ["jazz", "classical", "blues"]}
tagname = {n: j for j, n in enumerate(ds.tag_names)}
tc = ds.tag_counts.tocsc()
cls = np.full(ds.n_items, -1)
score = np.zeros((ds.n_items, len(groups)))
for gi, (g, tl) in enumerate(groups.items()):
    for t in tl:
        if t in tagname: score[:, gi] += np.asarray(tc[:, tagname[t]].todense()).ravel()
has = score.sum(1) > 0; cls[has] = score[has].argmax(1)
top = np.argsort(-pop)[:4000]
Vc = V[top] - V[top].mean(0); _, _, vt = np.linalg.svd(Vc, full_matrices=False); P = Vc @ vt[:2].T
fig, a = plt.subplots(figsize=(7.5, 6))
a.scatter(P[cls[top] < 0, 0], P[cls[top] < 0, 1], s=3, color="#dddddd", label="other / untagged")
for gi, g in enumerate(groups):
    m = cls[top] == gi; a.scatter(P[m, 0], P[m, 1], s=6, label=g)
a.legend(markerscale=3, fontsize=8); a.set_title("Item-tower embeddings (PCA, 4,000 most popular artists)"); a.set_xticks([]); a.set_yticks([])
plt.savefig(f"{FIG}/12_embedding_map.png"); plt.close()

# ---- 13/14. diagrams
def box(a, x, y, w, h, text, fc="#e8f0fe", ec="#4c78a8", fs=9):
    a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.3)); a.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
def arrow(a, p, q): a.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color="#555", lw=1.2))
fig, a = plt.subplots(figsize=(11, 5)); a.set_xlim(0, 11); a.set_ylim(0, 5.4); a.axis("off")
box(a, 0.2, 3.9, 2.4, 0.9, "User listening history\n(log-play weighted)", "#fff4e5", "#f58518")
box(a, 3.0, 3.9, 2.0, 0.9, "Mean of history\nartist embeddings")
box(a, 5.4, 3.9, 2.4, 0.9, "MLP 64→128 (ReLU)→64")
box(a, 8.2, 3.9, 1.6, 0.9, "L2-normalise\nuser vector u", "#e6f4ea", "#54a24b")
box(a, 0.2, 0.6, 2.4, 0.9, "Artist id + tag TF-IDF\n(content features)", "#fff4e5", "#f58518")
box(a, 3.0, 0.6, 2.0, 0.9, "id embedding +\ntag projection")
box(a, 5.4, 0.6, 2.4, 0.9, "MLP 64→128 (ReLU)→64")
box(a, 8.2, 0.6, 1.6, 0.9, "L2-normalise\nitem vector v", "#e6f4ea", "#54a24b")
box(a, 9.9, 2.15, 1.0, 1.1, "cos(u,v)/τ\nsoftmax over\nin-batch items\n(log-Q corr.)", "#fce4ec", "#d62728", 7.5)
for x in (2.6, 5.0, 7.8): arrow(a, (x, 4.35), (x + 0.4, 4.35)); arrow(a, (x, 1.05), (x + 0.4, 1.05))
arrow(a, (9.8, 4.2), (10.2, 3.3)); arrow(a, (9.8, 1.3), (10.2, 2.15))
a.text(5.5, 5.2, "User tower", ha="center", fontweight="bold"); a.text(5.5, 0.2, "Item tower", ha="center", fontweight="bold")
plt.savefig(f"{FIG}/13_twotower_architecture.png"); plt.close()

fig, a = plt.subplots(figsize=(12, 5.6)); a.set_xlim(0, 12); a.set_ylim(0, 6); a.axis("off")
box(a, 0.2, 4.4, 2.3, 1.1, "Event stream\n(plays, skips, likes)", "#fff4e5", "#f58518")
box(a, 3.0, 4.4, 2.3, 1.1, "Feature store &\ndata validation")
box(a, 5.8, 4.4, 2.5, 1.1, "Nightly/weekly training\n(Two-Tower + classic)")
box(a, 8.8, 4.4, 2.8, 1.1, "Model registry →\nitem-embedding ANN index\n(IVF/HNSW)", "#e6f4ea", "#54a24b")
box(a, 0.2, 2.1, 2.3, 1.1, "App / API request\n(user id, context)", "#fff4e5", "#f58518")
box(a, 3.0, 2.1, 2.3, 1.1, "User tower\n(online, ~1 ms)")
box(a, 5.8, 2.1, 2.5, 1.1, "Candidate generation\nANN top-200 + CF + new-artist\nbucket")
box(a, 8.8, 2.1, 2.8, 1.1, "Ranking & re-ranking\n(business rules, MMR,\nseen-item filter)", "#e6f4ea", "#54a24b")
box(a, 3.0, 0.1, 8.6, 1.2, "Monitoring: latency, errors, coverage, popularity share, PSI drift,\nCTR / skip rate, A/B tests, fairness dashboards", "#fce4ec", "#d62728", 9)
for (p, q) in [((2.5, 4.95), (3.0, 4.95)), ((5.3, 4.95), (5.8, 4.95)), ((8.3, 4.95), (8.8, 4.95)), ((2.5, 2.65), (3.0, 2.65)), ((5.3, 2.65), (5.8, 2.65)), ((8.3, 2.65), (8.8, 2.65)), ((10.2, 4.4), (8.0, 3.2))]: arrow(a, p, q)
a.text(10.2, 1.75, "↓ response to the app (target < 100 ms end-to-end)", fontsize=8.5, va="center", ha="center")
plt.savefig(f"{FIG}/14_production_architecture.png"); plt.close()

# ---- qualitative example
rec = imp["recs"]; W = ds.plays.tocsr(); rng = np.random.default_rng(5)
q = {}
for u in rng.choice(ds.n_users, 8, replace=False):
    cols = W.indices[W.indptr[u]:W.indptr[u + 1]]; vals = W.data[W.indptr[u]:W.indptr[u + 1]]
    top5 = [ds.names[c] for c in cols[np.argsort(-vals)[:6]]]
    q[int(u)] = {"history_top": top5, **{k: [ds.names[i] for i in rec[k][u][:5]] for k in ("Popularity", "Item-based kNN", "Content-based (tags)", "Two-Tower", "Ensemble + MMR (lambda=0.8)")}}
json.dump(q, open(f"{OUT}/qualitative.json", "w"), indent=1, ensure_ascii=False)
for u, v in q.items(): print(u, v["history_top"])
