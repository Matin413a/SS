"""Offline evaluation: accuracy, ranking quality, and beyond-accuracy metrics."""
import numpy as np
import scipy.sparse as sp


def topk_indices(scores, k, exclude=None):
    """Top-k item indices per row of a dense score matrix, excluding already-seen items."""
    S = scores.copy()
    if exclude is not None:
        ex = exclude.tocoo()
        S[ex.row, ex.col] = -np.inf
    part = np.argpartition(-S, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, part, 1), axis=1)
    return np.take_along_axis(part, order, 1)


class Evaluator:
    def __init__(self, train_pop, test, tag_vecs=None, tail_max_listeners=5):
        """train_pop: number of training listeners per item; test: CSR of held-out items."""
        self.test = test.tocsr()
        self.n_users, self.n_items = test.shape
        self.pop = np.asarray(train_pop, dtype=np.float64)
        self.tag_vecs = tag_vecs
        self.tail = self.pop <= tail_max_listeners
        self.users = np.where(np.diff(self.test.indptr) > 0)[0]
        self.test_sets = [set(self.test.indices[self.test.indptr[u]:self.test.indptr[u + 1]]) for u in range(self.n_users)]
        self.has_tag = None
        if tag_vecs is not None:
            self.has_tag = np.asarray(tag_vecs.getnnz(axis=1)).ravel() > 0

    def evaluate(self, recs, ks=(10, 20), prefix=""):
        """recs: (n_users, Kmax) array of ranked item ids. Returns a dict of metrics."""
        out = {}
        kmax = max(ks)
        recs = recs[:, :kmax]
        disc = 1.0 / np.log2(np.arange(2, kmax + 2))
        for k in ks:
            rec_k, prec_k, ndcg_k, hit_k, ap_k = [], [], [], [], []
            for u in self.users:
                ts = self.test_sets[u]
                r = recs[u, :k]
                rel = np.fromiter((i in ts for i in r), dtype=float, count=k)
                nrel = rel.sum()
                rec_k.append(nrel / len(ts))
                prec_k.append(nrel / k)
                hit_k.append(float(nrel > 0))
                dcg = (rel * disc[:k]).sum()
                idcg = disc[:min(len(ts), k)].sum()
                ndcg_k.append(dcg / idcg)
                if nrel > 0:
                    cum = np.cumsum(rel) / np.arange(1, k + 1)
                    ap_k.append((cum * rel).sum() / min(len(ts), k))
                else:
                    ap_k.append(0.0)
            out[f"{prefix}Recall@{k}"] = float(np.mean(rec_k))
            out[f"{prefix}Precision@{k}"] = float(np.mean(prec_k))
            out[f"{prefix}NDCG@{k}"] = float(np.mean(ndcg_k))
            out[f"{prefix}HitRate@{k}"] = float(np.mean(hit_k))
            out[f"{prefix}MAP@{k}"] = float(np.mean(ap_k))
        # ---- beyond accuracy (at K=10) ----
        k = 10
        r10 = recs[self.users, :k]
        out[f"{prefix}Coverage@10"] = len(np.unique(r10)) / self.n_items
        out[f"{prefix}AvgPopularity@10"] = float(self.pop[r10].mean())
        p = np.maximum(self.pop, 1) / self.n_users
        out[f"{prefix}Novelty@10"] = float((-np.log2(p[r10])).mean())
        # share of recommendation slots given to the long tail
        out[f"{prefix}TailShare@10"] = float(self.tail[r10].mean())
        # long-tail recall@20: hits on tail test items / number of tail test items
        k = 20
        tail_hits, tail_total = 0, 0
        for u in self.users:
            ts = self.test_sets[u]
            tl = {i for i in ts if self.tail[i]}
            tail_total += len(tl)
            tail_hits += len(tl & set(recs[u, :k].tolist()))
        out[f"{prefix}TailRecall@20"] = tail_hits / max(tail_total, 1)
        # item exposure Gini over the catalogue
        counts = np.bincount(r10.ravel(), minlength=self.n_items).astype(float)
        c = np.sort(counts)
        n = len(c)
        out[f"{prefix}Gini@10"] = float((2 * np.arange(1, n + 1) - n - 1).dot(c) / (n * c.sum()))
        if self.tag_vecs is not None:
            out[f"{prefix}Diversity@10"] = self._ild(r10)
        return out

    def _ild(self, r10, n_sample=600, seed=0):
        """Intra-list diversity: mean (1 - cosine) between tagged recommended artists (tag TF-IDF space)."""
        rng = np.random.default_rng(seed)
        users = rng.choice(len(r10), size=min(n_sample, len(r10)), replace=False)
        vals = []
        for u in users:
            items = [i for i in r10[u] if self.has_tag[i]]
            if len(items) < 2:
                continue
            V = self.tag_vecs[items]
            S = (V @ V.T).toarray()
            iu = np.triu_indices(len(items), 1)
            vals.append(1.0 - S[iu].mean())
        return float(np.mean(vals)) if vals else float("nan")


def ceiling(train_pop, test):
    """Share of test interactions whose artist has at least one training listener (CF upper bound)."""
    t = test.tocoo()
    return float((np.asarray(train_pop)[t.col] > 0).mean())


def ndcg_at_k(recs, test, k=10):
    """Fast NDCG@k used for hyper-parameter tuning."""
    test = test.tocsr()
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    vals = []
    for u in range(test.shape[0]):
        ts = set(test.indices[test.indptr[u]:test.indptr[u + 1]])
        if not ts:
            continue
        rel = np.fromiter((i in ts for i in recs[u, :k]), dtype=float, count=k)
        vals.append((rel * disc).sum() / disc[:min(len(ts), k)].sum())
    return float(np.mean(vals))


def mmr_rerank(scores, item_emb, k=10, lam=0.8, n_cand=100, exclude=None):
    """Maximal Marginal Relevance re-ranking of the top-n candidates (relevance vs. redundancy)."""
    cand = topk_indices(scores, n_cand, exclude)
    out = np.zeros((scores.shape[0], k), dtype=int)
    for u in range(scores.shape[0]):
        c = cand[u]
        rel = scores[u, c]
        rel = (rel - rel.min()) / max(rel.max() - rel.min(), 1e-9)
        sim = item_emb[c] @ item_emb[c].T
        chosen = [int(np.argmax(rel))]
        maxsim = sim[chosen[0]].copy()
        for _ in range(k - 1):
            mm = lam * rel - (1 - lam) * maxsim
            mm[chosen] = -np.inf
            j = int(np.argmax(mm))
            chosen.append(j)
            maxsim = np.maximum(maxsim, sim[j])
        out[u] = c[chosen]
    return out
