"""Non-model baselines and 'classic' recommenders.

Every model exposes:  fit(train_pref, ...)  and  score(hist) -> dense (n_users, n_items) score matrix,
where `hist` is the (possibly truncated) listening-history matrix used to describe each user.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize
from .data import binarise


def _topk_rows(S, k):
    """Keep only the k largest entries per row of a dense matrix -> CSR."""
    n, m = S.shape
    k = min(k, m)
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(S, idx, 1)
    rows = np.repeat(np.arange(n), k)
    keep = vals.ravel() > 0
    return sp.csr_matrix((vals.ravel()[keep], (rows[keep], idx.ravel()[keep])), shape=(n, m))


# ---------------------------------------------------------------- simple, non-model-based methods
class Popularity:
    """'Popular items': rank by the number of distinct listeners."""
    name = "Popularity"

    def fit(self, train, **kw):
        self.pop = np.asarray(binarise(train).sum(0)).ravel().astype(np.float32)
        return self

    def score(self, hist, **kw):
        return np.tile(self.pop, (hist.shape[0], 1))


class CoListened:
    """'Listeners also like' (the music equivalent of 'frequently bought together').
    Raw co-occurrence counts with the user's top-n most played artists as seeds."""
    name = "Co-listened (heuristic)"

    def __init__(self, n_seeds=3):
        self.n_seeds = n_seeds

    def fit(self, train, **kw):
        self.B = binarise(train).tocsc()
        self.pop = np.asarray(self.B.sum(0)).ravel()
        return self

    def score(self, hist, **kw):
        H = hist.tocsr()
        S = np.zeros(H.shape, dtype=np.float32)
        Bt = self.B.T.tocsr()                       # items x users
        for u in range(H.shape[0]):
            cols = H.indices[H.indptr[u]:H.indptr[u + 1]]
            if len(cols) == 0:
                continue
            vals = H.data[H.indptr[u]:H.indptr[u + 1]]
            seeds = cols[np.argsort(-vals)[:self.n_seeds]]
            co = (Bt[seeds] @ self.B).sum(0)           # co-occurrence counts with the seed artists
            S[u] = np.asarray(co).ravel()
        S += 1e-3 * self.pop / max(self.pop.max(), 1)  # popularity as a tie-breaker / fallback
        return S


class FriendsPicks:
    """'What your friends listen to': aggregate friends' listening (social heuristic)."""
    name = "Friends' picks (heuristic)"

    def fit(self, train, friends=None, **kw):
        self.B = binarise(train)
        self.F = friends.tocsr()
        self.pop = np.asarray(self.B.sum(0)).ravel()
        return self

    def score(self, hist, **kw):
        S = (self.F @ self.B).toarray().astype(np.float32)
        return S + 1e-3 * self.pop / max(self.pop.max(), 1)


# ---------------------------------------------------------------- classic models
class ContentBased:
    """Content-based: user profile = play-weighted mean of artists' tag TF-IDF vectors; cosine scoring."""
    name = "Content-based (tags)"

    def fit(self, train, tags=None, **kw):
        self.T = tags.tocsr()
        self.pop = np.asarray(binarise(train).sum(0)).ravel()
        return self

    def score(self, hist, **kw):
        P = normalize(hist.tocsr() @ self.T)
        S = (P @ self.T.T).toarray().astype(np.float32)
        return S + 1e-4 * self.pop / max(self.pop.max(), 1)


class UserKNN:
    """User-based CF: cosine similarity of log-play vectors, top-k neighbours."""
    name = "User-based kNN"

    def __init__(self, k=50, alpha=0.5):
        self.k, self.alpha = k, alpha

    def fit(self, train, **kw):
        self.W = train.tocsr()
        self.Wn = normalize(self.W)
        return self

    def score(self, hist, exclude_self=True, **kw):
        Hn = normalize(hist.tocsr())
        sim = (Hn @ self.Wn.T).toarray().astype(np.float32)
        if exclude_self:
            np.fill_diagonal(sim, 0)
        sim = sim ** (1 + self.alpha) if self.alpha else sim
        N = _topk_rows(sim, self.k)
        return (N @ self.W).toarray()


class ItemKNN:
    """Item-based CF: cosine similarity between artists' listener vectors, k nearest neighbours per artist."""
    name = "Item-based kNN"

    def __init__(self, k=50, shrink=10.0):
        self.k, self.shrink = k, shrink

    def fit(self, train, chunk=1500, **kw):
        W = train.tocsr()
        Wn = normalize(W.T.tocsr())                  # items x users, row-normalised
        n_items = Wn.shape[0]
        co = binarise(W).T.tocsr() @ binarise(W)     # support (number of co-listeners)
        rows = []
        WnT = Wn.T.tocsc()
        for s in range(0, n_items, chunk):
            blk = (Wn[s:s + chunk] @ WnT).toarray().astype(np.float32)
            c = co[s:s + chunk].toarray()
            blk *= c / np.maximum(c + self.shrink, 1e-9)   # shrink similarities with little support
            blk[np.arange(blk.shape[0]), np.arange(s, s + blk.shape[0])] = 0
            rows.append(_topk_rows(blk, self.k))
        self.S = sp.vstack(rows).tocsr()
        return self

    def score(self, hist, **kw):
        return (hist.tocsr() @ self.S).toarray()


class Hybrid:
    """Weighted fusion of per-user max-normalised scores of several models."""
    name = "Hybrid"

    def __init__(self, models, weights, name="Hybrid (item-kNN + content + user-kNN)"):
        self.models, self.weights, self.name = models, weights, name

    @staticmethod
    def _norm(S):
        S = S - S.min(1, keepdims=True)
        return S / np.maximum(S.max(1, keepdims=True), 1e-9)

    def fit(self, *a, **kw):
        return self

    def score(self, hist, **kw):
        out = 0
        for m, w in zip(self.models, self.weights):
            if w > 0:
                out = out + w * self._norm(m.score(hist, **kw))
        return out
