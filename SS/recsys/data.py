"""Data loading, index mapping, tag features and train/val/test splitting."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path


class Dataset:
    def __init__(self, data_dir="data"):
        d = Path(data_dir)
        ua = pd.read_csv(d / "user_artists.dat", sep="\t")
        art = pd.read_csv(d / "artists.dat", sep="\t", quoting=3, encoding="utf-8")
        tags = pd.read_csv(d / "tags.dat", sep="\t", encoding="latin-1")
        tagged = pd.read_csv(d / "user_taggedartists.dat", sep="\t")
        friends = pd.read_csv(d / "user_friends.dat", sep="\t")

        self.user_ids = np.sort(ua.userID.unique())
        self.item_ids = np.sort(art.id.unique())
        self.uidx = {u: i for i, u in enumerate(self.user_ids)}
        self.iidx = {a: i for i, a in enumerate(self.item_ids)}
        self.n_users, self.n_items = len(self.user_ids), len(self.item_ids)
        self.names = art.set_index("id").loc[self.item_ids, "name"].values

        u = ua.userID.map(self.uidx).values
        i = ua.artistID.map(self.iidx).values
        self.plays = sp.csr_matrix((ua.weight.values.astype(np.float32), (u, i)),
                                   shape=(self.n_users, self.n_items))

        # item x tag count matrix (number of distinct (user, tag) assignments per artist)
        tg = tagged.drop_duplicates(["userID", "artistID", "tagID"])
        tg = tg[tg.artistID.isin(self.iidx.keys()) & tg.tagID.isin(tags.tagID)]
        tag_ids = np.sort(tg.tagID.unique())
        tmap = {t: k for k, t in enumerate(tag_ids)}
        self.tag_names = tags.set_index("tagID").loc[tag_ids, "tagValue"].values
        ti = tg.artistID.map(self.iidx).values
        tj = tg.tagID.map(tmap).values
        self.tag_counts = sp.csr_matrix((np.ones(len(tg), dtype=np.float32), (ti, tj)),
                                        shape=(self.n_items, len(tag_ids)))
        self.n_tags = len(tag_ids)

        fu = friends.userID.map(self.uidx).values
        fv = friends.friendID.map(self.uidx).values
        self.friends = sp.csr_matrix((np.ones(len(friends), dtype=np.float32), (fu, fv)),
                                     shape=(self.n_users, self.n_users))

    def tag_tfidf(self, min_tag_items=2):
        """Sub-linear TF-IDF over tags, L2 normalised per artist (rows without tags stay zero)."""
        C = self.tag_counts.copy()
        df = np.asarray((C > 0).sum(0)).ravel()
        keep = df >= min_tag_items
        C = C[:, np.where(keep)[0]]
        df = df[keep]
        idf = np.log((1 + self.n_items) / (1 + df)) + 1.0
        C.data = np.log1p(C.data)
        T = C @ sp.diags(idf.astype(np.float32))
        norms = np.sqrt(np.asarray(T.multiply(T).sum(1)).ravel())
        norms[norms == 0] = 1.0
        return sp.diags(1.0 / norms).dot(T).tocsr().astype(np.float32)


def user_split(plays, seed=0, test_frac=0.2, val_frac=0.1, cold_items=None):
    """Per-user random split of interactions.

    cold_items: optional array of item indices whose interactions are *all* moved to test
    (simulates brand-new artists that no model has seen during training).
    Returns three CSR matrices (train, val, test) holding the raw play counts.
    """
    rng = np.random.default_rng(seed)
    P = plays.tocsr()
    rows_tr, cols_tr, rows_va, cols_va, rows_te, cols_te = [], [], [], [], [], []
    cold = set(cold_items.tolist()) if cold_items is not None else set()
    for u in range(P.shape[0]):
        cols = P.indices[P.indptr[u]:P.indptr[u + 1]]
        cold_c = np.array([c for c in cols if c in cold], dtype=int)
        warm_c = np.array([c for c in cols if c not in cold], dtype=int)
        rng.shuffle(warm_c)
        n = len(warm_c)
        n_te = max(1, int(round(test_frac * n))) if n > 1 else 0
        n_va = max(1, int(round(val_frac * n))) if n > 3 else 0
        te = np.concatenate([warm_c[:n_te], cold_c])
        va = warm_c[n_te:n_te + n_va]
        tr = warm_c[n_te + n_va:]
        for lst_r, lst_c, c in ((rows_tr, cols_tr, tr), (rows_va, cols_va, va), (rows_te, cols_te, te)):
            lst_r.extend([u] * len(c))
            lst_c.extend(c.tolist())

    def build(r, c):
        r = np.array(r, dtype=int)
        c = np.array(c, dtype=int)
        vals = np.asarray(P[r, c]).ravel() if len(r) else np.array([])
        return sp.csr_matrix((vals.astype(np.float32), (r, c)), shape=P.shape)

    return build(rows_tr, cols_tr), build(rows_va, cols_va), build(rows_te, cols_te)


def to_pref(M):
    """Implicit preference strength: log(1 + plays)."""
    M = M.tocsr().copy()
    M.data = np.log1p(M.data).astype(np.float32)
    return M


def binarise(M):
    B = M.tocsr().copy()
    B.data[:] = 1.0
    return B
