"""Two-Tower retrieval model implemented in pure NumPy (manual back-propagation, Adam).

User tower : play-weighted mean of the embeddings of the artists in the user's history
             -> Dense(h, ReLU) -> Dense(d) -> L2-normalise      (inductive: no user-id embedding)
Item tower : artist-id embedding + projection of the artist's tag TF-IDF vector (content features)
             -> Dense(h, ReLU) -> Dense(d) -> L2-normalise
Score      : cosine(user, item) / temperature
Loss       : in-batch sampled softmax with optional log-Q popularity correction
             (Yi et al., 2019, "Sampling-bias-corrected neural modeling for large corpus item recommendations").
"""
import time
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize


class Adam:
    def __init__(self, params, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, no_decay=()):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0
        self.no_decay = set(no_decay)

    def step(self, params, grads):
        self.t += 1
        for k, g in grads.items():
            if self.wd and k not in self.no_decay:
                g = g + self.wd * params[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


class TwoTower:
    name = "Two-Tower"

    def __init__(self, n_items, n_tags=0, emb=64, hidden=128, out=64, temperature=0.1,
                 logq_beta=1.0, use_tags=True, hist_drop=0.3, hist_aug="drop", lr=3e-3, wd=1e-6,
                 batch=1024, seed=0, dtype=np.float32):
        self.I, self.G = n_items, n_tags
        self.emb, self.hid, self.out = emb, hidden, out
        self.tau, self.beta, self.use_tags = temperature, logq_beta, use_tags and n_tags > 0
        self.hist_drop, self.hist_aug, self.lr, self.wd, self.batch = hist_drop, hist_aug, lr, wd, batch
        self.rng = np.random.default_rng(seed)
        self.dt = dtype
        r = self.rng
        he = lambda a, b: (r.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(dtype)
        p = {
            "H": (r.standard_normal((n_items, emb)) * 0.1).astype(dtype),
            "E": (r.standard_normal((n_items, emb)) * 0.1).astype(dtype),
            "Wu1": he(emb, hidden), "bu1": np.zeros(hidden, dtype),
            "Wu2": he(hidden, out) * 0.5, "bu2": np.zeros(out, dtype),
            "Wi1": he(emb, hidden), "bi1": np.zeros(hidden, dtype),
            "Wi2": he(hidden, out) * 0.5, "bi2": np.zeros(out, dtype),
        }
        if self.use_tags:
            p["Tp"] = (r.standard_normal((n_tags, emb)) * 0.1).astype(dtype)
        self.p = p
        self.T = None
        self.history = []

    # ------------------------------------------------------------------ towers
    @staticmethod
    def _tower_head(X, W1, b1, W2, b2):
        a = X @ W1 + b1
        h = np.maximum(a, 0)
        z = h @ W2 + b2
        n = np.sqrt((z * z).sum(1, keepdims=True) + 1e-12)
        return z / n, (X, a, h, z, n)

    @staticmethod
    def _head_backward(dv, v, cache, W1, W2):
        X, a, h, z, n = cache
        dz = (dv - v * (dv * v).sum(1, keepdims=True)) / n
        gW2, gb2 = h.T @ dz, dz.sum(0)
        da = (dz @ W2.T) * (a > 0)
        gW1, gb1 = X.T @ da, da.sum(0)
        return da @ W1.T, gW1, gb1, gW2, gb2

    def item_forward(self, idx):
        p = self.p
        X = p["E"][idx]
        if self.use_tags:
            X = X + self.T[idx] @ p["Tp"]
        v, c = self._tower_head(X, p["Wi1"], p["bi1"], p["Wi2"], p["bi2"])
        return v, c

    def user_forward(self, S):
        p = self.p
        X = S @ p["H"]
        return self._tower_head(X, p["Wu1"], p["bu1"], p["Wu2"], p["bu2"])

    # ------------------------------------------------------------------ loss / gradients
    def loss_and_grads(self, S, items, logq):
        p = self.p
        u, cu = self.user_forward(S)
        v, ci = self.item_forward(items)
        B = len(items)
        logits = (u @ v.T) / self.tau - self.beta * logq[None, :]
        same = items[:, None] == items[None, :]
        np.fill_diagonal(same, False)
        logits = np.where(same, -1e9, logits)          # mask false negatives (same artist, other user)
        logits = logits - logits.max(1, keepdims=True)
        ex = np.exp(logits)
        P = ex / ex.sum(1, keepdims=True)
        loss = -np.log(np.maximum(np.diag(P), 1e-12)).mean()
        D = P.copy()
        D[np.arange(B), np.arange(B)] -= 1
        D /= B
        du = D @ v / self.tau
        dv = D.T @ u / self.tau
        g = {}
        dXu, g["Wu1"], g["bu1"], g["Wu2"], g["bu2"] = self._head_backward(du, u, cu, p["Wu1"], p["Wu2"])
        g["H"] = np.asarray(S.T @ dXu)
        dXi, g["Wi1"], g["bi1"], g["Wi2"], g["bi2"] = self._head_backward(dv, v, ci, p["Wi1"], p["Wi2"])
        gE = np.zeros_like(p["E"])
        np.add.at(gE, items, dXi)
        g["E"] = gE
        if self.use_tags:
            g["Tp"] = np.asarray(self.T[items].T @ dXi)
        return loss, g

    # ------------------------------------------------------------------ training
    def _batch_history(self, Wpref, users, pos, train_mode=True):
        Wb = Wpref[users].tocoo()
        keep = Wb.col != pos[Wb.row]                   # never feed the target artist as history (no leakage)
        if train_mode and self.hist_aug == "truncate":
            # history-length augmentation: every user keeps a random fraction (5%-100%) of the history,
            # so the user tower also learns to serve brand-new users with 1-5 plays
            q = self.rng.uniform(0.05, 1.0, size=Wb.shape[0])
            keep &= self.rng.random(len(Wb.data)) < q[Wb.row]
        elif train_mode and self.hist_drop > 0:
            keep &= self.rng.random(len(Wb.data)) >= self.hist_drop
        S = sp.csr_matrix((Wb.data[keep], (Wb.row[keep], Wb.col[keep])), shape=Wb.shape)
        return normalize(S, norm="l1").astype(self.dt)

    def fit(self, train_pref, tags=None, epochs=30, callback=None, eval_every=2, patience=3,
            verbose=True, exclude_items=None):
        """train_pref: CSR with log-play preferences. callback(model)->validation metric (higher is better)."""
        self.T = tags.tocsr().astype(self.dt) if (tags is not None and self.use_tags) else None
        W = train_pref.tocsr()
        coo = W.tocoo()
        U, Iv = coo.row, coo.col
        n = len(U)
        pop = np.bincount(Iv, minlength=self.I).astype(np.float64)
        logq = np.log(np.maximum(pop, 1.0) / pop.sum()).astype(self.dt)
        opt = Adam(self.p, lr=self.lr, wd=self.wd, no_decay=("H", "E", "Tp", "bu1", "bu2", "bi1", "bi2"))
        best, best_p, bad = -1, None, 0
        t0 = time.time()
        for ep in range(1, epochs + 1):
            perm = self.rng.permutation(n)
            losses = []
            for s in range(0, n - self.batch + 1, self.batch):
                b = perm[s:s + self.batch]
                users, items = U[b], Iv[b]
                S = self._batch_history(W, users, items)
                loss, g = self.loss_and_grads(S, items, logq[items])
                opt.step(self.p, g)
                losses.append(loss)
            rec = {"epoch": ep, "loss": float(np.mean(losses))}
            if callback is not None and ep % eval_every == 0:
                m = callback(self)
                rec["val"] = float(m)
                if m > best:
                    best, bad = m, 0
                    best_p = {k: v.copy() for k, v in self.p.items()}
                    rec["best"] = True
                else:
                    bad += 1
            self.history.append(rec)
            if verbose:
                print(f"  ep {ep:3d} loss {rec['loss']:.4f}" + (f" val {rec['val']:.4f}" if "val" in rec else "")
                      + f"  [{time.time() - t0:.0f}s]", flush=True)
            if callback is not None and bad >= patience:
                break
        if best_p is not None:
            self.p = best_p
        self.best_val = best
        self.n_epochs_run = ep
        return self

    # ------------------------------------------------------------------ inference
    def set_cold_items(self, items):
        """Zero the id-embedding of items never seen in training (they are served by tag features only)."""
        if len(items):
            self.p["E"][np.asarray(items)] = 0

    def user_embeddings(self, hist):
        S = normalize(hist.tocsr(), norm="l1").astype(self.dt)
        return self.user_forward(S)[0]

    def item_embeddings(self):
        out = []
        for s in range(0, self.I, 4096):
            out.append(self.item_forward(np.arange(s, min(s + 4096, self.I)))[0])
        return np.vstack(out)

    def score(self, hist, **kw):
        return self.user_embeddings(hist) @ self.item_embeddings().T
