"""Numerical gradient check of the hand-written back-propagation of the Two-Tower model.
Run:  python -m pytest tests -q     (or simply: python tests/test_gradients.py)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import scipy.sparse as sp
from recsys.twotower import TwoTower


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    I, G, B = 30, 12, 8
    m = TwoTower(I, G, emb=6, hidden=7, out=5, temperature=0.2, dtype=np.float64, seed=3)
    m.T = sp.random(I, G, density=0.3, random_state=2, format="csr")
    S = sp.random(B, I, density=0.3, random_state=4, format="csr")
    S = S.multiply(1 / np.maximum(S.sum(1), 1e-9)).tocsr()
    items = np.array([1, 2, 3, 4, 5, 6, 7, 2])          # contains a duplicate item (false-negative masking)
    logq = rng.normal(size=B)
    _, g = m.loss_and_grads(S, items, logq)
    worst = 0.0
    for k in m.p:
        flat = m.p[k].ravel()
        for j in rng.choice(flat.size, size=min(6, flat.size), replace=False):
            old, eps = flat[j], 1e-6
            flat[j] = old + eps; lp, _ = m.loss_and_grads(S, items, logq)
            flat[j] = old - eps; lm, _ = m.loss_and_grads(S, items, logq)
            flat[j] = old
            num, ana = (lp - lm) / (2 * eps), g[k].ravel()[j]
            worst = max(worst, abs(num - ana) / max(1e-8, abs(num) + abs(ana)))
    assert worst < 1e-5, worst
    return worst


if __name__ == "__main__":
    print("max relative error:", test_gradients_match_finite_differences())
