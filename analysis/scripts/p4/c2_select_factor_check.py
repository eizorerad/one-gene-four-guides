"""Scratch check (2026-10-27, allocation 249900): a factor form of `select_recurrent_axes` - identical output, faster.

Every gene's cross-stratum matrix is F^T diag(lam) F with F its summed rows tot_i and per-stratum rows d_si, weights
+-(S-1)/(S(S-1)); a signed permutation of programme coordinates acts on F's columns, so the panel sum under a rotation is
one matrix product. Planted data only. Moved into src/ogfg/p4_c2_statistic.py after round 15 finished; since then
`tests/test_p4_c2_statistic.py` pins the module's form against the direct one, and this script compares two equal forms.

    python scripts/p4/c2_select_factor_check.py
"""
import sys, time, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))
from ogfg import p4_c2_generator as gen, p4_c2_statistic as st

def select_fast(genes, rng, k_max=6, n_rot=20, q=0.95):
    D = st.pooled_residuals(genes)
    n, P = len(D), D[0].shape[2]
    blocks, lam, gid = [], [], []
    for g, d in enumerate(D):
        S = d.shape[0]; w = (S - 1) / max(S * (S - 1), 1)
        tot = d.sum(axis=0)
        blocks += [tot, d.reshape(-1, P)]
        lam += [np.full(len(tot), w), np.full(S * d.shape[1], -w)]
        gid += [np.full(len(tot) + S * d.shape[1], g)]
    F, lam, gid = np.vstack(blocks), np.concatenate(lam), np.concatenate(gid)
    M = (F * lam[:, None]).T @ F
    M = (M + M.T) / 2
    vals, vecs = np.linalg.eigh(M)
    vals, vecs = vals[::-1][:k_max], vecs[:, ::-1][:, :k_max].T
    null = np.empty((n_rot, k_max)); r = np.arange(len(F))[:, None]
    for b in range(n_rot):
        perm = np.argsort(rng.random((n, P)), axis=1)
        sgn = rng.choice([-1.0, 1.0], size=(n, P))
        Ft = F[r, perm[gid]] * sgn[gid]
        null[b] = np.linalg.eigvalsh((Ft * lam[:, None]).T @ Ft)[::-1][:k_max]
    thresh = np.quantile(null, q, axis=0)
    k = 0
    while k < k_max and vals[k] > thresh[k]:
        k += 1
    return (vecs[:k] if k else np.zeros((0, P))), vals, thresh

lay = gen.Layout()
for trial in range(3):
    rng0 = np.random.default_rng(trial)
    sig = [np.zeros((S, 3, 50)) for S in lay.S_g]
    if trial == 2:   # one planted shared axis
        ax = np.ones(50) / np.sqrt(50)
        sig = [s + 0.06 * rng0.normal(size=(1, 3, 1)) * ax for s in sig]
    X = gen.generate(lay, sig, rng0, np.eye(50), depth_slope=0.0)
    B1, info = st.select_recurrent_axes(X, lay.stratum_idx, 30, np.random.default_rng(99), k_max=6, n_rot=20)
    B2, vals, th = select_fast(X, np.random.default_rng(99))
    print(trial, B1.shape, B2.shape, "eig diff", np.max(np.abs(np.array([i["eigenvalue"] for i in info]) - vals)),
          "thresh diff", np.max(np.abs(np.array([i["null_q"] for i in info]) - th)),
          "B diff", np.max(np.abs(np.abs(B1 @ B2.T) - np.eye(len(B1)))) if len(B1) and len(B1) == len(B2) else "-")
t = time.time()
for _ in range(20): st.select_recurrent_axes(X, lay.stratum_idx, 30, np.random.default_rng(1), k_max=6, n_rot=20)
t1 = (time.time() - t) / 20
t = time.time()
for _ in range(20): select_fast(X, np.random.default_rng(1))
print(f"current {t1*1e3:.1f} ms, factor form {(time.time() - t) / 20 * 1e3:.1f} ms")
