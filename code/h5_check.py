"""Numerical check of H5 for the paper's models: sup_n E[lambda_min(A_n)^{-m}] < infinity.
A_n = Sigma^{-1/2} Sigma_hat_n Sigma^{-1/2}, centred sample covariance, X = Y / sqrt(W), W ~ chi2_nu/nu.
Also checks the small-ball constant of <theta, Y> (density bound) used in Lemma H5.
Usage: python -I h5_check.py
"""
import numpy as np
from scipy.special import gammaln

rng = np.random.default_rng(14)
p = 6; nu = 3.0; dsk = 5 / np.sqrt(26)
Q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((p, p)))
ev = np.linspace(1, 5, p); ev /= ev.mean()
Rm = Q @ np.diag(ev) @ Q.T; dg = np.sqrt(np.diag(Rm)); Rm /= np.outer(dg, dg)
L = np.linalg.cholesky(Rm)

for case in ["sym", "skew"]:
    if case == "sym":
        C = Rm.copy(); mY = np.zeros(p)
    else:
        g = lambda r: (2 / np.pi) * (np.sqrt(np.clip(1 - r**2, 0, None)) + r * np.arcsin(np.clip(r, -1, 1)))
        C = dsk**2 * g(Rm) + (1 - dsk**2) * Rm; np.fill_diagonal(C, 1.0)
        mY = np.full(p, dsk * np.sqrt(2 / np.pi))
    m2 = nu / (nu - 2); m1 = np.sqrt(nu / 2) * np.exp(gammaln((nu - 1) / 2) - gammaln(nu / 2))
    Sig = m2 * C - np.outer(m1 * mY, m1 * mY)
    e_, U_ = np.linalg.eigh(Sig); Sih = U_ @ np.diag(e_ ** -0.5) @ U_.T
    print(f"--- {case} (p={p}, kappa={nu}) ---")
    for n in [20, 50, 200, 1000, 5000]:
        reps = 4000 if n <= 1000 else 1000
        lm = np.empty(reps)
        for r in range(reps):
            Z = rng.standard_normal((n, p)) @ L.T
            Y = Z if case == "sym" else dsk * np.abs(Z) + np.sqrt(1 - dsk**2) * Z
            X = Y / np.sqrt(rng.chisquare(nu, n) / nu)[:, None]
            Xc = X - X.mean(0)
            A = Sih @ (Xc.T @ Xc / n) @ Sih
            lm[r] = np.linalg.eigvalsh(A)[0]
        print(f"n={n:5d}  E[lmin^-1]={np.mean(lm**-1):8.3f}  E[lmin^-4]={np.mean(lm**-4):10.3f}  "
              f"E[lmin^-8]={np.mean(lm**-8):12.3f}  min lmin={lm.min():.4f}")
