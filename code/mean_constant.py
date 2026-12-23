"""Predicted limiting constant of the mean relative loss (single-jump functional).

Conjecture/Theorem E: n^{a-1} E[R_n/V] -> K,
  K = c * E[ ||Yt||^{2a} * I(cos th) ],   I(c0) = int_0^inf phi(u, c0) a u^{-a-1} du,
  phi(u, c0) = s^2 c0^2 (1 - c0^2) / (1 - s c0^2)^2,  s = u/(1+u)      (exact RL of I + u p p^T)
  Yt = Sigma^{-1/2} Y,  cos th = |q^T Yt| / ||Yt||,  q = Sigma^{-1/2} 1 / ||.||
Compares K with n^{a-1} * (simulated mean RL) from ht_{case}_k{kappa}.json (+ _big for kappa=3).
"""
from paths import DATA, RESULTS, out as outpath  # repository paths
import json, os
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaln, gamma as G

rng = np.random.default_rng(5)
p = 6
Q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((p, p)))
ev = np.linspace(1, 5, p); ev /= ev.mean()
Rm = Q @ np.diag(ev) @ Q.T; dg = np.sqrt(np.diag(Rm)); Rm /= np.outer(dg, dg)
L = np.linalg.cholesky(Rm)
dsk = 5 / np.sqrt(26)


def check_phi():  # phi equals the exact RL of A = I + u p p^T
    q = rng.standard_normal(p); q /= np.linalg.norm(q)
    v = rng.standard_normal(p); v /= np.linalg.norm(v); u = 3.7
    A = np.eye(p) + u * np.outer(v, v); Ai = np.linalg.inv(A)
    rl = (q @ Ai @ Ai @ q) / (q @ Ai @ q) ** 2 - 1
    c0 = abs(q @ v); s = u / (1 + u)
    return abs(rl - s**2 * c0**2 * (1 - c0**2) / (1 - s * c0**2) ** 2)


print(f"phi identity check: {check_phi():.2e}")

for case in ["sym", "skew"]:
    for kappa in [2.5, 3.0, 3.5]:
        nu = kappa; a = nu / 2; c = (nu / 2) ** (nu / 2) / G(nu / 2 + 1)
        if case == "sym":
            C = Rm.copy(); mY = np.zeros(p)
        else:
            g = lambda r: (2 / np.pi) * (np.sqrt(np.clip(1 - r**2, 0, None)) + r * np.arcsin(np.clip(r, -1, 1)))
            C = dsk**2 * g(Rm) + (1 - dsk**2) * Rm; np.fill_diagonal(C, 1.0)
            mY = np.full(p, dsk * np.sqrt(2 / np.pi))
        m2 = nu / (nu - 2); m1 = np.sqrt(nu / 2) * np.exp(gammaln((nu - 1) / 2) - gammaln(nu / 2))
        mu = m1 * mY; Sig = m2 * C - np.outer(mu, mu)
        ev_, U_ = np.linalg.eigh(Sig); Sih = U_ @ np.diag(ev_ ** -0.5) @ U_.T
        q = Sih @ np.ones(p); q /= np.linalg.norm(q)
        # integral I(c0) on a grid
        cg = np.linspace(0, 1, 801)
        def I(c0):
            f = lambda u: (u / (1 + u)) ** 2 * c0**2 * (1 - c0**2) / (1 - (u / (1 + u)) * c0**2) ** 2 * a * u ** (-a - 1)
            return quad(f, 0, 1, limit=200)[0] + quad(f, 1, np.inf, limit=400)[0]
        Ig = np.array([I(x) for x in cg])
        Z = rng.standard_normal((1_000_000, p)) @ L.T
        Y = Z if case == "sym" else dsk * np.abs(Z) + np.sqrt(1 - dsk**2) * Z
        Yt = Y @ Sih
        nrm = np.linalg.norm(Yt, axis=1)
        cth = np.abs(Yt @ q) / nrm
        vals = nrm ** (2 * a) * np.interp(cth, cg, Ig)
        K = c * vals.mean(); Kse = c * vals.std() / np.sqrt(len(vals))
        f = f"ht_{case}_k{kappa}.json"
        r = json.load(open(outpath(f)))
        emp = [n ** (a - 1) * m for n, m in zip(r["n"], r["mean_relloss"])]
        fb = f"ht_{case}_k{kappa}_big.json"
        if os.path.exists(outpath(fb)):
            rb = json.load(open(outpath(fb))); emp += [rb["n"][0] ** (a - 1) * rb["mean_relloss"][0]]
        print(f"{case:4s} kappa={kappa}: predicted K = {K:.3f} (MC se {Kse:.3f}) | n^(a-1)*mean RL by n: {np.round(emp, 3)}")
