"""Checks for Proposition G-SV (common SRE volatility satisfies Theorem G's conditions).
(1) E A^p < 1 on (0,a) and the drift constant; (2) Hill estimate of h's tail vs a;
(3) Monte Carlo sign of b(th)+b(-th) = E|th'U0 + R'|^a - |R'|^a (normalised), th in range(M)."""
import numpy as np
from scipy.optimize import brentq
beta, omega, p = 0.80, 0.05, 6
gh = np.polynomial.hermite_e.hermegauss(200)
def EA(q, gam): x, wt = gh; return np.sum(wt*(beta+gam*x**2)**q)/np.sqrt(2*np.pi)
Q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((p, p)))
ev = np.linspace(1, 5, p); ev /= ev.mean(); Rm = Q@np.diag(ev)@Q.T
dg = np.sqrt(np.diag(Rm)); Rm /= np.outer(dg, dg); L = np.linalg.cholesky(Rm)
one = np.ones(p); w = np.linalg.solve(Rm, one); w /= w.sum()
M = np.linalg.inv(Rm) - np.outer(w, w)/(w@Rm@w)
rng = np.random.default_rng(1)
for kappa in [2.5, 3.0, 3.5]:
    a = kappa/2; gam = brentq(lambda g: EA(a, g)-1, 1e-6, 1-beta-1e-9)
    ps = np.linspace(0.05, a-0.05, 8); print(f"kappa={kappa} a={a} gam={gam:.4f}  max_{{p<a}} EA^p = {max(EA(q,gam) for q in ps):.4f}  EA^a={EA(a,gam):.6f}  ElogA={np.mean(np.log(beta+gam*rng.standard_normal(10**6)**2)):.4f}")
    # Hill on a long path
    n = 2_000_000; A = beta+gam*rng.standard_normal(n)**2; h = np.empty(n); h[0] = omega/(1-beta-gam)
    for t in range(1, n): h[t] = omega + A[t]*h[t-1]
    hs = np.sort(h[10000:])[::-1]
    for k in [2000, 10000]: print(f"   Hill(h), k={k}: {1/np.mean(np.log(hs[:k]/hs[k])):.3f}  (target a={a})")
    # nondegeneracy functional: th in range(M)
    for trial in range(3):
        th = M @ rng.standard_normal(p)
        N = 200_000; Z0 = rng.standard_normal((N, p))@L.T; Y0 = (Z0@th)*(Z0@w)
        T = 60; Pi = np.ones(N); Rp = np.zeros(N)
        for t in range(T):
            Pi *= beta+gam*rng.standard_normal(N)**2; Zt = rng.standard_normal((N, p))@L.T
            Rp += Pi*(Zt@th)*(Zt@w)
        d = np.abs(Y0+Rp)**a - np.abs(Rp)**a
        print(f"   theta#{trial}: E[th'U0]={Y0.mean():+.4f}  E[|Y0+R'|^a-|R'|^a]={d.mean():.4f} (se {d.std()/np.sqrt(N):.4f})")
