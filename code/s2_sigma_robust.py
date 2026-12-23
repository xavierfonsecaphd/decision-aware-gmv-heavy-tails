# Is the second-order limit R* centred for other covariance shapes? LePage simulation only (kappa = 3).
import numpy as np
from scipy.special import gamma as G, gammaln
rng = np.random.default_rng(5); p = 6
def Rstar(Sig, nu=3.0, Mrep=6000, N=2000, chunk=500):
    L = np.linalg.cholesky(Sig); one = np.ones(p); w = np.linalg.solve(Sig, one); w /= w.sum(); V = w @ Sig @ w
    M = np.linalg.inv(Sig) - np.outer(w, w) / V; mu = np.trace(Sig) / p; d2 = ((Sig - mu * np.eye(p)) ** 2).sum() / p; Mw = M @ w
    a = nu / 2; out = []
    for s in range(0, Mrep, chunk):
        Gam = np.cumsum(rng.exponential(size=(chunk, N)), 1); Y = rng.standard_normal((chunk, N, p)) @ L.T
        u = np.einsum('mn,mnp->mp', Gam ** (-1 / a) * (Y @ w), Y)          # compensator ∝ Σw drops out (MΣw = 0)
        xi = ((Gam ** (-2 / a)) * ((Y ** 2).sum(2)) ** 2).sum(1) / (p * d2)
        out.append(-2 * mu * xi * (u @ Mw) / np.einsum('mp,pq,mq->m', u, M, u))
    R = np.concatenate(out); return (R > 0).mean(), np.median(R), np.quantile(R, [.25, .75])
designs = {}
r = np.random.default_rng(7); b = r.uniform(0.5, 1.5, p); d = r.uniform(0.5, 2.0, p); designs['one-factor (E1/E2 sims)'] = np.outer(b, b) + np.diag(d)
designs['strong factor'] = np.outer(b, b) * 5 + np.diag(d)
ev = np.geomspace(1, 50, p); Q, _ = np.linalg.qr(r.standard_normal((p, p))); designs['ill-conditioned (cond 50)'] = Q @ np.diag(ev) @ Q.T
designs['diagonal, heterogeneous'] = np.diag(np.linspace(0.5, 4, p))
for k, S in designs.items():
    P, med, iq = Rstar(S); print(f"{k}: P(R*>0) = {P:.3f}, median = {med:.3f}, IQR = [{iq[0]:.2f}, {iq[1]:.2f}]", flush=True)
