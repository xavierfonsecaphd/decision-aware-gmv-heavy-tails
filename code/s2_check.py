# Second-order comparison: Ledoit–Wolf (2004, identity target) vs sample covariance, GMV relative loss, fixed p.
# Prediction (Thm S2): Q_n := (n/a_n)·(RL_S − RL_LW)/RL_S  →d  R* = −2μ ξ0 (S0 w)'M w / ((S0 w)'M(S0 w)),
#   a_n = (c_σ n)^{1/a}, S0 w = Σ_i Γ_i^{-1/a} Y_i (Y_i'w) − Σ_i EΓ_i^{-1/a} Σ w,  ξ0 = Σ_i Γ_i^{-2/a}||Y_i||^4 / (p d²),
#   d² = ||Σ − μI||_F²/p, μ = trΣ/p. Gaussian analogue: √n·ratio → −2μ (π/d²)(Gw)'Mw/((Gw)'M(Gw)) (symmetric).
from paths import DATA, RESULTS, out as outpath  # repository paths
import numpy as np, json, sys, time
from scipy.special import gamma as G, gammaln
p = 6; r = np.random.default_rng(7); beta = r.uniform(0.5, 1.5, p); idio = r.uniform(0.5, 2.0, p)
Sig = np.outer(beta, beta) + np.diag(idio); L = np.linalg.cholesky(Sig); one = np.ones(p)
w = np.linalg.solve(Sig, one); w /= w.sum(); V = w @ Sig @ w
M = np.linalg.inv(Sig) - np.outer(w, w) / V; mu = np.trace(Sig) / p; d2 = ((Sig - mu * np.eye(p)) ** 2).sum() / p
Mw = M @ w
rng = np.random.default_rng(11)
def RL(Sh):
    wh = np.linalg.solve(Sh, one); wh /= wh.sum(); return (wh @ Sig @ wh - V) / V
def one_rep(n, nu):
    Z = rng.standard_normal((n, p)) @ L.T
    X = Z if nu is None else Z / np.sqrt(rng.chisquare(nu, n) / nu)[:, None] * np.sqrt((nu - 2) / nu)
    Xc = X - X.mean(0); S = Xc.T @ Xc / n; m = np.trace(S) / p
    dd = ((S - m * np.eye(p)) ** 2).sum() / p
    b2 = ((Xc ** 2).sum(1) ** 2).sum() / n ** 2 / p - (S ** 2).sum() / n / p
    rho = min(max(b2, 0), dd) / dd
    SL = rho * m * np.eye(p) + (1 - rho) * S
    rs, rl = RL(S), RL(SL); E = S - Sig
    lin = -(2 * mu / V) * rho * (E @ w) @ Mw - (mu ** 2 / V) * rho ** 2 * (w @ Mw)
    return rs, rl, rho, lin
def lepage(nu, Mrep=4000, N=2000, chunk=500):
    a = nu / 2; c = (nu / 2) ** (nu / 2) / G(nu / 2 + 1) * ((nu - 2) / nu) ** a
    EG = np.exp(gammaln(np.arange(1, N + 1) - 1 / a) - gammaln(np.arange(1, N + 1)))   # E Γ_i^{-1/a}
    tailv = N ** (1 - 2 / a) / (2 / a - 1)                                              # Σ_{i>N} i^{-2/a}
    EY4 = None; out = []
    for s in range(0, Mrep, chunk):
        m_ = min(chunk, Mrep - s)
        Gam = np.cumsum(rng.exponential(size=(m_, N)), 1)
        Y = rng.standard_normal((m_, N, p)) @ L.T
        g1 = Gam ** (-1 / a); proj = Y @ w
        S0w = np.einsum('mn,mnp->mp', g1 * proj, Y) - EG.sum() * (Sig @ w)[None, :]
        # Gaussian approximation of the truncated remainder Σ_{i>N}
        K = 40; Yk = rng.standard_normal((m_, K, p)) @ L.T
        rem = (np.einsum('mk,mkp->mp', Yk @ w, Yk) - K * (Sig @ w)[None, :]) / np.sqrt(K)
        S0w += np.sqrt(tailv) * rem
        y4 = ((Y ** 2).sum(2)) ** 2
        if EY4 is None: EY4 = y4.mean()
        xi0 = ((Gam ** (-2 / a)) * y4).sum(1) / (p * d2) + EY4 * tailv / (p * d2)
        out.append(-2 * mu * xi0 * (S0w @ Mw) / np.einsum('mp,pq,mq->m', S0w, M, S0w))
    return np.concatenate(out), c, a
res = {}
for nu in [2.5, 3.0, 3.5, None]:
    key = 'gauss' if nu is None else f't{nu}'; res[key] = {}
    if nu is not None:
        Rstar, c, a = lepage(nu)
        res[key]['limit'] = dict(P_LW_better=float((Rstar > 0).mean()), median=float(np.median(Rstar)),
                                 q25=float(np.quantile(Rstar, .25)), q75=float(np.quantile(Rstar, .75)))
        print(key, 'LIMIT R*:', {k: round(v, 3) for k, v in res[key]['limit'].items()}, flush=True)
    for n in [250, 1000, 4000, 16000]:
        t0 = time.time(); R = 2000 if n < 16000 else 800
        A = np.array([one_rep(n, nu) for _ in range(R)])
        rs, rl, rho, lin = A.T; diff = rs - rl
        scale = (n / (c * n) ** (1 / a)) if nu is not None else np.sqrt(n)
        Q = scale * diff / rs
        res[key][n] = dict(P_LW_better=float((diff > 0).mean()), median_Q=float(np.median(Q)), q25=float(np.quantile(Q, .25)),
                           q75=float(np.quantile(Q, .75)), corr_lin=float(np.corrcoef(diff, lin)[0, 1]),
                           med_relerr_lin=float(np.median(np.abs(lin - diff) / np.abs(diff))),
                           mean_RL_S=float(rs.mean()), mean_RL_LW=float(rl.mean()), median_rel_gain=float(np.median(diff / rs)))
        print(key, n, {k: round(v, 4) for k, v in res[key][n].items()}, f'[{time.time()-t0:.0f}s]', flush=True)
json.dump(res, open(outpath('s2_check.json'), 'w'), indent=1)
