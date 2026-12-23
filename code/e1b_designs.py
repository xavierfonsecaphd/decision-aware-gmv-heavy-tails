# E1b — robustness of the E1 rank-reversal findings across covariance designs and return laws.
# Reuses est_all / metrics / analyse from e1_rank_reversal.py.
# Designs: 'onefactor' (as E1) and 'threefactor' (three factors of unequal strength,
# log-normal idiosyncratic variances; much worse conditioned).
# Laws: gauss; t3 (scale mixture, nu=3); skewt3 (componentwise skew-normal base,
# delta=5/sqrt(26) as in the paper's design, divided by sqrt(W), W ~ chi2_3/3; Σ exact in closed form);
# sv_slow / sv_fast (X_t = sqrt(h_t) Z_t, Kesten SRE volatility with tail index kappa=3,
# beta = 0.8 (near-integrated) or 0.5 (faster mixing); Σ = E[h] R exactly).
from paths import DATA, RESULTS, out as outpath  # repository paths
import numpy as np, json, sys, time
from math import gamma as G
from scipy.optimize import brentq
import e1_rank_reversal as E

rng = np.random.default_rng(20261215)
E.rng = rng  # share the stream

def sigma_design(name, p):
    r = np.random.default_rng(100 + p + (0 if name == 'onefactor' else 7))
    if name == 'onefactor':
        return E.make_sigma(p, 100 + p)
    B = r.standard_normal((p, 3)) * np.array([2.0, 1.0, 0.5]) + np.array([1.0, 0.0, 0.0])
    D = np.exp(r.normal(0, 0.8, p))
    return B @ B.T + np.diag(D)

DELTA = 5 / np.sqrt(26)

def skew_sigma(C, sd, nu):
    # X = diag(sd) * g(Z) / sqrt(W), Z ~ N(0,C), g(z) = DELTA|z| + sqrt(1-DELTA^2) z, W ~ chi2_nu/nu
    rho = np.clip(C, -1, 1)
    EabsAbs = (2 / np.pi) * (np.sqrt(1 - rho ** 2) + rho * np.arcsin(rho))
    np.fill_diagonal(EabsAbs, 1.0)
    EYY = DELTA ** 2 * EabsAbs + (1 - DELTA ** 2) * C
    m = DELTA * np.sqrt(2 / np.pi)
    Einv = nu / (nu - 2)
    Einvsqrt = np.sqrt(nu / 2) * G((nu - 1) / 2) / G(nu / 2)
    SX = Einv * EYY - Einvsqrt ** 2 * m * m
    return np.outer(sd, sd) * SX

def sv_params(beta, kappa=3.0, omega=0.05):
    a = kappa / 2; x, wt = np.polynomial.hermite_e.hermegauss(200)
    f = lambda gm: np.sum(wt * (beta + gm * x ** 2) ** a) / np.sqrt(2 * np.pi) - 1
    gm = brentq(f, 1e-8, 1 - beta - 1e-9)
    return gm, omega / (1 - beta - gm)

SV = {'sv_slow': (0.8,) + sv_params(0.8), 'sv_fast': (0.5,) + sv_params(0.5)}

def make_law(law, Sig):
    p = Sig.shape[0]
    sd = np.sqrt(np.diag(Sig)); C = Sig / np.outer(sd, sd)
    if law in ('gauss', 't3'):
        L = np.linalg.cholesky(Sig)
        return Sig, (lambda n: E.draw(n, p, L, law))
    if law == 'skewt3':
        Lc = np.linalg.cholesky(C)
        def draw(n):
            Z = rng.standard_normal((n, p)) @ Lc.T
            Y = DELTA * np.abs(Z) + np.sqrt(1 - DELTA ** 2) * Z
            W = rng.chisquare(3.0, n) / 3.0
            return Y / np.sqrt(W)[:, None] * sd
        return skew_sigma(C, sd, 3.0), draw
    beta, gm, Eh = SV[law]; omega = 0.05
    L = np.linalg.cholesky(Sig / Eh)            # Z ~ N(0, Σ/E h) so that Cov X = Σ
    def draw(n, burn=2000):
        A = beta + gm * rng.standard_normal(n + burn) ** 2
        h = np.empty(n + burn); h[0] = Eh
        for t in range(1, n + burn):
            h[t] = omega + A[t - 1] * h[t - 1]
        return np.sqrt(h[burn:])[:, None] * (rng.standard_normal((n, p)) @ L.T)
    return Sig, draw

def run_cell(Sig, draw, n, R):
    p = Sig.shape[0]; one = np.ones(p)
    ev, U = np.linalg.eigh(Sig); Sih = U @ np.diag(ev ** -0.5) @ U.T
    w = np.linalg.solve(Sig, one); w /= w.sum(); V = w @ Sig @ w
    q = Sih @ one; q /= np.linalg.norm(q)
    rec = None
    for r in range(R):
        ests = E.est_all(draw(n))
        if rec is None:
            names = list(ests); rec = {e: {m: [] for m in ['RL', 'relF', 'relF_sf', 'eps', 'k', 'g2']} for e in names}
        for e, Sh in ests.items():
            for m, v in E.metrics(Sh, Sig, Sih, q, w, V, one).items():
                rec[e][m].append(v)
    return names, {e: {m: np.array(v) for m, v in d.items()} for e, d in rec.items()}

if __name__ == '__main__':
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    out = []
    for design in ['onefactor', 'threefactor']:
        for p in [10, 30]:
            Sig0 = sigma_design(design, p)
            for law in ['gauss', 't3', 'skewt3', 'sv_slow', 'sv_fast']:
                Sig, draw = make_law(law, Sig0)
                for n in [60, 120, 250]:
                    t0 = time.time()
                    names, rec = run_cell(Sig, draw, n, R)
                    a = E.analyse(names, rec)
                    a.update(design=design, p=p, n=n, law=law, R=R, condSigma=float(np.linalg.cond(Sig)))
                    out.append(a)
                    sig = [x for x in a['reversals'] if x['significant']]
                    print(f"{design:11s} p={p} n={n} {law:7s} tau relF {a['kendall_vs_RL']['relF']:+.2f} "
                          f"relF_sf {a['kendall_vs_RL']['relF_sf']:+.2f} k {a['kendall_vs_RL']['k']:+.2f} "
                          f"g2 {a['kendall_vs_RL']['g2']:+.2f} | sig rev {len(sig)} (k ok {sum(x['k_agrees'] for x in sig)}, "
                          f"g2 ok {sum(x['g2_agrees'] for x in sig)}, sf {sum(x['survives_scalefree'] for x in sig)}) "
                          f"[{time.time()-t0:.0f}s]", flush=True)
    json.dump(out, open(outpath('e1b_results.json'), 'w'), indent=1)
