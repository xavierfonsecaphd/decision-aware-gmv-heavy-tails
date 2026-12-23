# B — mean relative loss under volatility clustering (SV with Kesten SRE volatility).
# (1) Simulate n^{a-1} E[RL_n] for X_t = sqrt(h_t) Z_t, h_t = omega + A_t h_{t-1}, A = beta + gam*eta^2.
#     By the reduction (sv_reduction_check.py), RL = F(sum v g g' - c c') with Gaussian g, so we
#     simulate h paths (vectorised across replicates) and Gaussian g directly. Whitened space: q fixed.
# (2) Conjectured constant (cluster version of Thm E(c)):
#     K_dep = C_+ (E h)^{-a} ∫_0^∞ D(y) a y^{-a-1} dy,
#     D(y) = E[ F(I + Σ_{j>=0} y Π_j g_j g_j') - F(I + Σ_{j>=1} y Π_j g_j g_j') ],  Π_0 = 1, Π_j = A_1...A_j,
#     C_+ from Goldie's formula C_+ = E[(A h + ω)^a - (A h)^a] / (a E[A^a log A]), h stationary ⟂ A.
from paths import DATA, RESULTS, out as outpath  # repository paths
import numpy as np, sys, json, time
from scipy.optimize import brentq

def sv_params(beta, kappa=3.0, omega=0.05):
    a = kappa / 2; x, wt = np.polynomial.hermite_e.hermegauss(200)
    f = lambda gm: np.sum(wt * (beta + gm * x ** 2) ** a) / np.sqrt(2 * np.pi) - 1
    gm = brentq(f, 1e-8, 1 - beta - 1e-9)
    return a, gm, omega / (1 - beta - gm)

def F_batch(Abat, q):
    y = np.linalg.solve(Abat, np.broadcast_to(q, Abat.shape[:-1])[..., None])[..., 0]
    return (y * y).sum(-1) / (y @ q) ** 2 - 1

def simulate_mean(beta, n, reps, p, rng, omega=0.05, burn=3000, chunk=2000):
    a, gm, Eh = sv_params(beta, omega=omega)
    q = np.ones(p) / np.sqrt(p)                  # isotropic g: any unit q gives the same law
    out = []
    for c0 in range(0, reps, chunk):
        m = min(chunk, reps - c0)
        h = np.full(m, Eh)
        for _ in range(burn):
            h = omega + (beta + gm * rng.standard_normal(m) ** 2) * h
        S = np.zeros((m, p, p)); s1 = np.zeros((m, p)); H = np.zeros(m)
        for t in range(n):
            h = omega + (beta + gm * rng.standard_normal(m) ** 2) * h
            g = rng.standard_normal((m, p)); x = np.sqrt(h)[:, None] * g
            S += x[:, :, None] * x[:, None, :]; s1 += x; H += h
        A = S / n - (s1 / n)[:, :, None] * (s1 / n)[:, None, :]
        out.append(F_batch(A, q))
    rl = np.concatenate(out)
    return a, rl

def goldie_C(beta, a, gm, omega, rng, N=2_000_000, burn=20000):
    # stationary h sample from one long path (thinned), independent A
    h = omega / (1 - beta - gm); hs = np.empty(N // 10)
    k = 0
    for t in range(burn + N):
        h = omega + (beta + gm * rng.standard_normal() ** 2) * h
        if t >= burn and (t - burn) % 10 == 0 and k < len(hs):
            hs[k] = h; k += 1
    A = beta + gm * rng.standard_normal(len(hs)) ** 2
    num = np.mean((A * hs + omega) ** a - (A * hs) ** a)
    A2 = beta + gm * rng.standard_normal(4_000_000) ** 2
    den = a * np.mean(A2 ** a * np.log(A2))
    return num / den

def K_dep(beta, p, rng, omega=0.05, M=20000, J=20000, ngrid=64, ymin=1e-5):
    a, gm, Eh = sv_params(beta, omega=omega)
    q = np.ones(p) / np.sqrt(p)
    logy = np.linspace(np.log(ymin), np.log(1e5), ngrid); dly = logy[1] - logy[0]
    # common random numbers across y
    # Σ_{j>=1} Π_j g_j g_j' accumulated on the fly (memory-light); Π_j = A_1...A_j
    Pi = np.ones(M); tailw = np.zeros((M, p, p))
    for j in range(J):
        Pi = Pi * (beta + gm * rng.standard_normal(M) ** 2)
        if Pi.max() < 1e-9: break
        gj = rng.standard_normal((M, p)); tailw += Pi[:, None, None] * gj[:, :, None] * gj[:, None, :]
    g0 = rng.standard_normal((M, p)); head = g0[:, :, None] * g0[:, None, :]
    D = np.empty(ngrid)
    for i, ly in enumerate(logy):
        y = np.exp(ly)
        A1 = np.eye(p) + y * (head + tailw); A2 = np.eye(p) + y * tailw
        D[i] = np.mean(F_batch(A1, q) - F_batch(A2, q))
    integ = np.sum(D * a * np.exp(-a * logy)) * dly      # ∫ D(y) a y^{-a-1} dy = ∫ D a y^{-a} dlog y
    integ += (p - 1) * a * ymin ** (2 - a) / (2 - a)      # small-y region: D(y) ~ (p-1) y^2 (cross terms have mean 0)
    Cp = goldie_C(beta, a, gm, omega, rng)
    return dict(a=a, gamma=gm, Eh=Eh, Cplus=Cp, integral=integ, K=Cp * Eh ** (-a) * integ,
                tail_trunc=float(Pi.max()), J_used=j + 1, D_small=float(D[0]), D_large=float(D[-1]))

if __name__ == '__main__':
    # Table S1: conjectured constant K_dep (mean and sd over three seeds) and simulated n^{a-1} E[RL_n].
    p = 6; res = {}
    K_SEEDS = [20261214, 20261215, 20261216]; SIM_SEED = 20261217
    for beta in [0.5, 0.8]:
        ks = []
        for s in K_SEEDS:
            t0 = time.time(); kd = K_dep(beta, p, np.random.default_rng(s)); ks.append(kd)
            print(f"beta={beta} seed={s}: K_dep = {kd['K']:.3f} (C+={kd['Cplus']:.3f}, E h={kd['Eh']:.3f}, "
                  f"integral={kd['integral']:.3f}, lags={kd['J_used']}) [{time.time()-t0:.0f}s]", flush=True)
        Kv = np.array([k['K'] for k in ks])
        print(f"beta={beta}: K_dep = {Kv.mean():.3f} +- {Kv.std(ddof=1):.3f} over {len(Kv)} seeds", flush=True)
        rows = []
        if len(sys.argv) > 1 and sys.argv[1] == 'Konly':
            res[str(beta)] = dict(K_runs=ks, K_mean=float(Kv.mean()), K_sd=float(Kv.std(ddof=1))); continue
        rng = np.random.default_rng(SIM_SEED)
        for n, reps in [(500, 20000), (2000, 12000), (8000, 6000), (32000, 3000)]:
            t0 = time.time(); a, rl = simulate_mean(beta, n, reps, p, rng)
            sc = n ** (a - 1); se = rl.std() / np.sqrt(len(rl))
            rows.append(dict(n=n, reps=reps, scaled_mean=float(sc * rl.mean()), scaled_se=float(sc * se),
                             scaled_median_typ=float(n ** (2 * (2 * a - 2) / (2 * a)) * np.median(rl))))
            print(f"  n={n:6d} reps={reps}: n^(a-1) E RL = {sc*rl.mean():.3f} +- {sc*se:.3f} [{time.time()-t0:.0f}s]", flush=True)
        res[str(beta)] = dict(K_runs=ks, K_mean=float(Kv.mean()), K_sd=float(Kv.std(ddof=1)), sims=rows)
    json.dump(res, open(outpath('sv_mean_check.json'), 'w'), indent=1)
