# Item 1: sign of R* = -sign(N), N = Σ Γ_i^{-1/a} (Y_i'Mw)(Y_i'w). Elliptical marks => N symmetric => P(R*>0) = 1/2 exactly.
# Check: Gaussian marks (should be 0.5) vs the paper's skew marks Y = g(Z) - E g(Z), g(z) = δ|z| + sqrt(1-δ²) z (δ for α = 5).
import numpy as np
rng = np.random.default_rng(21); p = 6
r = np.random.default_rng(7); b = r.uniform(0.5, 1.5, p); d = r.uniform(0.5, 2.0, p); R0 = np.outer(b, b) + np.diag(d)
def stats(marks, nu=3.0, Mrep=20000, N=1500, chunk=1000):
    a = nu / 2
    Y0 = marks(400000); Sig = np.cov(Y0.T); one = np.ones(p); w = np.linalg.solve(Sig, one); w /= w.sum(); V = w @ Sig @ w
    M = np.linalg.inv(Sig) - np.outer(w, w) / V; Mw = M @ w
    co = np.mean((Y0 @ Mw) * (Y0 @ w)); cs = np.mean((Y0 @ Mw) * (Y0 @ w) ** 2); cs3 = np.mean((Y0 @ Mw) ** 3)
    neg = 0
    for s in range(0, Mrep, chunk):
        Gam = np.cumsum(rng.exponential(size=(chunk, N)), 1); Y = marks(chunk * N).reshape(chunk, N, p)
        Nn = ((Gam ** (-1 / a)) * (Y @ Mw) * (Y @ w)).sum(1); neg += (Nn < 0).sum()
    return neg / Mrep, co, cs, cs3
L = np.linalg.cholesky(R0)
gauss = lambda m: rng.standard_normal((m, p)) @ L.T
al = 5.0; de = al / np.sqrt(1 + al * al)
def skew(m):
    Z = rng.standard_normal((m, p)) @ L.T; Y = de * np.abs(Z) + np.sqrt(1 - de * de) * Z
    return Y - de * np.sqrt(np.diag(R0) * 2 / np.pi)       # centre: E|Z_j| = sd_j*sqrt(2/pi)
for name, mk in [('Gaussian marks', gauss), ('skew marks (alpha=5)', skew)]:
    P, co, cs, cs3 = stats(mk)
    print(f"{name}: P(LW better in the limit) = P(N<0) = {P:.4f} (se {np.sqrt(P*(1-P)/20000):.4f}); "
          f"E[(Y'Mw)(Y'w)] = {co:.4f}; E[(Y'Mw)(Y'w)^2] = {cs:.4f}; E[(Y'Mw)^3] = {cs3:.4f}", flush=True)
