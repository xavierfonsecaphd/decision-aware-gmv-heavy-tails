"""Numerical checks for the revised theory (post-ANOR rejection).

R1  Exact displacement (no Taylor):  w_hat - w = -(I - w_hat 1^T) S_hat^{-1} E w
                                     w_hat - w = -(I - w 1^T) S^{-1} E w_hat
R2  Reduced-coordinate form:         w_hat - w = -D (D^T S_hat D)^{-1} D^T E w,  D basis of 1-perp
R3  Exact regret quadratic form:     R = u^T M u,  u = E w_hat,  M = S^{-1} - w w^T / V,  M 1 = 0
R4  Exact blind subspace:            E w = c 1  =>  w_hat = w exactly (any size of E)
R5  Relative-error bound:            R/V <= eps^2/(1-eps^2),  eps = ||S^{-1/2} E S^{-1/2}||_2 < 1
R6  Kantorovich (sharp, unconditional): (V+R)/V = q^T A^{-2} q / (q^T A^{-1} q)^2 <= (k+1)^2/(4k),
    A = S^{-1/2} S_hat S^{-1/2}, k = cond(A); attained when q = (u_min+u_max)/sqrt2
R7  Old Thm 4.2(c) ratio R / (||w||^2 ||E||^2 cond S) scales like 1/s under (S,E)->(sS,sE)
R8  Two-asset closed form: w_hat - w = -d [(Ew)_1-(Ew)_2] / (d^T S_hat d),  d=(1,-1)
"""
import numpy as np

rng = np.random.default_rng(20261211)


def gmvp(S):
    x = np.linalg.solve(S, np.ones(len(S)))
    return x / x.sum()


def rand_spd(p, cond):
    Q, _ = np.linalg.qr(rng.standard_normal((p, p)))
    ev = np.geomspace(1.0, cond, p)
    return Q @ np.diag(ev) @ Q.T


def sqrtm_inv(S):
    ev, U = np.linalg.eigh(S)
    return U @ np.diag(ev ** -0.5) @ U.T


def sym(X):
    return (X + X.T) / 2


worst = {k: 0.0 for k in ["R1a", "R1b", "R2", "R3", "R4", "R5viol", "R6viol", "R8"]}
for trial in range(2000):
    p = int(rng.integers(2, 40))
    S = rand_spd(p, float(rng.choice([2, 10, 100, 1000])))
    one = np.ones(p)
    w = gmvp(S)
    V = w @ S @ w
    # random error, scaled so S_hat stays SPD but can be LARGE (not small-perturbation)
    G = sym(rng.standard_normal((p, p)))
    Si = sqrtm_inv(S)
    Et = Si @ G @ Si
    lam_min_rel = np.linalg.eigvalsh(sqrtm_inv(S) @ Et @ sqrtm_inv(S)).min()
    scale = rng.uniform(0.05, 0.98) / max(1e-12, -lam_min_rel) if lam_min_rel < 0 else rng.uniform(0.05, 5)
    E = scale * Et
    Sh = S + E
    if np.linalg.eigvalsh(Sh).min() <= 0:
        continue
    wh = gmvp(Sh)
    d = wh - w
    R = wh @ S @ wh - V
    nrm = np.linalg.norm(d) + 1e-300
    # R1
    r1a = -(np.eye(p) - np.outer(wh, one)) @ np.linalg.solve(Sh, E @ w)
    r1b = -(np.eye(p) - np.outer(w, one)) @ np.linalg.solve(S, E @ wh)
    worst["R1a"] = max(worst["R1a"], np.linalg.norm(r1a - d) / nrm)
    worst["R1b"] = max(worst["R1b"], np.linalg.norm(r1b - d) / nrm)
    # R2
    D = np.vstack([np.eye(p - 1), -np.ones((1, p - 1))])  # columns span 1-perp
    r2 = -D @ np.linalg.solve(D.T @ Sh @ D, D.T @ E @ w)
    worst["R2"] = max(worst["R2"], np.linalg.norm(r2 - d) / nrm)
    # R3
    M = np.linalg.inv(S) - np.outer(w, w) / V
    u = E @ wh
    worst["R3"] = max(worst["R3"], abs(u @ M @ u - R) / max(R, 1e-300))
    # R4: add an arbitrary-size blind error  E_b with E_b w = c 1 (built as c*(1 w^T + w 1^T)/... )
    c = rng.normal() * 10
    # E_b = c*(one one^T)/ (one^T w)=c*11^T gives E_b w = c 1 ; plus any F with F w = 0
    F = sym(rng.standard_normal((p, p)))
    Pw = np.eye(p) - np.outer(w, w) / (w @ w)
    F = Pw @ F @ Pw  # F w = 0
    Eb = 0.1 * abs(c) * np.outer(one, one) + 3 * F
    Shb = S + Eb
    if np.linalg.eigvalsh(Shb).min() > 0:
        worst["R4"] = max(worst["R4"], np.linalg.norm(gmvp(Shb) - w))
    # R5
    A = Si @ Sh @ Si
    eps = np.linalg.norm(A - np.eye(p), 2)
    if eps < 1:
        worst["R5viol"] = max(worst["R5viol"], R / V - eps**2 / (1 - eps**2))
    # R6
    ev = np.linalg.eigvalsh(A)
    k = ev.max() / ev.min()
    q = Si @ one
    q /= np.linalg.norm(q)
    Ai = np.linalg.inv(A)
    eff = (q @ Ai @ Ai @ q) / (q @ Ai @ q) ** 2
    assert abs(eff - (V + R) / V) < 1e-8 * eff
    worst["R6viol"] = max(worst["R6viol"], (V + R) / V - (k + 1) ** 2 / (4 * k))
    # R8
    if p == 2:
        dd = np.array([1.0, -1.0])
        Ew = E @ w
        r8 = -dd * (Ew[0] - Ew[1]) / (dd @ Sh @ dd)
        worst["R8"] = max(worst["R8"], np.linalg.norm(r8 - d) / nrm)

for k_, v_ in worst.items():
    print(f"{k_:7s} worst = {v_:.3e}")

# R6 attainment
p = 6
S = rand_spd(p, 50)
Si = sqrtm_inv(S)
ev_s, U = np.linalg.eigh(S)
one = np.ones(p)
q = Si @ one
q /= np.linalg.norm(q)
# build A with eigenvalues a<b on plane {q, q_perp} so that q=(u1+u2)/sqrt2
qp = rng.standard_normal(p); qp -= (qp @ q) * q; qp /= np.linalg.norm(qp)
a, b = 0.5, 8.0
Mx, mx = 1 / a, 1 / b                 # Kantorovich in x = 1/lambda
pm = Mx / (Mx + mx)                   # extremal weight on lambda = b
u2 = np.sqrt(pm) * q + np.sqrt(1 - pm) * qp
u1 = np.sqrt(1 - pm) * q - np.sqrt(pm) * qp
A = np.eye(p) + (a - 1) * np.outer(u1, u1) + (b - 1) * np.outer(u2, u2)
Ssq = np.linalg.inv(Si)
Sh = Ssq @ A @ Ssq
w, wh = gmvp(S), gmvp(Sh)
V = w @ S @ w
R = wh @ S @ wh - V
kk = b / a
print(f"R6 attainment: R/V = {R/V:.12f}  Kantorovich (k-1)^2/(4k) = {(kk-1)**2/(4*kk):.12f}")

# R7 scale counterexample to the old 'absolute C0'
S = rand_spd(8, 10)
E = 0.05 * sym(rng.standard_normal((8, 8)))
for s in [1e-3, 1, 1e3]:
    Ss, Es = s * S, s * E
    w, wh = gmvp(Ss), gmvp(Ss + Es)
    R = wh @ Ss @ wh - w @ Ss @ w
    ratio = R / (np.linalg.norm(w) ** 2 * np.linalg.norm(Es, 2) ** 2 * np.linalg.cond(Ss))
    print(f"R7 s={s:8.0e}: R/(|w|^2|E|^2 cond) = {ratio:.3e}")
