# Check the reduction: under X_t = sqrt(h_t) Z_t (Z Gaussian, common scalar volatility h),
# RL depends on h only through weights v_t = h_t / sum h, and equals F(sum v_t g g' - c c'),
# c = sum sqrt(v_t/n) g_t, with g_t = Sigma^{-1/2} Z_t sqrt(E h) ~ N(0, I).
import numpy as np
rng = np.random.default_rng(1)
p, n = 6, 300
Q, _ = np.linalg.qr(rng.standard_normal((p, p))); R = Q @ np.diag(np.linspace(1, 5, p)) @ Q.T
Eh = 3.0; Sig = Eh * R; one = np.ones(p)
ev, U = np.linalg.eigh(Sig); Sih = U @ np.diag(ev ** -0.5) @ U.T
w = np.linalg.solve(Sig, one); w /= w.sum(); V = w @ Sig @ w
def RL_from_cov(S):
    wh = np.linalg.solve(S, one); wh /= wh.sum(); return (wh @ Sig @ wh - V) / V
def F(A):  # RL from whitened matrix via the efficiency identity
    q = Sih @ one; q /= np.linalg.norm(q); y = np.linalg.solve(A, q)
    return (y @ y) / (q @ y) ** 2 - 1
worst = 0
for rep in range(200):
    h = 0.05 + rng.pareto(1.5, n) * 2          # any positive weights
    Z = rng.standard_normal((n, p)) @ np.linalg.cholesky(R).T
    X = np.sqrt(h)[:, None] * Z
    S = np.cov(X, rowvar=False, bias=True)       # centred, divisor n
    g = (Sih @ Z.T).T * np.sqrt(Eh)
    v = h / h.sum(); c = (np.sqrt(v / n)[:, None] * g).sum(0)
    B = (v[:, None, None] * g[:, :, None] * g[:, None, :]).sum(0) - np.outer(c, c)
    worst = max(worst, abs(RL_from_cov(S) - F(B)) / max(1e-12, RL_from_cov(S)))
print("max relative discrepancy, direct RL vs weighted-Gaussian reduction:", worst)
