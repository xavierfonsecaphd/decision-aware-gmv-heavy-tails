"""Check of Kim, Tae & Lee (2025) Jacobian and Reviewer 2's factorisation (2026-12-14).
J := dw/dSigma_hat = -w^T (x) S^{-1} + D w (w (x) w)^T,  D = 1^T S^{-1} 1   (column-major vec)
Claim (R2): J = M (w^T (x) I),  M = -(I - w 1^T) S^{-1}.  Then J J^T = ||w||^2 M M^T, rank J = n-1.
Also: dims of the kernels Kim et al. assume in Prop. 1 / Remark.
"""
import numpy as np
rng = np.random.default_rng(1)
for n in [3, 5, 8]:
    A = rng.standard_normal((n, n)); S = A @ A.T + n * np.eye(n)
    one = np.ones(n); Si = np.linalg.inv(S)
    w = Si @ one / (one @ Si @ one); D = one @ Si @ one
    J = -np.kron(w[None, :], Si) + D * np.outer(w, np.kron(w, w))
    # finite-difference Jacobian (column-major vec)
    eps = 1e-7; Jfd = np.zeros((n, n * n))
    for k in range(n * n):
        E = np.zeros(n * n); E[k] = eps; E = E.reshape(n, n, order="F")
        S2 = S + E; x = np.linalg.solve(S2, one); Jfd[:, k] = (x / x.sum() - w) / eps
    M = -(np.eye(n) - np.outer(w, one)) @ Si
    Jfac = M @ np.kron(w[None, :], np.eye(n))
    sv = np.linalg.svd(J, compute_uv=False)
    K1 = np.kron(np.outer(w, w), Si @ Si)
    print(f"n={n}: |J - J_fd|={np.abs(J-Jfd).max():.1e}  |J - M(w^T(x)I)|={np.abs(J-Jfac).max():.1e}  "
          f"rank J={np.sum(sv>1e-10*sv[0])} (n-1={n-1})  "
          f"sv(J)/(|w| sv(M)) max dev={np.max(np.abs(sv[:n-1]/(np.linalg.norm(w)*np.linalg.svd(M,compute_uv=False)[:n-1])-1)):.1e}  "
          f"dim ker((S^-1)^2)={n-np.linalg.matrix_rank(Si@Si)}  dim ker(ww^T (x) S^-2)={n*n-np.linalg.matrix_rank(K1)}")
