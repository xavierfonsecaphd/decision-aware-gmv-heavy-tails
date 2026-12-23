# Does per-replicate RL (sample covariance, i.i.d. t, p=6) have finite variance? Hill estimate of its tail index.
import numpy as np
rng=np.random.default_rng(3); p=6; r=np.random.default_rng(7); beta=r.uniform(.5,1.5,p); idio=r.uniform(.5,2,p)
Sig=np.outer(beta,beta)+np.diag(idio); L=np.linalg.cholesky(Sig); one=np.ones(p); w=np.linalg.solve(Sig,one); w/=w.sum(); V=w@Sig@w
for nu in [2.5,3.0]:
  for n in [250,1000]:
    R=[]
    for _ in range(20000):
        Z=rng.standard_normal((n,p))@L.T; W=rng.chisquare(nu,n)/nu; X=Z/np.sqrt(W)[:,None]
        S=np.cov(X.T); wh=np.linalg.solve(S,one); wh/=wh.sum(); R.append((wh@Sig@wh-V)/V)
    R=np.sort(np.array(R))[::-1]
    for k in [200,1000]:
        print(f"nu={nu} n={n} k={k}: Hill tail index of RL = {1/np.mean(np.log(R[:k]/R[k])):.2f}", flush=True)
