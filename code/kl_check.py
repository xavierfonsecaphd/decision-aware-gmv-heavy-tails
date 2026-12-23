# Check: for elliptical t (nu>4), n*E[RL_n] -> (p-1)(1+kappa_K), kappa_K = E tau^2 - 1 = 2/(nu-4).
# Derivation: elliptical asymptotic cov of sqrt(n)vec(S): (1+k)(I+K)(Sig⊗Sig) + k vecSig vecSig';
# Sigma w = V 1 and M 1 = 0 kill the last two pieces, leaving (1+k) V tr(M Sigma) = (1+k) V (p-1).
import numpy as np, sys
rng=np.random.default_rng(20261214)
p=6
A=rng.standard_normal((p,p)); Sig=A@A.T/p+0.5*np.eye(p)
L=np.linalg.cholesky(Sig); one=np.ones(p)
w=np.linalg.solve(Sig,one); w/=w.sum(); V=w@Sig@w
def rl(S):
    wh=np.linalg.solve(S,one); wh/=wh.sum(); return (wh@Sig@wh-V)/V
for nu in [6.0,8.0,12.0,np.inf]:
    pred=(p-1)*(1 if np.isinf(nu) else (nu-2)/(nu-4))
    out=[]
    for n in [500,2000,8000]:
        R=20000 if n<=2000 else 6000
        vals=np.empty(R)
        for r in range(R):
            Z=rng.standard_normal((n,p))@L.T
            if not np.isinf(nu):
                tau=(nu-2)/rng.chisquare(nu,size=n); Z*=np.sqrt(tau)[:,None]
            vals[r]=n*rl(np.cov(Z,rowvar=False))
        out.append(f"n={n}: {vals.mean():.3f}±{vals.std()/np.sqrt(R):.3f}")
    print(f"nu={nu}: predicted {pred:.3f} | "+" ; ".join(out),flush=True)
