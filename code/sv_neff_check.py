# Check of Lemma P / Lemma U: c*E[sum v^2] <= E RL <= C*E[(1+hbar/h*)(sum v^2 + n^-2)], v_t = h_t/sum h.
from paths import DATA, RESULTS, out as outpath  # repository paths
import numpy as np, json
from scipy.optimize import brentq
from scipy import integrate
def gamma_for(beta,a):
    f=lambda g: integrate.quad(lambda x:(beta+g*x*x)**a*np.exp(-x*x/2)/np.sqrt(2*np.pi),-np.inf,np.inf)[0]-1
    return brentq(f,1e-4,2)
def RL(A,q):
    x=np.linalg.solve(A,q); return (x@x)/(q@x)**2-1
rng=np.random.default_rng(3); p=6; a=1.5; omega=0.05; q=np.ones(p)/np.sqrt(p)
out={}
for beta in [0.5,0.8]:
    g=gamma_for(beta,a); hs=omega/(1-beta)
    for n in [250,1000,4000]:
        reps=1500; r=[]; s=[]; up=[]
        h=omega/(1-beta-g)*np.ones(reps)
        for _ in range(3000): h=omega+(beta+g*rng.standard_normal(reps)**2)*h
        H=np.empty((reps,n))
        for t in range(n): h=omega+(beta+g*rng.standard_normal(reps)**2)*h; H[:,t]=h
        for i in range(reps):
            X=np.sqrt(H[i])[:,None]*rng.standard_normal((n,p))
            r.append(RL(np.cov(X.T,bias=True),q))
            v=H[i]/H[i].sum(); sv=(v*v).sum(); s.append(sv); up.append((1+H[i].mean()/hs)*(sv+n**-2.))
        r,s,up=map(np.array,(r,s,up))
        out[f"{beta}_{n}"]=dict(ERL=r.mean(),se=r.std()/np.sqrt(reps),Esv2=s.mean(),ratio_lower=r.mean()/s.mean(),ratio_upper=r.mean()/up.mean(),ratio_pm1=r.mean()/((p-1)*s.mean()))
        print(beta,n,{k:round(float(v),4) for k,v in out[f"{beta}_{n}"].items()},flush=True)
json.dump(out,open(outpath('sv_neff_check.json'), 'w'),indent=1)
