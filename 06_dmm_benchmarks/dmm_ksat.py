"""Reference check of the DMM equations on random 3-SAT (Bearden, Pei & Di Ventra 2020):
the unweighted clause DMM should solve satisfiable random 3-SAT below the threshold (ratio 4.0)."""
import numpy as np, time
def random_3sat(n, ratio, seed):
    rng=np.random.default_rng(seed); m=int(ratio*n)
    var=np.array([rng.choice(n,3,replace=False) for _ in range(m)]); q=rng.choice([-1.0,1.0],(m,3)); return var,q
def dmm_ksat(var,q,n,seed=0,steps=200000,alpha=5,beta=20,gamma=.25,delta=.05,eps=1e-3,zeta=.1,dt_min=2**-7,dt_max=1e3,dv_max=None):
    rng=np.random.default_rng(seed); M=len(var); v=rng.uniform(-1,1,n); xs=np.full(M,.5); xl=np.ones(M); k=var.shape[1]
    for t in range(steps):
        tl=1-q*v[var]; Cm=.5*tl.min(1)
        if t%10==0:
            unsat=(Cm>=.5-1e-12) # clause violated by sign readout iff all literals false: 1-q v>=1 => q v<=0
            x=v>0; lit=np.where(q>0,x[var],~x[var]); nviol=(~lit.any(1)).sum()
            if nviol==0: return t, 0
        # G: min over the other literals
        srt=np.sort(tl,1); amin=tl.argmin(1)
        other=np.where(np.arange(k)[None,:]==amin[:,None], srt[:,1:2], srt[:,0:1])
        G=.5*q*other; Rm=np.where(np.arange(k)[None,:]==amin[:,None], .5*(q-v[var]),0)
        coef=xl[:,None]*xs[:,None]*G+(1+zeta*xl[:,None])*(1-xs[:,None])*Rm
        dv=np.bincount(var.ravel(),weights=coef.ravel(),minlength=n)
        mx=np.abs(dv).max(); dt=np.clip((dv_max if dv_max else 1.0)/mx,dt_min,dt_max)
        v=np.clip(v+dt*dv,-1,1); xs=np.clip(xs+dt*beta*(xs+eps)*(Cm-gamma),0,1); xl=np.clip(xl+dt*alpha*(Cm-delta),1,1e4*M)
    return steps, nviol
if False:
    for n in [100,300,1000]:
        for s in range(3):
            var,q=random_3sat(n,4.0,s); t=time.time(); st,nv=dmm_ksat(var,q,n,seed=s,steps=100000)
            print(n,s,'steps',st,'violated',nv,f'{time.time()-t:.1f}s',flush=True)
