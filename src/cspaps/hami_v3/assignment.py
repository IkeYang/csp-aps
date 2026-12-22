"""One-to-at-most-B-heights assignment. Bounds via nonnegative Lagrange multipliers."""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import time
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from numba import njit


@dataclass
class Assignment:
    choice: np.ndarray
    power: float
    bound: float
    status: str
    rounds: int
    elapsed: float


def selected(choice, F, power):
    i = np.flatnonzero(choice>=0)
    return F[i,choice[i]].sum(axis=0), float(power[i,choice[i]].sum())


@njit(cache=True)
def improve(choice,F,p,cap,order):
    """Only accept moves feasible across the complete list of potentially binding constraints."""
    left=cap.copy()
    n,k,m=F.shape
    for i in range(n):
        if choice[i]>=0:
            left -= F[i,choice[i]]
    for t in order:
        i,j=t//k,t%k
        old=choice[i]
        if old>=0 and p[i,old]>=p[i,j] or p[i,j]<=0:
            continue
        ok=True
        for g in range(m):
            if F[i,j,g]>left[g]+(F[i,old,g] if old>=0 else 0):
                ok=False
                break
        if ok:
            if old>=0:
                left+=F[i,old]
            choice[i]=j
            left-=F[i,j]
    return choice


def bound_from_prices(f,p,cap,prices):
    """Every nonnegative price vector gives an upper bound, also for a partial cut set."""
    return float(prices@cap+np.maximum(0., (p-f@prices).max(axis=1)).sum())


def solve(f,p,cap,warm=None,*,max_rounds=35,seconds=18.,exact=False):
    t0=time.perf_counter()
    n,k,m=f.shape
    if np.any(cap<0):
        raise ValueError("background_infeasible")
    if not np.isfinite(f).all() or (f<0).any() or not np.isfinite(p).all() or not np.isfinite(cap).all():
        raise ValueError("missing_data")
    if exact:
        one=sparse.kron(sparse.eye(n),np.ones((1,k)))
        a=sparse.vstack([one,sparse.csc_matrix(f.reshape(n*k,m).T)],format="csc")
        res=milp(-p.ravel(),integrality=1,bounds=Bounds(0,1),
                 constraints=LinearConstraint(a,ub=np.r_[np.ones(n),cap]),
                 options={"time_limit":seconds,"mip_rel_gap":1.e-9})
        if res.x is None:
            raise RuntimeError("proven_infeasible" if res.status==2 else "timeout_no_incumbent")
        x=res.x.reshape(n,k)
        choice=np.where(x.max(axis=1)>.5,x.argmax(axis=1),-1)
        return Assignment(choice,selected(choice,f,p)[1],float(-res.mip_dual_bound),
                          "optimal" if res.success else "timeout_with_incumbent",1,time.perf_counter()-t0)
    incumbent=np.full(n,-1,int) if warm is None else warm.copy()
    load,power=selected(incumbent,f,p)
    if np.any(load>cap+1.e-9):
        raise ValueError("initial_assignment_infeasible")
    ub=float(np.maximum(0,p.max(axis=1)).sum())
    best=np.argmax(p,axis=1)
    best[p.max(axis=1)<=0]=-1
    usage,_=selected(best,f,p)
    if np.all(usage<=cap):
        return Assignment(best,ub,ub,"unconstrained_optimal",0,time.perf_counter()-t0)
    if seconds<=0:
        return Assignment(incumbent,power,ub,"timeout_with_incumbent",0,time.perf_counter()-t0)
    # Add violated rows from the full residual capacity vector. The dual bound
    # is valid even if we stop before the complete LP converges.
    one=sparse.kron(sparse.eye(n,format="csr"),np.ones((1,k)),format="csr") if k>1 else None
    denom=np.maximum(cap,1.e-7)
    cuts=[]
    failure="iteration_limit"
    order=np.argsort(-p.ravel(),kind="stable")
    primal=incumbent.copy()
    for iteration in range(1,max_rounds+1):
        left_s=seconds-(time.perf_counter()-t0)
        if left_s<=0:
            failure="timeout_with_incumbent"
            break
        rel=(usage-cap)/denom
        rel[cuts]=-np.inf
        # Avoid feeding HiGHS thousands of nearly identical neighbouring cells.
        rank=np.argsort(-rel)
        new=rank[rel[rank]>1.e-10][:6]
        if not len(new):
            failure="lp_rounding"
            break
        cuts.extend(new.tolist())
        a=(f[:,:,cuts]/denom[cuts]).reshape(n*k,-1).T
        b=cap[cuts]/denom[cuts]
        if k>1:
            a=sparse.vstack((sparse.csr_matrix(a),one),format="csc")
            b=np.r_[b,np.ones(n)]
        res=linprog(-p.ravel(),A_ub=a,b_ub=b,bounds=(0.,1.),method="highs-ds",
                    options={"time_limit":max(.001,left_s),"dual_feasibility_tolerance":1.e-9,
                             "primal_feasibility_tolerance":1.e-9})
        if not res.success:
            failure="timeout_with_incumbent" if res.status==1 else "lp_failure"
            break
        prices=np.maximum(0.,-res.ineqlin.marginals[:len(cuts)])/denom[cuts]
        ub=min(ub,bound_from_prices(f[:,:,cuts],p,cap[cuts],prices))
        x=np.clip(res.x.reshape(n,k),0.,1.)
        usage=x.ravel()@f.reshape(n*k,m)
        primal=np.where(x.max(axis=1)>.9999999,x.argmax(axis=1),-1)
        # A rounded solution may exceed constraints missing from an early LP.
        # Do not publish it until it has passed the entire model.
        if np.all(usage<=cap+1.e-7):
            failure="lp_rounding"
            break
    use,score=selected(primal,f,p)
    for _ in range(n):
        if np.all(use<=cap):
            break
        g=np.argmax((use-cap)/denom)
        idx=np.flatnonzero(primal>=0)
        loss=p[idx,primal[idx]]
        remove=idx[np.argmax(f[idx,primal[idx],g]/np.maximum(loss,1.e-14))]
        use-=f[remove,primal[remove]]
        primal[remove]=-1
    filled=improve(primal,f,p,cap,order)
    use,score=selected(filled,f,p)
    if np.all(use<=cap+1.e-9) and score>power:
        power,incumbent=score,filled
    if ub + 1.e-7 < power:
        raise ArithmeticError("invalid upper bound")
    return Assignment(incumbent,power,max(ub,power),failure,iteration,time.perf_counter()-t0)


def small_oracle(f,p,cap,B):
    """Exhaustive enumeration for genuinely small instances only."""
    n,k,_=f.shape
    if (k+1)**n>2_000_000:
        raise ValueError("sample too large")
    best=-np.inf
    for choice in itertools.product(range(-1,k),repeat=n):
        if len(set(choice)-{-1})>B:
            continue
        usage,power=selected(np.array(choice),f,p)
        if np.all(usage<=cap) and power>best:
            best=power
    return best


def small_test():
    rng=np.random.default_rng(20261218)
    f=rng.uniform(.1,1.5,(6,3,8))
    p=rng.uniform(.2,1.2,(6,3))
    cap=rng.uniform(2.,4.,8)
    rows=[]
    for b in (1,2,3):
        oracle=small_oracle(f,p,cap,b)
        mip=0.
        for pair in itertools.combinations(range(3),b):
            solution=solve(f[:,pair,:],p[:,pair],cap,exact=True)
            mip=max(mip,solution.power)
        assert abs(oracle-mip)<1.e-8
        rows.append(dict(id="T-MIP-"+str(b),B=b,exhaustive=oracle,milp=mip,residual=mip-oracle))
    return rows
