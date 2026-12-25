from data import *

from scipy.optimize import minimize
from scipy.special import expit
import argparse

def design(q):
    # g = generated vs rest, r = refined vs human conditional on a non-generated text.
    q=np.clip(q,1e-6,1-1e-6)
    return (np.log(q[:,1]/(q[:,0]+q[:,2])) if q.shape[1]==3 else None,np.log(q[:,-1]/q[:,0]))

def margins(scores):
    result=[{},{}]
    for k,p in scores.items():
        for t,v in enumerate(design(p)):
            if v is not None:result[t][k]=np.clip(v,-11.,11.)
    return result

def solve(X,y,ridge):
    # Nonnegative per-model contributions, unpenalized intercept.
    def fg(beta):
        s=X@beta[:-1]+beta[-1]
        r=expit(s)-y
        penalty=ridge/2*beta[:-1]@beta[:-1]
        return np.sum(np.logaddexp(0,s)-s*y)+penalty,np.r_[X.T@r+ridge*beta[:-1],r.sum()]
    start=np.r_[np.full(X.shape[1],1/X.shape[1]),0.]
    b=minimize(fg,start,method='L-BFGS-B',jac=True,bounds=[(0.,2.)]*X.shape[1]+[(-3,3)],options={'maxiter':500,'ftol':1.e-11,'gtol':1.e-6})
    if not b.success:raise RuntimeError(b.message)
    return b.x

def train(ms,y,mask,ridge):
    out=[]
    for t,m in enumerate(ms):
        keep=mask if t==0 else mask&(y!=1)
        label=(y[keep]==(1 if t==0 else 2)).astype(float)
        X=np.column_stack(list(m.values()))
        b=solve(X[keep],label,ridge)
        out.append(dict(intercept=float(b[-1]),coef={n:float(v) for n,v in zip(m,b[:-1]) if v>1e-9}))
    return out

def predict(ms,heads,offset=0.):
    p=[]
    for t,(m,h) in enumerate(zip(ms,heads)):
        s=sum(m[k]*w for k,w in h['coef'].items())+h['intercept']
        p.append(expit(s+(offset if t==1 else 0.)))
    g,r=p
    return np.column_stack(((1-g)*(1-r),g,(1-g)*r))
