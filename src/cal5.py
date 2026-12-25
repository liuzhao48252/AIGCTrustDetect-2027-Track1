from core5 import *
import blend
from scipy.special import expit
from scipy.optimize import minimize as scipy_minimize


def minimize(fun,start,**kw):
    # Retain the archived defaults on the initial call. Retry line-search failures from
    # the same initialization, changing only the allowed number of evaluations per step.
    initial=scipy_minimize(fun,start,**kw)
    if initial.success or kw.get('method')!='L-BFGS-B' or 'ABNORMAL' not in str(initial.message):return initial
    settings=dict(kw);settings['options']=dict(kw['options'],maxls=100)
    final=scipy_minimize(fun,start,**settings)
    box=np.asarray(kw['bounds'],float)
    pg=final.x-np.clip(final.x-final.jac,box[:,0],box[:,1])
    log('line-search retry maxls=100',final.success,str(final.message),'loss',initial.fun,final.fun,
        'max_abs_param_diff',float(np.max(abs(initial.x-final.x))),'projected_grad_inf',float(np.max(abs(pg))))
    assert final.success and np.isfinite(final.fun) and final.fun<=initial.fun+1.e-8*max(1.,abs(initial.fun))
    assert np.isfinite(pg).all() and np.max(abs(pg))<.025
    return final

def spec(names,method='nll',bias=.16,gate=None):
    return dict(names=names,method=method,bias=bias,ridge=20.,gate=gate)

def apply(sc,conf,heads):
    ps={n:sc[n] for n in conf['names']}
    if 'weights' in heads:return sum(ps[n]*w for n,w in heads['weights'].items())
    return blend.predict(blend.margins(ps),heads,conf['bias'])

blend.minimize=minimize
def getbase(sc,idx,mask,conf):
    ps={n:sc[n] for n in conf['names']}
    assert conf['method']=='nll'
    return blend.train(blend.margins(ps),idx%3,mask,conf['ridge'])
