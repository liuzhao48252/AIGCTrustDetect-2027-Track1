from data import *
from reference import metrics,tree,Hist,threadpool_limits
from grams import LENS
from paired import PS
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator,TransformerMixin
import argparse

def assemble(key,order,modes,test_style=None,test_type=None):
    d=Path('run')/key
    mats=[]
    def block(tag):return np.load(d/(tag+'.npy'),mmap_mode='r')
    for mode in modes.split():
        if mode=='base':
            x=np.load('run/style.npy')[order]
            if test_style is not None:x=np.vstack([x,test_style])
            mats.extend([x]+[block(f'z{n}') for n in LENS])
        elif mode=='pair':mats.extend(block(t) for t in PS)
        elif mode=='typo':
            x=np.load('run/style_more.npy')[order]
            if test_type is not None:x=np.vstack([x,test_type])
            mats.append(x)
        elif mode=='lm':mats.extend(block(t) for t in ['lmchar','lmword'])
        else:mats.append(block(mode))
    z=np.column_stack(mats)
    assert np.isfinite(z).all()
    return z

class Bound(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None):return self
    def transform(self,X):return np.clip(X,-6,6)

def fit_estimator(name,X,y):
    modes,kind=SPECS[name]
    if kind=='tree':est=tree()
    elif kind=='binary':
        mask=y!=1;X=X[mask];y=y[mask]
        est=Hist(max_iter=215,max_leaf_nodes=19,learning_rate=.085,early_stopping=False,l2_regularization=2.,random_state=139)
    elif kind=='logit':est=make_pipeline(StandardScaler(),Bound(),LogisticRegression(C=.04,solver='lbfgs',max_iter=600,tol=1e-6))
    else:raise ValueError(kind)
    return est.fit(X,y)

SPECS={'format':('base typo','tree')}
