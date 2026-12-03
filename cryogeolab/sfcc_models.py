"""Temperature-domain SFCC shape models; x=-T in K, strictly positive."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr
from .models import MODELS as LEGACY, fit_model as legacy_fit
MODELS={**LEGACY,
'vg_constrained':lambda x,p:p[0]+p[1]*(1+(x/p[2])**p[3])**(-(1-1/p[3])),
'brooks_corey':lambda x,p:p[0]+p[1]*np.minimum(1,(x/p[2])**(-p[3])),
'weibull':lambda x,p:p[0]+p[1]*np.exp(-(x/p[2])**p[3]),
'kosugi_lognormal':lambda x,p:p[0]+p[1]*ndtr(-np.log(x/p[2])/p[3])}

def fit(name,x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=1 or x.shape!=y.shape or len(x)<5 or np.any(x<=0) or np.any(y<0) or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Invalid inputs or fewer than five training bins')
    if name in LEGACY:return legacy_fit(name,x,y)
    scale=max(float(y.max()),1e-8);f=MODELS[name];lo=[0,0,.001,1.01 if name=='vg_constrained' else .05];hi=[1,5,100,10]
    shapes=(1.25,2.5) if name=='vg_constrained' else (.7,2)
    sols=[least_squares(lambda p:f(x,p)-y/scale,[.05,.95,t,s],bounds=(lo,hi),max_nfev=150) for t in (.2,2) for s in shapes]
    sol=min((s for s in sols if s.success),key=lambda s:s.cost,default=None)
    if sol is None:raise RuntimeError('No converged optimization')
    p=sol.x.copy();p[:2]*=scale;return p
