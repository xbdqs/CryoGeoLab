"""Empirical monotone SFCC baselines, x = absolute subzero temperature (deg C).
These are descriptive models on an observed subzero interval, not calibrated phase-change laws.
"""
import numpy as np
from scipy.optimize import least_squares

MODELS = {
    'power_residual': lambda x,p: p[0]+p[1]*x**(-p[2]),
    'exponential_residual': lambda x,p: p[0]+p[1]*np.exp(-p[2]*x),
    'hill_residual': lambda x,p: p[0]+p[1]/(1+(x/p[2])**p[3]),
}

def fit_model(name,x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if np.any(x<=0) or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y<0):
        raise ValueError('Expected finite positive undercooling and nonnegative water content')
    scale=max(float(y.max()),1e-8)
    yy=y/scale
    f=MODELS[name]
    if name=='hill_residual':
        lo=[0,0,.001,.05]; hi=[1,5,100,10]; starts=[[.05,.95,v,p] for v in (.2,2) for p in (.7,2)]
    else:
        lo=[0,0,.001]; hi=[1,10,10]; starts=[[.05,.95,k] for k in (.1,1)]
    fits=[least_squares(lambda p:f(x,p)-yy,s,bounds=(lo,hi),max_nfev=500) for s in starts]
    sol=min((s for s in fits if s.success),key=lambda s:s.cost,default=None)
    if sol is None: raise RuntimeError('Optimization did not converge')
    p=sol.x.copy();p[:2]*=scale
    return p
