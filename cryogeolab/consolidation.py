"""Idealized Terzaghi 1D consolidation reference, not a calibrated thaw solver."""
import numpy as np

def average_degree(time_s,cv_m2_s,drainage_path_m):
    """Average degree of consolidation, instantaneous uniform excess pressure.
    Double drainage: path=H/2; single drainage: path=H. Constant cv.
    Short-time asymptote prevents truncation error at tiny time factors.
    """
    t=np.asarray(time_s,dtype=float)
    if not np.isfinite(cv_m2_s) or cv_m2_s<=0 or not np.isfinite(drainage_path_m) or drainage_path_m<=0 or not np.isfinite(t).all() or (t<0).any(): raise ValueError('invalid time, cv or drainage path')
    tv=t*cv_m2_s/drainage_path_m**2
    m=np.arange(100,dtype=float)+.5
    series=1-np.sum(2/(np.pi*m)**2*np.exp(-tv[...,None]*(np.pi*m)**2),axis=-1)
    return np.where(tv<.01,2*np.sqrt(tv/np.pi),series)
