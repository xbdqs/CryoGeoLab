"""Quasistatic small-displacement central-bond nonlocal fracture prototype.
Unit thickness; prescribed displacement, tensile irreversible bond deletion.
Discrete spring energy, not a calibrated continuum peridynamic fracture energy.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
import warnings
from scipy.sparse.linalg import MatrixRankWarning

class BondNetwork:
    def __init__(self,points,horizon,E=1e7,critical=.002,weights=None):
        self.x=np.asarray(points,float);self.horizon=float(horizon)
        if self.x.ndim!=2 or self.x.shape[1]!=2 or not np.isfinite(self.x).all() or horizon<=0 or E<=0 or critical<=0:raise ValueError('invalid network')
        pairs=cKDTree(self.x).query_pairs(horizon*(1+1e-12),output_type='ndarray');self.i,self.j=pairs.T
        d=self.x[self.j]-self.x[self.i];self.length=np.linalg.norm(d,axis=1)
        if np.any(self.length<=0):raise ValueError('duplicate points')
        self.n=d/self.length[:,None];m=len(self.i);N=len(self.x)
        # Normalize the intact affine x-extension energy to E/2 per unit area.
        # Other elastic constants are lattice-dependent, not independently fitted.
        if weights is None:weights=np.ones(m)
        self.weights=np.broadcast_to(np.asarray(weights,float),(m,)).copy()
        if np.any(self.weights<=0) or not np.isfinite(self.weights).all():raise ValueError('invalid weights')
        area=np.prod(np.ptp(self.x,axis=0));den=np.sum(self.weights*(self.length*self.n[:,0]**2)**2)
        if area<=0 or den<=0:raise ValueError('network must span two dimensions')
        self.k=E*area/den*self.weights
        self.critical=np.broadcast_to(np.asarray(critical,float),(m,)).copy();self.active=np.ones(m,bool)
        ids=np.column_stack([2*self.i,2*self.i+1,2*self.j,2*self.j+1]);v=np.column_stack([-self.n,self.n]);self.B=coo_matrix((v.ravel(),(np.repeat(np.arange(m),4),ids.ravel())),shape=(m,2*N)).tocsr()
        self.initial=self.active.copy()
    def notch(self,x0,zmax):
        a,b=self.x[self.i],self.x[self.j];cross=(a[:,0]-x0)*(b[:,0]-x0)<0
        frac=np.divide(x0-a[:,0],b[:,0]-a[:,0],out=np.zeros(len(a)),where=cross)
        self.active[cross & ((a[:,1]+frac*(b[:,1]-a[:,1]))<=zmax)]=False;self.initial=self.active.copy()
    def equilibrium(self,fixed,eigen=0.):
        k=self.k*self.active;e=np.broadcast_to(np.asarray(eigen,float),k.shape)*self.length
        K=self.B.T@diags(k)@self.B;f=self.B.T@(k*e);u=np.zeros(K.shape[0]);fix=np.array(sorted(fixed),int);u[fix]=[fixed[i] for i in fix];free=np.setdiff1d(np.arange(len(u)),fix)
        with warnings.catch_warnings():
            warnings.simplefilter('error',MatrixRankWarning)
            try:u[free]=spsolve(K[free][:,free],f[free]-K[free][:,fix]@u[fix])
            except MatrixRankWarning as exc:raise RuntimeError('disconnected or singular bond network') from exc
        if not np.isfinite(u).all():raise RuntimeError('nonfinite bond displacement')
        ext=self.B@u-e;force=self.B.T@(k*ext);energy=.5*np.sum(k*ext**2)
        return dict(u=u.reshape(-1,2),force=force,energy=float(energy),stretch=ext/self.length,free_residual=float(np.max(abs(force[free]),initial=0)))
    def advance(self,fixed,eigen=0.,max_break=1):
        # At fixed displacement break the most overstretched bond(s), re-equilibrate.
        # Energy reduction at each deletion includes elastic redistribution.
        if max_break<1:raise ValueError('max_break')
        saved=self.active.copy();released=0.;n=0;r=self.equilibrium(fixed,eigen);initial=r['energy']
        try:
            while True:
                ratio=r['stretch']/self.critical;bad=np.flatnonzero(self.active & (ratio>1+1e-10))
                if len(bad)==0:break
                ids=bad[np.argsort(-ratio[bad],kind='stable')[:max_break]];self.active[ids]=False
                nxt=self.equilibrium(fixed,eigen);drop=r['energy']-nxt['energy']
                if drop < -1e-10*max(1,r['energy']):raise RuntimeError('energy increased during deletion')
                released+=drop;n+=len(ids);r=nxt
        except Exception:
            self.active=saved;raise
        r.update(broken=n,released=released,pre_energy=initial,energy_identity=initial-r['energy']-released)
        return r
    def damage(self):
        total=np.bincount(np.r_[self.i,self.j],minlength=len(self.x));lost=np.bincount(np.r_[self.i[~self.active],self.j[~self.active]],minlength=len(self.x));return lost/np.maximum(total,1)
