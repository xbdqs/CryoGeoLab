"""Deterministic tie rule and lagged THM-to-bond / crack-to-mobility prototype."""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from .bondfracture2d import BondNetwork
from .damage2d import DamageTHM

class StableBondNetwork(BondNetwork):
    def equilibrium(self,fixed,eigen=0.):
        k=self.k*self.active;e=np.broadcast_to(np.asarray(eigen,float),k.shape)*self.length
        K=self.B.T@diags(k)@self.B;f=self.B.T@(k*e);u=np.zeros(K.shape[0]);fix=np.array(sorted(fixed),int);u[fix]=[fixed[i] for i in fix];free=np.setdiff1d(np.arange(len(u)),fix)
        if len(free):
            try:lu=splu(K[free][:,free].tocsc())
            except RuntimeError as exc:raise RuntimeError('singular bond network') from exc
            piv=abs(lu.U.diagonal())
            if piv.min()<=1e-12*piv.max():raise RuntimeError('near-singular bond network; unresolved mechanism')
            u[free]=lu.solve(f[free]-K[free][:,fix]@u[fix])
        if not np.isfinite(u).all():raise RuntimeError('nonfinite bond displacement')
        ext=self.B@u-e;force=self.B.T@(k*ext)
        return dict(u=u.reshape(-1,2),force=force,energy=float(.5*np.sum(k*ext**2)),stretch=ext/self.length,free_residual=float(np.max(abs(force[free]),initial=0)))
    def select(self,ratio):
        bad=np.flatnonzero(self.active & (ratio>1+1e-10))
        if not len(bad):return None
        # Stable lexicographic endpoint rule in a narrow dimensionless tie band.
        top=ratio[bad].max();ties=bad[ratio[bad]>=top-1e-8*max(1.,abs(top))]
        return int(ties[np.lexsort((self.j[ties],self.i[ties]))[0]])
    def advance(self,fixed,eigen=0.,max_break=1):
        if max_break!=1:raise ValueError('stable branch uses sequential deletion')
        saved=self.active.copy();r=self.equilibrium(fixed,eigen);initial=r['energy'];released=0.;n=0
        try:
            while True:
                j=self.select(r['stretch']/self.critical)
                if j is None:break
                self.active[j]=False;nxt=self.equilibrium(fixed,eigen);drop=r['energy']-nxt['energy']
                if drop < -1e-10*max(1.,r['energy']):raise RuntimeError('energy increased during deletion')
                released+=drop;n+=1;r=nxt
        except Exception:self.active=saved;raise
        r.update(broken=n,released=released,pre_energy=initial,energy_identity=initial-r['energy']-released);return r

def cells_to_nodes(a):
    a=np.asarray(a);v=np.zeros((a.shape[0]+1,a.shape[1]+1));n=np.zeros_like(v)
    for i in (0,1):
        for j in (0,1):v[i:i+a.shape[0],j:j+a.shape[1]]+=a;n[i:i+a.shape[0],j:j+a.shape[1]]+=1
    return v/n

def nodes_to_cells(a):return (a[:-1,:-1]+a[1:,:-1]+a[:-1,1:]+a[1:,1:])/4

class CrackTHM(DamageTHM):
    """Prescribed FEM boundary displacement and mapped isotropic free strain.
    Nonlocal interior equilibrium; crack damage changes next-step scalar mobility only.
    No crack traction feedback or fracture dissipation heat; candidate mapping.
    """
    def __init__(self,*args,bridge,**kwargs):
        if not isinstance(bridge,dict) or set(bridge)-{'horizon_cells','critical','mobility_gain','E','mobility_mode'}:raise ValueError('invalid fracture options')
        super().__init__(*args,**kwargs);g=self.g
        self.gain=float(bridge.get('mobility_gain',2.));critical=float(bridge.get('critical',.001));horizon=float(bridge.get('horizon_cells',2.1))*max(g.dx,g.dz);E=float(bridge.get('E',1e7))
        if not np.isfinite([self.gain,critical,horizon,E]).all() or self.gain<0 or critical<=0 or horizon<=0 or E<=0:raise ValueError('invalid fracture controls')
        self.mode=bridge.get('mobility_mode','scalar')
        if self.mode not in ('scalar','directional'):raise ValueError('invalid mobility_mode')
        self.net=StableBondNetwork(self.mech.nodes,horizon,E,critical);self.crack=np.zeros(g.shape);self.crack_x=self.crack.copy();self.crack_z=self.crack.copy();self.release=0.
        ids=self.mech.ids;self.boundary=np.unique(np.r_[ids[0],ids[-1],ids[:,0],ids[:,-1]])
    def initialize(self,h,T):
        self.net.active=self.net.initial.copy();self.crack.fill(0.);self.crack_x.fill(0.);self.crack_z.fill(0.);self.release=0.;return super().initialize(h,T)
    def crack_factors(self):
        if self.mode=='scalar':return (np.exp(self.gain*self.crack),)*2
        return np.exp(2*self.gain*self.crack_x),np.exp(2*self.gain*self.crack_z)
    def update_crack(self):
        # Broken bond axis is treated as a crack normal proxy. Tangential projection only;
        # no aperture or calibrated fracture permeability, no off-diagonal terms.
        self.crack=nodes_to_cells(self.net.damage().reshape(self.g.nz+1,self.g.nx+1))
        n=len(self.net.x);i,j=self.net.i,self.net.j;v=(self.net.x[j]-self.net.x[i])/self.net.length[:,None]
        degree=np.bincount(np.r_[i,j],minlength=n)
        for k,w in [('x',v[:,1]**2),('z',v[:,0]**2)]:
            weights=w*(self.net.initial & ~self.net.active)
            q=np.bincount(np.r_[i,j],weights=np.r_[weights,weights],minlength=n)/np.maximum(degree,1)
            setattr(self,'crack_'+k,nodes_to_cells(q.reshape(self.g.nz+1,self.g.nx+1)))
    def _properties(self):
        super()._properties();fx,fz=self.crack_factors();self.mx*=fx;self.mz*=fz
    def step(self,old,dt,water=None,heat=None,traction=(0.,0.),**kwargs):
        exposure=self.exposure.copy();compression=self._compression.copy();active=self.net.active.copy();crack=self.crack.copy();cx=self.crack_x.copy();cz=self.crack_z.copy();release=self.release
        try:
            trial,r,d=super().step(old,dt,water,heat,traction,**kwargs)
            nodal=cells_to_nodes(r['free_eigenstrain']).ravel();eigen=(nodal[self.net.i]+nodal[self.net.j])/2
            fixed={int(2*i+k):r['u'][i,k] for i in self.boundary for k in (0,1)}
            b=self.net.advance(fixed,eigen);self.update_crack();self.release+=b['released']
            d.update(crack_broken=b['broken'],crack_release_J_m=b['released'],crack_energy_identity=b['energy_identity'],crack_force_residual=b['free_residual'],crack_used_max=float(crack.max()),crack_next_max=float(self.crack.max()))
            return trial,r,d
        except Exception:
            self.exposure=exposure;self._compression=compression;self.net.active=active;self.crack=crack;self.crack_x=cx;self.crack_z=cz;self.release=release;self._properties();raise
