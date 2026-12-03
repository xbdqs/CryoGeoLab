"""Cell-centred conservative 2-D heat/enthalpy FV; SI, unit out-of-plane depth.
Coordinates x right, z upward. Fixed geometry and water inventory, no advection.
Face flux is heat rate (W per m out-of-plane); source is W/m3.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

SIDES = ('left', 'right', 'bottom', 'top')


def field(value, shape, name, positive=False, nonnegative=False):
    a = np.broadcast_to(np.asarray(value, dtype=float), shape).copy()
    if not np.isfinite(a).all() or (positive and np.any(a <= 0)) or (nonnegative and np.any(a < 0)):
        raise ValueError(f'invalid {name}')
    return a


@dataclass(frozen=True)
class Grid2D:
    width: float
    height: float
    nx: int
    nz: int

    def __post_init__(self):
        if not np.isfinite([self.width, self.height]).all() or min(self.width, self.height) <= 0:
            raise ValueError('invalid lengths')
        if not all(isinstance(n, (int, np.integer)) and n >= 2 for n in (self.nx, self.nz)):
            raise ValueError('grid requires at least two cells per axis')

    @property
    def shape(self): return (self.nz, self.nx)
    @property
    def dx(self): return self.width / self.nx
    @property
    def dz(self): return self.height / self.nz
    @property
    def volume(self): return self.dx * self.dz
    @property
    def x(self): return (np.arange(self.nx) + .5)*self.dx
    @property
    def z(self): return (np.arange(self.nz) + .5)*self.dz
    @property
    def mesh(self): return np.meshgrid(self.x, self.z)


@dataclass(frozen=True)
class Boundary:
    """temperature (deg C) or flux (W/m2, positive inward); arrays along side."""
    kind: str = 'flux'
    value: object = 0.


class EnthalpyField:
    """C*T+L*f(T), smoothstep liquid fraction. C and L can vary by cell."""
    def __init__(self, grid, capacity=2e6, latent=0., solidus=-1., liquidus=0.):
        self.capacity = field(capacity, grid.shape, 'capacity', positive=True)
        self.latent = field(latent, grid.shape, 'latent', nonnegative=True)
        self.solidus = field(solidus, grid.shape, 'solidus')
        self.liquidus = field(liquidus, grid.shape, 'liquidus')
        if np.any(self.liquidus <= self.solidus): raise ValueError('invalid phase interval')
        self.span = self.liquidus-self.solidus

    def fraction(self, t):
        u = np.clip((t-self.solidus)/self.span, 0., 1.)
        return u*u*(3.-2.*u)

    def enthalpy(self, t): return self.capacity*t+self.latent*self.fraction(t)
    def apparent_capacity(self, t):
        u = np.clip((t-self.solidus)/self.span, 0., 1.)
        return self.capacity+self.latent*6.*u*(1.-u)/self.span


class Heat2D:
    """Backward Euler on a sparse graph Laplacian; harmonic face conductance.
    Diagonal conductivity tensor aligned to the mesh. All internal face rates
    cancel in the domain budget. Nonlinear storage uses exact H(T) increments.
    """
    def __init__(self, grid, law, kx, kz=None):
        self.grid, self.law = grid, law
        g = grid
        self.kx = field(kx, g.shape, 'kx', positive=True)
        self.kz = field(kx if kz is None else kz, g.shape, 'kz', positive=True)
        self.gx = (2./(1./self.kx[:,:-1]+1./self.kx[:,1:]))*g.dz/g.dx
        self.gz = (2./(1./self.kz[:-1,:]+1./self.kz[1:,:]))*g.dx/g.dz
        ids = np.arange(g.nx*g.nz).reshape(g.shape)
        i = np.r_[ids[:,:-1].ravel(), ids[:-1,:].ravel()]
        j = np.r_[ids[:,1:].ravel(), ids[1:,:].ravel()]
        w = np.r_[self.gx.ravel(), self.gz.ravel()]
        self.A = coo_matrix((np.r_[w,w,-w,-w], (np.r_[i,j,i,j],np.r_[i,j,j,i])), shape=(ids.size,ids.size)).tocsr()
        self.indices = dict(left=ids[:,0],right=ids[:,-1],bottom=ids[0,:],top=ids[-1,:])
        self.gb = dict(left=2*self.kx[:,0]*g.dz/g.dx,right=2*self.kx[:,-1]*g.dz/g.dx,
                       bottom=2*self.kz[0,:]*g.dx/g.dz,top=2*self.kz[-1,:]*g.dx/g.dz)
        self.areas = dict(left=g.dz,right=g.dz,bottom=g.dx,top=g.dx)

    def _boundary(self, boundaries):
        if set(boundaries)-set(SIDES): raise ValueError('unknown boundary side')
        d = np.zeros(self.A.shape[0]); b = d.copy(); compiled = {}
        for side in SIDES:
            bc = boundaries.get(side, Boundary())
            idx = self.indices[side]
            val = field(bc.value, idx.shape, side)
            if bc.kind == 'temperature':
                conduct = self.gb[side]
                d[idx] += conduct; b[idx] += conduct*val
            elif bc.kind == 'flux': b[idx] += val*self.areas[side]
            else: raise ValueError('boundary kind must be temperature or flux')
            compiled[side] = (bc.kind, val)
        return self.A+diags(d), b, compiled

    def face_rates(self, t, boundaries):
        """Internal rates positive +x/+z; boundary rates positive into domain."""
        t = field(t,self.grid.shape,'temperature')
        _,_,bc = self._boundary(boundaries)
        r = {s: self.gb[s]*(val-t.ravel()[self.indices[s]]) if typ=='temperature' else val*self.areas[s]
             for s,(typ,val) in bc.items()}
        return self.gx*(t[:,:-1]-t[:,1:]), self.gz*(t[:-1,:]-t[1:,:]), r

    def step(self, old, dt, boundaries, source=0., rtol=1e-11, atol=1e-5, maxiter=80):
        g = self.grid
        old = np.asarray(old,float)
        if old.shape != g.shape or not np.isfinite(old).all() or not np.isfinite(dt) or dt<=0:
            raise ValueError('invalid state/time step')
        if not np.isfinite([rtol,atol]).all() or min(rtol,atol)<0 or maxiter<1: raise ValueError('invalid solver controls')
        src = field(source,g.shape,'source')
        A,b,bc = self._boundary(boundaries)
        fac = dt/g.volume
        h0 = self.law.enthalpy(old)
        t = old.copy()
        def residual(t):
            return (self.law.enthalpy(t)-h0).ravel()+fac*(A@t.ravel()-b)-dt*src.ravel()
        r = residual(t)
        tol = atol+rtol*max(1.,np.max(np.abs(h0)),np.max(np.abs(r)))
        for it in range(maxiter+1):
            norm = float(np.max(np.abs(r)))
            if norm <= tol:
                # Recompute face ledger from temperatures, not algebraic residual.
                rates = {s: float(np.sum(self.gb[s]*(val-t.ravel()[self.indices[s]]) if typ=='temperature' else val*self.areas[s])) for s,(typ,val) in bc.items()}
                de = float(np.sum(self.law.enthalpy(t)-h0)*g.volume)
                heat = {s:dt*q for s,q in rates.items()}
                source_heat = float(dt*src.sum()*g.volume)
                return t, dict(energy_change=de,source_heat=source_heat,**{f'heat_{s}':v for s,v in heat.items()},
                               residual=de-sum(heat.values())-source_heat, max_cell_residual=norm, iterations=it)
            if it==maxiter: break
            jac = diags(self.law.apparent_capacity(t).ravel())+fac*A
            delta = spsolve(jac,-r).reshape(g.shape)
            for k in range(32):
                cand = t+delta*2.**(-k)
                rc = residual(cand)
                if np.isfinite(rc).all() and np.max(np.abs(rc))<norm:
                    t,r = cand,rc; break
            else: raise RuntimeError('2D heat Newton line search failed')
        raise RuntimeError('2D heat Newton iteration limit reached')
