"""Small-strain Q4 plane strain elasticity, prescribed isotropic eigenstrain.
SI, unit out-of-plane width; z upward. No feedback, damage, or segregation.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from .heat2d import field

class Elastic2D:
    def __init__(self,grid,E,nu=.3):
        self.grid=grid; self.E=field(E,grid.shape,'E',positive=True).ravel();self.nu=field(nu,grid.shape,'nu').ravel()
        if np.any((self.nu<=-1)|(self.nu>=.5)): raise ValueError('invalid Poisson ratio')
        self.mu=self.E/(2*(1+self.nu));self.lam=self.E*self.nu/((1+self.nu)*(1-2*self.nu));self.bulk3=3*self.lam+2*self.mu
        g=grid; self.ids=np.arange((g.nx+1)*(g.nz+1)).reshape(g.nz+1,g.nx+1)
        self.nodes=np.column_stack([a.ravel() for a in np.meshgrid(np.linspace(0,g.width,g.nx+1),np.linspace(0,g.height,g.nz+1))]);i=self.ids
        self.conn=np.column_stack([a.ravel() for a in (i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1])]);self.dofs=np.stack((2*self.conn,2*self.conn+1),axis=-1).reshape(-1,8)
        n=len(self.E); D=np.zeros((n,3,3)); D[:,0,0]=D[:,1,1]=self.lam+2*self.mu;D[:,0,1]=D[:,1,0]=self.lam;D[:,2,2]=self.mu;self.D=D
        self.B=[];self.N=[];a=1/np.sqrt(3);sx=np.array([-1,1,1,-1]);sz=np.array([-1,-1,1,1]);self.weight=g.volume/4
        for x in (-a,a):
            for z in (-a,a):
                N=(1+sx*x)*(1+sz*z)/4;dx=sx*(1+sz*z)/(2*g.dx);dz=sz*(1+sx*x)/(2*g.dz)
                B=np.zeros((3,8));B[0,::2]=dx;B[1,1::2]=dz;B[2,::2]=dz;B[2,1::2]=dx;self.B.append(B);self.N.append(N)
        ke=sum(np.einsum('ai,eab,bj->eij',B,D,B)*self.weight for B in self.B)
        self.K=coo_matrix((ke.ravel(),(np.broadcast_to(self.dofs[:,:,None],ke.shape).ravel(),np.broadcast_to(self.dofs[:,None,:],ke.shape).ravel())),shape=(2*len(self.nodes),)*2).tocsr()
    def solve(self,eigenstrain=0.,fixed=None,top_traction=(0.,0.),body=(0.,0.)):
        g=self.grid;e=field(eigenstrain,g.shape,'eigenstrain').ravel();p=self.bulk3*e;f=np.zeros(self.K.shape[0]);local=np.zeros_like(self.dofs,dtype=float)
        body=np.broadcast_to(np.asarray(body,float),g.shape+(2,)).reshape(-1,2)
        for B,N in zip(self.B,self.N):
            local+=(p[:,None]*(B[0]+B[1])+np.einsum('i,ej->eij',N,body).reshape(-1,8))*self.weight
        np.add.at(f,self.dofs.ravel(),local.ravel())
        traction=np.broadcast_to(np.asarray(top_traction,float),(g.nx,2));ids=self.ids[-1]
        for k in (0,1):
            np.add.at(f,2*ids[:-1]+k,traction[:,k]*g.dx/2);np.add.at(f,2*ids[1:]+k,traction[:,k]*g.dx/2)
        if fixed is None: fixed={**{int(2*j+1):0. for j in self.ids[0]},int(2*self.ids[0,0]):0.}
        fix=np.array(sorted(fixed),int);u=np.zeros_like(f);u[fix]=[fixed[i] for i in fix];free=np.setdiff1d(np.arange(len(f)),fix)
        u[free]=spsolve(self.K[free][:,free],f[free]-self.K[free][:,fix]@u[fix]);res=self.K@u-f
        if not np.isfinite(u).all():raise RuntimeError('singular displacement solution')
        strains=np.stack([u[self.dofs]@B.T for B in self.B]);stress=np.einsum('eab,qeb->qea',self.D,strains);stress[:,:,:2]-=p[None,:,None];szz=self.lam[None,:]*(strains[:,:,0]+strains[:,:,1])-p
        # elastic energy, including constrained out-of-plane strain
        elastic=strains.copy();elastic[:,:,:2]-=e[None,:,None]
        energy=.5*self.weight*np.sum(stress*elastic)+.5*self.weight*np.sum(szz*(-e[None,:]))
        return dict(u=u.reshape(-1,2),strain=strains.mean(0).reshape(g.shape+(3,)),stress=stress.mean(0).reshape(g.shape+(3,)),stress_out=szz.mean(0).reshape(g.shape),reaction=res.reshape(-1,2),free_residual=float(np.max(abs(res[free]),initial=0)),force_balance=np.sum(res.reshape(-1,2)+f.reshape(-1,2),axis=0),energy_J_m=float(energy))
