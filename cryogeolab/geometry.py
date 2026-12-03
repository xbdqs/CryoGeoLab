"""Polygon material regions on the existing rectangular cell-centred mesh.
This is material rasterisation, not a cut-cell/free-surface solver.
"""
import numpy as np

def polygon_mask(x,z,vertices,width,height):
    v=np.asarray(vertices,dtype=float)
    if v.ndim!=2 or v.shape[1]!=2 or len(v)<3 or not np.isfinite(v).all():raise ValueError('polygon requires at least three finite coordinate pairs')
    if np.array_equal(v[0],v[-1]):v=v[:-1]
    if len(v)<3 or len(np.unique(v,axis=0))!=len(v):raise ValueError('polygon repeated vertex')
    if np.any(v<0) or np.any(v[:,0]>width) or np.any(v[:,1]>height):raise ValueError('polygon outside domain')
    eps=1e-12*max(width,height)**2
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    def on(a,b,c):return abs(cross(a,b,c))<=eps and np.all(c>=np.minimum(a,b)-1e-12*max(width,height)) and np.all(c<=np.maximum(a,b)+1e-12*max(width,height))
    for i in range(len(v)):
        a,b=v[i],v[(i+1)%len(v)]
        for j in range(i+1,len(v)):
            if j==i+1 or (i==0 and j==len(v)-1):continue
            c,d=v[j],v[(j+1)%len(v)]
            if (cross(a,b,c)*cross(a,b,d)<0 and cross(c,d,a)*cross(c,d,b)<0) or any((on(a,b,c),on(a,b,d),on(c,d,a),on(c,d,b))):raise ValueError('polygon self-intersection')
    area=abs(np.dot(v[:,0],np.roll(v[:,1],-1))-np.dot(v[:,1],np.roll(v[:,0],-1)))/2
    if area<=eps:raise ValueError('degenerate polygon')
    inside=np.zeros(x.shape,bool);edge=inside.copy()
    for a,b in zip(v,np.roll(v,-1,axis=0)):
        dx,dz=b-a;cr=dx*(z-a[1])-dz*(x-a[0]);edge|=(abs(cr)<=eps)&(x>=min(a[0],b[0]))&(x<=max(a[0],b[0]))&(z>=min(a[1],b[1]))&(z<=max(a[1],b[1]))
        if dz!=0:inside^=((a[1]>z)!=(b[1]>z))&(x<a[0]+(z-a[1])*dx/dz)
    return inside|edge, float(area)
