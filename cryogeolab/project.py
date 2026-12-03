"""RC1 declarative research runner. SI units, rectangular domains, explicit model scope."""
import argparse, hashlib, json, re, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
from .heat1d import HeatColumn, PhaseLaw
from .heat2d import Grid2D, Heat2D, EnthalpyField, Boundary, SIDES
from .hydrothermal2d import Hydrothermal2D, WaterBoundary
from .pressure1d import PressureSoil, PressureColumn, Boundary as Boundary1D
from .damage2d import DamageTHM, DamageLaw
from .thm2d import THMParameters
from .fracture_bridge import CrackTHM
from . import __version__
from .geometry import polygon_mask

ENGINES=('heat1d','pressure1d','heat2d','hydrothermal2d','damage_thm2d')
FIELDS=('kx','kz','capacity','latent','solidus','liquidus','E','nu','mx','mz')
DEFAULT=dict(kx=1.5,kz=1.5,capacity=2e6,latent=0.,solidus=-1.,liquidus=0.,E=15e6,nu=.3,mx=1.,mz=1.)
def strict(d, allowed, label):
    if not isinstance(d,dict) or set(d)-set(allowed):raise ValueError(f'{label}: unknown keys or invalid object: {set(d)-set(allowed) if isinstance(d,dict) else d}')
def number(x,label,positive=False):
    if isinstance(x,bool) or not isinstance(x,(int,float)) or not np.isfinite(x) or (positive and x<=0):raise ValueError(f'invalid {label}')
    return float(x)
def integer(x,label):
    if type(x) is not int or x<2:raise ValueError(f'invalid {label}')
    return x

def materials(c,g):
    db=c.get('materials',{'default':{}});base=c.get('background','default')
    if not isinstance(db,dict) or base not in db:raise ValueError('background material missing')
    for name,m in db.items():
        strict(m,(*FIELDS,'provenance'),'material '+name)
        if 'provenance' in m and not isinstance(m['provenance'],str):raise ValueError('provenance must be string')
        for k,v in m.items():
            if k!='provenance':number(v,k)
        a=DEFAULT|{k:v for k,v in m.items() if k!='provenance'}
        if min(a['kx'],a['kz'],a['capacity'],a['E'])<=0 or min(a['latent'],a['mx'],a['mz'])<0 or not -1<a['nu']<.5 or a['solidus']>=a['liquidus']:raise ValueError('invalid material '+name)
    labels=np.full(g.shape,base,dtype=object);x,z=g.mesh
    for zone in c.get('zones',[]):
        strict(zone,('material','rectangle','polygon'),'zone');mat=zone['material']
        if mat not in db or ('rectangle' in zone)==('polygon' in zone):raise ValueError('zone needs one rectangle or polygon and a known material')
        if 'polygon' in zone:
            mask,_=polygon_mask(x,z,zone['polygon'],g.width,g.height)
        else:
            r=zone['rectangle']
            if len(r)!=4:raise ValueError('invalid rectangle')
            x0,x1,z0,z1=[number(v,'rectangle') for v in r]
            if not (0<=x0<x1<=g.width and 0<=z0<z1<=g.height):raise ValueError('zone outside domain')
            mask=(x>=x0)&(x<x1)&(z>=z0)&(z<z1)
        labels[mask]=mat
    a={k:np.zeros(g.shape) for k in FIELDS}
    for name,m in db.items():
        for k in FIELDS:a[k][labels==name]=m.get(k,DEFAULT[k])
    return a,labels

def boundary_value(v,coords):
    if isinstance(v,dict):
        strict(v,('base','amplitude','center','width'),'Gaussian boundary');base=number(v['base'],'base');amp=number(v['amplitude'],'amplitude');center=number(v['center'],'center');width=number(v['width'],'width',True)
        return base+amp*np.exp(-((coords-center)/width)**2)
    return number(v,'boundary value')

def boundaries(stage,g):
    h={};w={}
    for side,b in stage.get('heat',{}).items():
        if side not in SIDES:raise ValueError('invalid heat side')
        strict(b,('kind','value'),'heat boundary');kind=b['kind']
        if kind not in ('temperature','flux'):raise ValueError('invalid heat kind')
        h[side]=Boundary(kind,boundary_value(b['value'],g.x if side in ('top','bottom') else g.z))
    for side,b in stage.get('water',{}).items():
        if side not in SIDES:raise ValueError('invalid water side')
        strict(b,('kind','value','temperature'),'water boundary');kind=b['kind']
        if kind not in ('head','flux'):raise ValueError('invalid water kind')
        coords=g.x if side in ('top','bottom') else g.z
        w[side]=WaterBoundary(kind,boundary_value(b['value'],coords),boundary_value(b['temperature'],coords) if 'temperature' in b else None)
    return h,w

def prepare(c):
    strict(c,('schema','name','engine','grid','materials','background','zones','soil','initial','stages','dt_s','min_dt_s','thm','damage','fracture'),'project')
    if c.get('schema')!=1 or c.get('engine') not in ENGINES or not re.fullmatch(r'[A-Za-z0-9_-]+',c.get('name','')):raise ValueError('invalid schema, engine or name')
    engine=c['engine'];one=engine.endswith('1d');grid=c['grid'];strict(grid,('width','height','nx','nz'),'grid')
    if one and ('width' in grid or 'nx' in grid or c.get('zones')):raise ValueError('1D uses height/nz and one homogeneous material')
    g=Grid2D(number(grid.get('width',1.),'width',True),number(grid['height'],'height',True),integer(grid.get('nx',2),'nx'),integer(grid['nz'],'nz'))
    a,labels=materials(c,g);dt=number(c['dt_s'],'dt',True);minimum=number(c.get('min_dt_s',dt/64),'min_dt',True)
    if minimum>dt:raise ValueError('min_dt > dt')
    strict(c['initial'],('T_C','head_m','head_gradient_z'),'initial');T=number(c['initial']['T_C'],'T');h=number(c['initial'].get('head_m',-1.),'head');grad=number(c['initial'].get('head_gradient_z',0.),'head gradient')
    if not c.get('stages'):raise ValueError('empty schedule')
    stages=[];last=0.
    for s in c['stages']:
        strict(s,('until_s','heat','water','load_Pa'),'stage');end=number(s['until_s'],'until',True)
        if end<=last:raise ValueError('stage times must increase')
        hb,wb=boundaries(s,g);load=number(s.get('load_Pa',0.),'load')
        if one and (set(hb)|set(wb))-{'top','bottom'}:raise ValueError('1D top/bottom only')
        if one and any(np.ndim(b.value) or (hasattr(b,'temperature') and b.temperature is not None and np.ndim(b.temperature)) for b in [*hb.values(),*wb.values()]):raise ValueError('1D scalar boundaries only')
        if engine.startswith('heat') and wb:raise ValueError('heat-only cannot use water boundary')
        if engine!='damage_thm2d' and load!=0:raise ValueError('load requires damage_thm2d')
        if one and any(b.kind!='temperature' and b.value!=0 for b in hb.values()):raise ValueError('1D nonzero heat flux unsupported')
        if engine=='pressure1d' and any(b.kind!='flux' for b in wb.values()):raise ValueError('pressure1d supports prescribed water flux only')
        stages.append((end,hb,wb,load));last=end
    if engine!='damage_thm2d' and any(k in c for k in ('thm','damage','fracture')):raise ValueError('THM/damage/fracture options require damage_thm2d')
    if engine.startswith('heat') and 'soil' in c:raise ValueError('soil parameters not used by heat-only engine')
    if not engine.startswith('heat') and np.ptp(a['capacity'])!=0:raise ValueError('TH/THM uses one global heat capacity; heterogeneous conductivity/mobility allowed')
    if not engine.startswith('heat') and any(np.any(a[k]!=DEFAULT[k]) for k in ('latent','solidus','liquidus')):raise ValueError('TH/THM phase law comes from PressureSoil, not thermal phase parameters')
    if one and engine=='pressure1d' and (np.any(a['mx']!=1) or np.any(a['mz']!=1)):raise ValueError('pressure1d material mobility multipliers unsupported; use soil.ks')
    if 'soil' in c and set(c['soil'])&{'capacity','conductivity'}:raise ValueError('set heat capacity and conductivity in materials')
    soil=PressureSoil(capacity=float(a['capacity'][0,0]),conductivity=float(a['kz'][0,0]),**c.get('soil',{})) if not engine.startswith('heat') else None
    if engine=='heat1d':solver=HeatColumn(g.height,g.nz,a['kz'][:,0],PhaseLaw(a['capacity'][0,0],a['latent'][0,0],a['solidus'][0,0],a['liquidus'][0,0]))
    elif engine=='pressure1d':solver=PressureColumn(g.height,g.nz,soil,scheme='harmonic')
    elif engine=='heat2d':solver=Heat2D(g,EnthalpyField(g,a['capacity'],a['latent'],a['solidus'],a['liquidus']),a['kx'],a['kz'])
    elif engine=='hydrothermal2d':solver=Hydrothermal2D(g,soil,kx_factor=a['mx'],kz_factor=a['mz'],thermal_x=a['kx'],thermal_z=a['kz'],kink_aware=True)
    else:
        kw=dict(nu=a['nu'],params=THMParameters(**c.get('thm',{})),law=DamageLaw(**c.get('damage',{})),kx_factor=a['mx'],kz_factor=a['mz'],thermal_x=a['kx'],thermal_z=a['kz'],kink_aware=True)
        solver=CrackTHM(g,soil,a['E'],**kw,bridge=c['fracture']) if 'fracture' in c else DamageTHM(g,soil,a['E'],**kw)
    return g,a,labels,solver,stages,dt,minimum,T,h,grad

def run(c,out):
    g,a,labels,s,stages,dt,minimum,T0,h0,grad=prepare(c);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    e=c['engine'];one=e.endswith('1d');thermal=e.startswith('heat');thm=e=='damage_thm2d';x,z=g.mesh
    if one:x=np.zeros(g.nz);z=g.z;labels=labels[:,0]
    T=np.full(z.shape,T0);h=h0+grad*z;V=g.dz if one else g.volume;st=s.initialize(h,T) if thm else None;r=s.elastic(st) if thm else None
    def storage():
        if thermal:return None,s.law.enthalpy(T)
        if thm:
            w,l,i,H=s.storage(st);return w,H
        w,l,i,hl,k,H=s.soil.pressure_state(h,T);return w,H
    W0,H0=storage();bw=be=now=0.;rejected=0;rows=[];fields=[];ledger=[];bonds=[]
    def save():
        w,H=storage();water=0. if thermal else float((w-W0).sum()*V);heat=float((H-H0).sum()*V)
        row=dict(time_s=now,Tmin_C=float(T.min()),Tmax_C=float(T.max()),heat_change_J=heat,heat_residual_J=heat-be,water_change_m=water,water_residual_m=water-bw,rejected=rejected)
        data=dict(x_m=x.ravel(),z_m=z.ravel(),material=labels.ravel(),T_C=T.ravel(),enthalpy_J_m3=H.ravel())
        if not thermal:data.update(head_m=h.ravel(),water=w.ravel())
        if thm:
            _,l,i,_=s.storage(st);d=s.law.damage(s.exposure);top=r['u'][s.mech.ids[-1],1];row.update(mean_heave_mm=float(top.mean()*1000),max_damage=float(d.max()),lens_kg_m=float(st.lens.sum()*V*1000),force_residual_N_m=r['free_residual']);data.update(liquid=l.ravel(),ice=i.ravel(),lens=st.lens.ravel(),damage=d.ravel(),sigma_z_Pa=r['stress'][...,1].ravel())
            if isinstance(s,CrackTHM):
                row.update(broken_bonds=int((~s.net.active).sum()),max_crack_damage=float(s.crack.max()),fracture_release_J_m=s.release,crack_factor_max=float(max(f.max() for f in s.crack_factors())));data.update(crack_damage=s.crack.ravel(),crack_x=s.crack_x.ravel(),crack_z=s.crack_z.ravel(),crack_factor_x=s.crack_factors()[0].ravel(),crack_factor_z=s.crack_factors()[1].ravel());
                for i,j,active in zip(s.net.i,s.net.j,s.net.active):bonds.append(dict(time_s=now,i=int(i),j=int(j),x1=s.net.x[i,0],z1=s.net.x[i,1],x2=s.net.x[j,0],z2=s.net.x[j,1],active=bool(active)))
        rows.append(row);fields.append(pd.DataFrame(dict(time_s=now,**data)))
    save()
    def advance(d,hb,wb,load):
        nonlocal T,h,st,r,bw,be,now,rejected
        compression=s._compression.copy() if thm else None
        try:
            if e=='heat1d':
                def temp(side):return hb[side].value if side in hb and hb[side].kind=='temperature' else None
                nt,de,qe,it=s.step(T,d,temp('bottom'),temp('top'));diag=dict(energy_change=de,heat_residual=de-qe,iterations=it);dw=0.
            elif e=='pressure1d':
                # Legacy pressure column coordinate increases downward; reverse bottom-up project fields.
                def b(side):
                    t=hb.get(side,Boundary());q=wb.get(side,WaterBoundary());return Boundary1D(t.value if t.kind=='temperature' else None,q.value*(1 if side=='top' else -1),q.temperature)
                nh,nt,diag=s.step(h[::-1],T[::-1],d,b('top'),b('bottom'));nh=nh[::-1];nt=nt[::-1];dw=diag['water_boundary_m'];qe=diag['energy_boundary_J_m2']
            elif e=='heat2d':nt,diag=s.step(T,d,hb);dw=0.;qe=sum(diag['heat_'+k] for k in SIDES)
            elif e=='hydrothermal2d':nh,nt,diag=s.step(h,T,d,wb,hb);dw=sum(diag['water_'+k] for k in SIDES);qe=sum(diag['heat_'+k] for k in SIDES)
            else:
                ns,nr,diag=s.step(st,d,wb,hb,traction=(0.,-load));nh,nt=ns.h,ns.T;dw=sum(diag['water_'+k] for k in SIDES);qe=sum(diag['heat_'+k] for k in SIDES)
        except RuntimeError:
            if thm:s._compression=compression
            rejected+=1
            if d/2<minimum:raise
            advance(d/2,hb,wb,load);advance(d/2,hb,wb,load);return
        T=nt
        if not thermal:h=nh
        if thm:st,r=ns,nr
        now+=d;bw+=dw;be+=qe;ledger.append(dict(time_s=now,dt_s=d,boundary_water=dw,boundary_heat=qe,**diag))
    try:
        for end,hb,wb,load in stages:
            while now<end-1e-9:advance(min(dt,end-now),hb,wb,load)
            save()
    except Exception as exc:
        (out/'failure.json').write_text(json.dumps({'last_accepted_time_s':now,'error':str(exc)},indent=2));save();raise
    finally:
        pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False);pd.concat(fields,ignore_index=True).to_csv(out/'fields.csv',index=False);pd.DataFrame(ledger).to_csv(out/'ledger.csv',index=False)
        if bonds:pd.DataFrame(bonds).to_csv(out/'bonds.csv',index=False)
        (out/'project.json').write_text(json.dumps(c,indent=2,sort_keys=True,allow_nan=False))
    m=pd.DataFrame(rows);summary=dict(name=c['name'],engine=e,accepted=len(ledger),rejected=rejected,final_time_s=now,max_water_residual=float(m.water_residual_m.abs().max()),max_heat_residual=float(m.heat_residual_J.abs().max()),budget_units='m water, J/m2' if one else 'm2 water, J/m (unit width)',config_sha256=hashlib.sha256(json.dumps(c,sort_keys=True,separators=(',',':')).encode()).hexdigest(),version=__version__,python=platform.python_version(),numpy=np.__version__)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));return summary

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for cmd in ('validate','run'):
        t=sub.add_parser(cmd);t.add_argument('project');
        if cmd=='run':t.add_argument('--out',required=True)
    a=p.parse_args();c=json.loads(Path(a.project).read_text());
    if a.action=='validate':prepare(c);print('valid:',c['name'],c['engine'])
    else:print(json.dumps(run(c,a.out),indent=2))
if __name__=='__main__':main()
