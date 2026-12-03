"""Deterministic full-factorial parameter sweeps of existing project fields."""
import argparse, copy, itertools, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from .project import prepare, run

def configs(base, axes, limit=128):
    if not isinstance(axes,list) or not axes:raise ValueError('axes must be a nonempty list')
    paths=[]; values=[];count=1
    for a in axes:
        if set(a)!= {'path','values'} or not isinstance(a['path'],list) or not a['path'] or not isinstance(a['values'],list) or not a['values']:raise ValueError('invalid sweep axis')
        path=tuple(a['path'])
        if path[0] in ('name','schema','engine'):raise ValueError('cannot sweep identity')
        if any(not isinstance(k,str) and type(k) is not int for k in path):raise ValueError('invalid path segment')
        if any(path[:len(p)]==p or p[:len(path)]==path for p in paths):raise ValueError('duplicate or overlapping paths')
        paths.append(path);values.append(a['values']);count*=len(a['values'])
        if count>limit:raise ValueError('sweep exceeds case limit')
    for i,v in enumerate(itertools.product(*values)):
        c=copy.deepcopy(base);c['name']=f"{base['name']}_s{i:03d}";params={}
        for path,x in zip(paths,v):
            parent=c
            for k in path[:-1]:parent=parent[k]
            k=path[-1];old=parent[k]
            if type(old) not in (int,float) or type(x) not in (int,float):raise ValueError('sweep requires existing numeric scalar')
            parent[k]=x;params[json.dumps(path,separators=(',',':'))]=x
        prepare(c);yield c,params

def execute(args):
    c,params,out=args;d=Path(out)/c['name'];r=dict(case=c['name'],**params)
    try:
        s=run(c,d);m=pd.read_csv(d/'metrics.csv');r.update(status='complete',accepted=s['accepted'],rejected=s['rejected'],max_water_residual=s['max_water_residual'],max_heat_residual=s['max_heat_residual'])
        for k in ('Tmin_C','Tmax_C','water_change_m','mean_heave_mm','max_damage','broken_bonds','max_crack_damage'): 
            if k in m:r['final_'+k]=float(m[k].iloc[-1]);r['max_'+k]=float(m[k].max())
    except Exception as exc:r.update(status='failed',error=str(exc))
    return r

def sweep(base,axes,out,workers=1):
    if type(workers) is not int or workers<1:raise ValueError('workers must be positive')
    cases=list(configs(base,axes));out=Path(out);out.mkdir(parents=True,exist_ok=False)
    (out/'sweep.json').write_text(json.dumps(dict(base=base,axes=axes),indent=2,allow_nan=False),encoding='utf-8')
    args=[(c,p,str(out)) for c,p in cases]
    if workers==1:r=list(map(execute,args))
    else:
        with ProcessPoolExecutor(max_workers=min(workers,len(args))) as pool:r=list(pool.map(execute,args))
    pd.DataFrame(r).to_csv(out/'sweep_results.csv',index=False)
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project');p.add_argument('axes');p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
    r=sweep(json.loads(Path(a.project).read_text(encoding='utf-8')),json.loads(Path(a.axes).read_text(encoding='utf-8')),a.out,a.workers);print(f'{sum(x["status"]=="complete" for x in r)}/{len(r)} complete');raise SystemExit(any(x['status']!='complete' for x in r))
if __name__=='__main__':main()
