"""Controlled alternative advection datum sensitivity; not a parameter fit.
PM2 here follows the selected flux datum, and PM3 remains Kelvin sensible heat.
"""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
from .interfrost2d_benchmark import run

def execute(a):return run(*a)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--th3',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    cases=[('TH2',g,36,12,300,h,0.) for g,h in [(0.,48),(.03,36),(.09,24),(.15,24)]]
    if a.th3: cases=[('TH3',.03,24,24,300,48,0.),('TH3',.06,24,24,300,72,0.),('TH3',.06,24,24,300,72,273.15)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        allrows=[];allled=[];allprof=[];allscores=[]
        for rows,ledger,prof,score in pool.map(execute,cases):
            allrows+=rows;allled+=ledger;allprof+=prof;allscores.append(score)
            for name,data in [('combined_metrics',allrows),('combined_ledger',allled),('combined_profiles',allprof),('combined_scores',allscores)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    d=pd.DataFrame(allled);s=pd.DataFrame(allscores);result=dict(cases=len(s),completed=int(s.completed.sum()),accepted_steps=len(d),rejected_steps=int(s.rejected.sum()),max_water_residual_m3=float(d.water_residual_m3.abs().max()),max_heat_residual_J=float(d.heat_residual_J.abs().max()),max_normalized_residual=float(d.max_residual.max()))
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':main()
