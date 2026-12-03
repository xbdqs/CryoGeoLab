"""Independent time refinement and remaining conservative TH3 gradients."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from .conservative_benchmark import run
CASES=[('TH3',.03,24,24,300,24,'conservative'),('TH3',.09,24,24,300,24,'conservative'),('TH3',.15,24,24,300,24,'conservative'),('TH2',.09,54,18,300,18,'conservative'),('TH3',.06,48,48,300,48,'conservative')]
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--quick',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 cases=CASES if not a.quick else [('TH3',.09,8,8,300,1,'conservative')]
 with ProcessPoolExecutor(max_workers=a.workers) as ex:
  from concurrent.futures import as_completed
  futures={ex.submit(run,c):i for i,c in enumerate(cases)}; results={}
  for f in as_completed(futures):
   results[futures[f]]=f.result()
   for j,n in enumerate(('metrics','ledger','profiles','scores')):
    rows=[]
    for k in sorted(results): rows.extend(results[k][j] if j!=3 else [results[k][j]])
    pd.DataFrame(rows).to_csv(out/(n+'.csv'),index=False)
 s=pd.read_csv(out/'scores.csv');l=pd.read_csv(out/'ledger.csv');(out/'summary.json').write_text(json.dumps(dict(cases=len(s),complete=int(s.completed.sum()),steps=len(l),rejected=int(s.rejected.sum()),max_water=float(l.water_residual_m3.abs().max()),max_heat=float(l.heat_residual_J.abs().max())),indent=2))
if __name__=='__main__':main()
