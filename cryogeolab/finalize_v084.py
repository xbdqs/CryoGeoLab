"""Compare replay checkpoints, including against bundled development baseline."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd

def compare(base,test,comparison):
    try: a=pd.read_csv(base);b=pd.read_csv(test)
    except pd.errors.EmptyDataError: return []
    if a.empty or b.empty:return []
    keys=['time_s','depth_m'];j=a.merge(b,on=keys,suffixes=('_ref','_test'),validate='one_to_one');rows=[]
    for time,x in j.groupby('time_s'):
        row=dict(comparison=comparison,time_s=time,matched_cells=len(x))
        for v in ('w','T','liquid','ice','h'):
            d=x[v+'_test']-x[v+'_ref'];row[v+'_max_abs']=float(abs(d).max());row[v+'_rmse']=float(np.sqrt(np.mean(d*d)))
        rows.append(row)
    return rows

def main(out,reference):
    out=Path(out);reference=Path(reference);rows=[]
    for tag in ('fixed','perturbed'):
        status=json.loads((out/f'{tag}_status.json').read_text());base=reference/'adaptive_profiles.csv';test=out/f'{tag}_profiles.csv'
        if test.stat().st_size>1:rows+=compare(base,test,tag+'_vs_reference_adaptive')
        if status['status']!='ok':print(tag,'failed after',status['elapsed_s'],'s:',status['message'])
    if (out/'fixed_profiles.csv').stat().st_size>1 and (out/'perturbed_profiles.csv').stat().st_size>1:rows+=compare(out/'fixed_profiles.csv',out/'perturbed_profiles.csv','perturbed_vs_fixed')
    pd.DataFrame(rows,columns=['comparison','time_s','matched_cells']+[v+'_'+k for v in ('w','T','liquid','ice','h') for k in ('max_abs','rmse')]).to_csv(out/'replay_comparison.csv',index=False)
    p=out/'summary_v084.json';s=json.loads(p.read_text());s['replay']={tag:json.loads((out/f'{tag}_status.json').read_text()) for tag in ('fixed','perturbed')};s['reference_schedule_steps']=len(pd.read_csv(reference/'schedule_320.csv'));p.write_text(json.dumps(s,indent=2));print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--reference',required=True);v=a.parse_args();main(v.out,v.reference)
