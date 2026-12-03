import unittest
import numpy as np
import pandas as pd
from cryogeolab.field_benchmark import harmonic,wave_metrics,daily_month,analyze_pairs,ANGLE,OMEGA

class FieldTests(unittest.TestCase):
    def test_harmonic(self):
        m,z,r=harmonic(3+5*np.cos(ANGLE-.4))
        self.assertAlmostEqual(m,3); self.assertAlmostEqual(abs(z),5); self.assertAlmostEqual(np.angle(z),.4); self.assertAlmostEqual(r,1)
    def test_wave_recovery(self):
        alpha=1e-6; dz=.5; x=dz*np.sqrt(OMEGA/(2*alpha)); r=np.exp(-x+1j*x)
        _,_,a,p=wave_metrics(5,5*r,dz); self.assertAlmostEqual(a,alpha,places=13); self.assertAlmostEqual(p,alpha,places=13)
    def test_nonphysical(self):
        _,_,a,p=wave_metrics(5,6*np.exp(-.2j),.5); self.assertTrue(np.isnan(a)); self.assertTrue(np.isnan(p))
    def test_incomplete_month(self):
        a=daily_month(pd.Series(np.ones(10),index=pd.date_range('2020-01-01',periods=10)),'D','S',.5); self.assertFalse(a.accepted.iloc[0]); self.assertEqual(a.valid_days.iloc[0],10)
    def test_duplicate_daily(self):
        d=pd.date_range('2020-01-01',periods=31); a=daily_month(pd.Series(np.ones(32),index=d.append(d[:1])),'D','S',.5); self.assertEqual(a.valid_days.iloc[0],31); self.assertTrue(a.accepted.iloc[0])
    def test_forward_and_missing(self):
        rows=[]
        for year in range(2000,2004):
            z=5+year-2000
            for depth,v in [(0,2+z*np.cos(ANGLE)),(.5,3+z*.8*np.cos(ANGLE-.2))]:
                for i,val in enumerate(v): rows.append(dict(dataset='D',site='S',depth_m=depth,year=year,month=i+1,value=val,variable='temperature',accepted=True))
        a=pd.DataFrame(rows); h,p,s=analyze_pairs(a); self.assertEqual(len(h),8); self.assertEqual(len(p),4); self.assertEqual(len(s),6)
        self.assertEqual(s.year.min(),2002); self.assertLess(s[s.model=='harmonic_transfer'].rmse_C.max(),1e-12)
        a.loc[(a.year==2003)&(a.depth_m==.5)&(a.month==1),'accepted']=False
        self.assertEqual(len(analyze_pairs(a)[2]),3)
    def test_no_test_target_leakage(self):
        rows=[]
        for year in range(2000,2003):
            for depth,v in [(0,2+5*np.cos(ANGLE)),(.5,3+4*np.cos(ANGLE-.2)+(10 if year==2002 else 0))]:
                for i,val in enumerate(v): rows.append(dict(dataset='D',site='S',depth_m=depth,year=year,month=i+1,value=val,variable='temperature',accepted=True))
        _,_,s=analyze_pairs(pd.DataFrame(rows)); self.assertAlmostEqual(s[s.model=='harmonic_transfer'].rmse_C.iloc[0],10)
