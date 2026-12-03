import unittest
import numpy as np
import pandas as pd
from cryogeolab.observation_validation import lag_curve,fit_lag,field_validation,mri_validation

class TestObservation(unittest.TestCase):
    def test_constant(self):
        np.testing.assert_allclose(lag_curve(np.ones(10)*4,5,2,1),5)
    def test_recovery(self):
        x=np.sin(np.arange(24)*np.pi/6)*10;y=np.r_[2,lag_curve(x[1:],2,2,1)]
        err,tau,b=fit_lag(x,y);self.assertLess(err,.15);self.assertLess(abs(tau-2),.15);self.assertLess(abs(b-1),.15)
    def test_field_no_leakage(self):
        t=np.arange(36);x=np.cos(t*np.pi/6)*8;y=np.r_[1,lag_curve(x[1:],1,2,.5)]
        f=pd.DataFrame([dict(dataset='D',site='S',depth_m=d,variable='temperature',year=2000+i//12,month=i%12+1,value=v,accepted=True) for i in t for d,v in [(0.1,x[i]),(.5,y[i])]])
        s,p=field_validation(f);f.loc[(f.year==2002)&(f.depth_m==.5),'value']+=50;ss,pp=field_validation(f);np.testing.assert_array_equal(p.predicted_C,pp.predicted_C);self.assertEqual(len(s),4);self.assertEqual(len(p),48)
    def test_mri_no_leakage(self):
        f=pd.DataFrame([dict(time_min=t,elevation_mm=z,temperature_C=1-t/500,theta_pct=30*np.exp(-t/2000)+z/100) for t in np.arange(0,1701,5) for z in [0,20,40]])
        _,p=mri_validation(f);f.loc[(f.time_min>600)&(f.elevation_mm==20),'theta_pct']+=20;_,q=mri_validation(f);np.testing.assert_array_equal(p.predicted_pct,q.predicted_pct)
