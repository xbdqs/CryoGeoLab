import unittest
import numpy as np
from cryogeolab.sfcc_models import MODELS,fit
from cryogeolab.sfcc_benchmark import split_mask,benchmark
from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
class SFCC020(unittest.TestCase):
    def test_monotone_nonnegative(self):
        x=np.geomspace(.001,50,200)
        for name,f in MODELS.items():
            p=[.03,.2,1.5] if name in ('power_residual','exponential_residual') else [.03,.2,.5,1.5]
            v=f(x,p);self.assertTrue(np.all(v>=0),name);self.assertTrue(np.all(np.diff(v)<=1e-12),name)
    def test_new_models_recover_curve(self):
        x=np.geomspace(.05,20,30)
        for name in ('vg_constrained','brooks_corey','weibull','kosugi_lognormal'):
            f=MODELS[name];y=f(x,[.03,.3,.6,1.5]);np.testing.assert_allclose(f(x,fit(name,x,y)),y,atol=1e-5,err_msg=name)
    def test_splits(self):
        for n in (8,10,16):
            m=split_mask(n,'interior');self.assertFalse(m[0]);self.assertFalse(m[-1]);self.assertGreaterEqual(m.sum(),2)
            w=split_mask(n,'warm_tail');c=split_mask(n,'cold_tail');self.assertTrue(w[0]);self.assertFalse(w[-1]);self.assertTrue(c[-1]);self.assertFalse(c[0]);self.assertFalse((w&c).any())
    def test_invalid(self):
        for x,y in (([0]*5,[1]*5),([1]*5,[-1]*5),([1]*4,[1]*4)):
            with self.assertRaises(ValueError):fit('vg_constrained',x,y)
    def test_benchmark_prediction_count(self):
        with TemporaryDirectory() as t:
            x=np.geomspace(.05,20,12);b=pd.DataFrame(dict(curve_id=1,source_author_year='example',phase='freezing',x=x,y=MODELS['hill_residual'](x,[.03,.2,.5,1.5])))
            out=Path(t);benchmark(b,out,'test',workers=1);r=pd.read_csv(out/'test_fits.csv');p=pd.read_csv(out/'test_predictions.csv');self.assertEqual(len(r),7);self.assertEqual(len(p),r.loc[r.status=='ok','n_test'].sum())
if __name__=='__main__':unittest.main()
