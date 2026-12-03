import unittest
import numpy as np
import pandas as pd
from cryogeolab.settlement_benchmark import fit_stage,MODELS,stage_predictions,transfer_fold,design,FEATURES,hydro
from cryogeolab.consolidation import average_degree

class TestSettlement(unittest.TestCase):
    def test_exact_log(self):
        p=np.array([1,5,25,50]);y=20+3*np.log(p/50);a,b=fit_stage('log',p,y);np.testing.assert_allclose([a,b],[20,3])
    def test_monotone(self):
        a,b=fit_stage('linear',[1,2,3],[3,2,1]);self.assertEqual(b,0)
    def test_constant_pressure(self):
        with self.assertRaises(ValueError):fit_stage('log',[1,1],[2,3])
    def test_stage_holdout(self):
        p=[1,5,20];d=pd.DataFrame(dict(test_id='A',source_id='B',prim_source='C',sigma_v=p,strain=20+3*np.log(np.array(p)/50),direct_origin=True));r=stage_predictions(d);self.assertEqual(len(r),12);self.assertTrue(np.allclose(r[r.model=='log'].error_pp,0))
    def test_training_preprocessing(self):
        a=pd.DataFrame(dict(sigma_v=[1,10,20],soil_group=['Peat']*3,**{f:[1.,2.,np.nan] for f in FEATURES}));b=a.copy();b.loc[0,FEATURES[0]]=10000;X,Z=design(a,b,'index_properties');X2,_=design(a,a,'index_properties');np.testing.assert_allclose(X,X2);self.assertTrue(np.isfinite(Z).all())
    def test_monotone_transfer(self):
        tr=pd.DataFrame(dict(test_id=['A','A','B','B'],sigma_v=[5,50,5,50],strain=[10,20,15,25]));te=pd.DataFrame(dict(sigma_v=[1,10,100]));p=transfer_fold(tr,te,'pressure_only');self.assertTrue((np.diff(p)>=0).all())
    def test_specimen_weighting(self):
        tr=pd.DataFrame(dict(test_id=['A','A','A','B'],strain=[0,0,0,10]));self.assertAlmostEqual(transfer_fold(tr,pd.DataFrame({'sigma_v':[10]}),'mean')[0],5)
    def test_consolidation(self):
        u=average_degree([0,1,1000,1e7],1e-6,.1);self.assertEqual(u[0],0);self.assertTrue((np.diff(u)>=0).all());self.assertAlmostEqual(u[-1],1)
    def test_consolidation_similarity(self):
        np.testing.assert_allclose(average_degree([10,100],1e-5,.1),average_degree([40,400],1e-5,.2))
    def test_consolidation_invalid(self):
        with self.assertRaises(ValueError):average_degree([-1],1e-6,.1)
