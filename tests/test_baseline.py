import unittest
import numpy as np
from cryogeolab.models import MODELS, fit_model
from cryogeolab.run import norm, sha256, audit
from tempfile import TemporaryDirectory
from pathlib import Path
import zipfile

class BaselineTests(unittest.TestCase):
    def test_monotone(self):
        x=np.geomspace(.05,20,100)
        for name,f in MODELS.items():
            p=[.03,.3,.5,1.5] if name=='hill_residual' else [.03,.3,.5]
            self.assertTrue(np.all(np.diff(f(x,p))<=0),name)
    def test_power_exact(self):
        x=np.geomspace(.05,20,20);p=[.03,.1,.4]
        np.testing.assert_allclose(MODELS['power_residual'](x,fit_model('power_residual',x,MODELS['power_residual'](x,p))),MODELS['power_residual'](x,p),atol=1e-6)
    def test_exp_exact(self):
        x=np.geomspace(.05,20,20);p=[.03,.3,.6]
        np.testing.assert_allclose(MODELS['exponential_residual'](x,fit_model('exponential_residual',x,MODELS['exponential_residual'](x,p))),MODELS['exponential_residual'](x,p),atol=1e-6)
    def test_hill_exact(self):
        x=np.geomspace(.05,20,20);p=[.03,.3,.6,1.5]
        np.testing.assert_allclose(MODELS['hill_residual'](x,fit_model('hill_residual',x,MODELS['hill_residual'](x,p))),MODELS['hill_residual'](x,p),atol=1e-6)
    def test_invalid_temperature(self):
        with self.assertRaises(ValueError): fit_model('power_residual',[0,1],[.2,.1])
    def test_negative_water(self):
        with self.assertRaises(ValueError): fit_model('hill_residual',[.1,1],[-.2,.1])
    def test_id_normalization(self):
        self.assertEqual(norm('NESCL, 1977a'),norm('NESCL_1977a'))
        self.assertNotEqual(norm('2A-1-7'),norm('2A-1-8'))
    def test_hash_manifest(self):
        with TemporaryDirectory() as td:
            p=Path(td); raw=p/'raw'; raw.mkdir(); d=raw/'D001_test';d.mkdir();out=p/'out';out.mkdir();f=d/'a.txt';f.write_bytes(b'abc')
            self.assertEqual(sha256(f),'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
            with zipfile.ZipFile(d/'test.zip','w') as z:z.writestr('data.csv','x\n1\n')
            result=audit(raw,out);self.assertEqual(result['outer_files'],2);self.assertEqual(result['immediate_archive_members'],1)
if __name__=='__main__': unittest.main()
