import json,tempfile,unittest,copy
from pathlib import Path
import numpy as np
from cryogeolab.geometry import polygon_mask
from cryogeolab.project import prepare
from cryogeolab.sweep import configs,sweep
from cryogeolab.visualize import geometry_figure,field_figure
from cryogeolab.fracture_bridge import CrackTHM
from cryogeolab.heat2d import Grid2D
from cryogeolab.pressure1d import PressureSoil
EX=Path(__file__).resolve().parent.parent/'examples_rc2'
def load(n):return json.loads((EX/(n+'.json')).read_text())
class TestRC2(unittest.TestCase):
 def test_polygon_rectangle(self):
  g=Grid2D(1,1,10,10);x,z=g.mesh;m,a=polygon_mask(x,z,[[.2,.2],[.8,.2],[.8,.6],[.2,.6]],1,1);self.assertAlmostEqual(a,.24);self.assertEqual(m.sum(),24)
 def test_polygon_invalid(self):
  g=Grid2D(1,1,4,4)
  for v in [[[0,0],[1,1],[0,1],[1,0]],[[0,0],[.5,.5],[1,1]],[[0,0],[2,0],[1,1]]]:
   with self.assertRaises(ValueError):polygon_mask(*g.mesh,v,1,1)
 def test_polygon_reverse(self):
  g=Grid2D(1,1,10,10);v=[[0,0],[1,0],[1,1]];np.testing.assert_array_equal(polygon_mask(*g.mesh,v,1,1)[0],polygon_mask(*g.mesh,v[::-1],1,1)[0])
 def test_material(self):
  g,a,l,*_=prepare(load('inclined_layer_scalar'));self.assertGreater((l=='weak').sum(),0);self.assertTrue(np.all(a['mx'][l=='weak']==.1))
 def test_directional(self):
  s=CrackTHM(Grid2D(.12,.12,4,4),PressureSoil(),1e7,bridge={'mobility_mode':'directional'});s.initialize(-1,.5);v=s.net.x[s.net.j]-s.net.x[s.net.i];s.net.active[np.isclose(v[:,1],0)]=False;s.update_crack();np.testing.assert_allclose(s.crack_x,0);np.testing.assert_allclose(s.crack_z,s.crack);fx,fz=s.crack_factors();np.testing.assert_allclose(fx,1);self.assertGreater(fz.max(),1)
 def test_direction_partition(self):
  s=CrackTHM(Grid2D(.12,.12,4,4),PressureSoil(),1e7,bridge={'mobility_mode':'directional'});s.initialize(-1,.5);s.net.active[::3]=False;s.update_crack();np.testing.assert_allclose(s.crack_x+s.crack_z,s.crack,atol=1e-15)
 def test_sweep(self):
  b=load('inclined_layer_sweep');a=load('sweep_axes');c=list(configs(b,a));self.assertEqual(len(c),6);self.assertEqual(b['soil']['ks'],2e-6);self.assertEqual(c[-1][0]['soil']['ks'],4e-6)
 def test_sweep_invalid(self):
  b=load('inclined_layer_sweep');a=load('sweep_axes');
  with self.assertRaises(ValueError):list(configs(b,a+a))
 def test_sweep_run_and_figures(self):
  b=load('inclined_layer_sweep');b['stages']=b['stages'][:1];b['stages'][0]['until_s']=120
  with tempfile.TemporaryDirectory() as tmp:
   d=Path(tmp)/'s';r=sweep(b,[{'path':['soil','ks'],'values':[1e-6,2e-6]}],d);self.assertTrue(all(x['status']=='complete' for x in r));geometry_figure(b).savefig(Path(tmp)/'g.png');field_figure(d/r[0]['case']/'fields.csv','T_C').savefig(Path(tmp)/'f.png');self.assertTrue((Path(tmp)/'f.png').stat().st_size>0)
   with self.assertRaises(FileExistsError):sweep(b,[{'path':['soil','ks'],'values':[1e-6]}],d)
