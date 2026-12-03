import unittest,tempfile,json,copy
from pathlib import Path
import numpy as np
from cryogeolab.project import prepare,run
from cryogeolab.fracture_bridge import StableBondNetwork,cells_to_nodes,nodes_to_cells,CrackTHM
from cryogeolab.heat2d import Grid2D
from cryogeolab.pressure1d import PressureSoil
EX=Path(__file__).resolve().parent.parent/'examples'
def load(name):return json.loads((EX/(name+'.json')).read_text())
class TestProject(unittest.TestCase):
 def test_all_examples(self):
  for p in EX.glob('*.json'):prepare(json.loads(p.read_text()))
 def test_unknown(self):
  c=load('column_heat');c['typo']=3
  with self.assertRaises(ValueError):prepare(c)
 def test_bad_zone(self):
  c=load('roadbed_no_crack');c['zones'][0]['rectangle']=[0,1,0,.1]
  with self.assertRaises(ValueError):prepare(c)
 def test_phase_option_not_ignored(self):
  c=load('section_pressure');c['materials']['default']['latent']=1
  with self.assertRaises(ValueError):prepare(c)
 def test_1d_and_2d_run(self):
  with tempfile.TemporaryDirectory() as d:
   for name in ('column_heat','section_heat','column_pressure','section_pressure'):
    c=load(name);c['stages']=c['stages'][:1];c['stages'][0]['until_s']=60
    r=run(c,Path(d)/name);self.assertEqual(r['accepted'],1);self.assertLess(r['max_heat_residual'],.02)
    with self.assertRaises(FileExistsError):run(c,Path(d)/name)
 def test_material_map(self):
  g,a,labels,*_=prepare(load('roadbed_no_crack'));self.assertEqual(set(labels.ravel()),{'fill','weak'});self.assertTrue(np.all(a['E'][labels=='weak']==5e6))
class TestBridge(unittest.TestCase):
 def net(self):
  p=np.column_stack([a.ravel() for a in np.meshgrid(np.linspace(0,1,5),np.linspace(0,1,5))]);return StableBondNetwork(p,.4)
 def test_tie_rule(self):
  n=self.net();q=np.zeros(len(n.i));q[:2]=[2,2+1e-10];j=n.select(q);q[:2]=q[:2][::-1];self.assertEqual(j,n.select(q))
 def test_mechanism_guard(self):
  n=self.net();n.active[:]=False
  with self.assertRaises(RuntimeError):n.equilibrium({0:0,1:0})
 def test_constant_mapping(self):
  a=np.full((3,4),.2);np.testing.assert_allclose(nodes_to_cells(cells_to_nodes(a)),a)
 def test_stable_energy(self):
  n=self.net();u=np.column_stack([.003*n.x[:,0],np.zeros(len(n.x))]);r=n.advance(dict(enumerate(u.ravel())));self.assertGreater(r['broken'],0);self.assertLess(abs(r['energy_identity']),1e-9)
 def test_crack_rollback(self):
  s=CrackTHM(Grid2D(.12,.12,4,4),PressureSoil(),1e7,bridge={});st=s.initialize(-1,.5);a=s.net.active.copy()
  with self.assertRaises(RuntimeError):s.step(st,30,traction=(0,-1e4),max_outer=1)
  np.testing.assert_array_equal(s.net.active,a);self.assertEqual(s.exposure.max(),0)
 def test_crack_factor(self):
  s=CrackTHM(Grid2D(.12,.12,4,4),PressureSoil(),1e7,bridge={'mobility_gain':2});s.initialize(-1,.5);s.crack[:]=.2;s._properties();np.testing.assert_allclose(s.mx,s.mx0*np.exp(.4))
