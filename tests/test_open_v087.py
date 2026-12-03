import unittest
import numpy as np
from cryogeolab.dynamic_benchmark import setup
from cryogeolab.dynamic1d import DynamicColumn
from cryogeolab.hydrothermal1d import Boundary,RHO,LF,CW
from cryogeolab.open1d import OpenBoundary,OpenColumn
from cryogeolab.interfrost1d import ThermalLaw,ThermalFV,t1_law,t1_exact,th1_reference

class OpenTests(unittest.TestCase):
    def setUp(self):
        self.s=setup('dynamic');self.c=OpenColumn(.1,10,self.s);self.h=np.full(10,-1.);self.t=np.full(10,2.)
    def test_closed_legacy(self):
        old=DynamicColumn(.1,10,self.s);a=self.c.fluxes(self.h,self.t,OpenBoundary(-3),OpenBoundary(2));b=old.fluxes(self.h,self.t,Boundary(-3),Boundary(2))
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
    def test_head_hydrostatic(self):
        h=-1+self.c.z; q,*_=self.c.fluxes(h,self.t,OpenBoundary(2,'head',head=-1),OpenBoundary(2,'head',head=-.9));self.assertLess(abs(q).max(),1e-15)
    def test_uniform_throughflow(self):
        b=OpenBoundary(2,'head',head=-1);h,t,d=self.c.step(self.h,self.t,60,b,b,tol=1e-8);np.testing.assert_allclose(h,self.h,atol=1e-12);np.testing.assert_allclose(t,self.t,atol=1e-12)
    def test_free_drainage(self):
        k=self.s.pressure_state(self.h,self.t)[4];q,*_=self.c.fluxes(self.h,self.t,OpenBoundary(2,'flux',float(k[0])),OpenBoundary(2,'free_drainage'));np.testing.assert_allclose(q,k[0],rtol=1e-12)
    def test_upwind_bottom(self):
        q,f,*_=self.c.fluxes(self.h,self.t,OpenBoundary(),OpenBoundary(None,'flux',-2e-7,inflow_temperature=8));self.assertAlmostEqual(f[-1],RHO*q[-1]*(LF+CW*8))
        q,f,*_=self.c.fluxes(self.h,self.t,OpenBoundary(),OpenBoundary(None,'flux',2e-7,inflow_temperature=8));self.assertAlmostEqual(f[-1],RHO*q[-1]*(LF+CW*2))
    def test_open_budget(self):
        h,t,d=self.c.step(self.h,self.t,30,OpenBoundary(2),OpenBoundary(2,'flux',-2e-7,inflow_temperature=8),tol=1e-8);self.assertAlmostEqual(d['water_boundary_m'],6e-6);self.assertLess(abs(d['water_change_m']-d['water_boundary_m']),1e-9);self.assertLess(abs(d['energy_change_J_m2']-d['energy_boundary_J_m2']),.01)
    def test_invalid(self):
        for kw in [dict(mode='head',head=0,temperature=2),dict(mode='head',head=-1),dict(mode='closed',water_flux=1),dict(mode='unknown')]:
            with self.assertRaises(ValueError):OpenBoundary(**kw)
        with self.assertRaises(ValueError):self.c.fluxes(self.h,self.t,OpenBoundary(),OpenBoundary(None,'flux',-1e-7))
        with self.assertRaises(ValueError):self.c.fluxes(self.h,self.t,OpenBoundary(2,'free_drainage'),OpenBoundary())
    def test_pore_overfill(self):
        with self.assertRaises(ValueError):self.s.pressure_state(np.array([-.001]),np.array([-3.]))
    def test_t1_inverse(self):
        l=t1_law(-1);t=np.array([-6,-1,-.5,0,4]);np.testing.assert_allclose(l.state(l.enthalpy(t))[0],t,atol=1e-12)
        a,b,c=t1_exact(np.array([0.,6.]),172800.,-1);self.assertAlmostEqual(a[0],-6);self.assertAlmostEqual(a[-1],4,places=5);self.assertLess(b,c)
    def test_sharp_plateau(self):
        l=ThermalLaw(0,167e6,[2e6]*3,[2]*3);T,_,f=l.state(np.array([0,83.5e6,167e6]));np.testing.assert_array_equal(T,[0,0,0]);np.testing.assert_allclose(f,[0,.5,1]);self.assertLess(th1_reference(86400,10),th1_reference(86400,100))
    def test_thermal_budget(self):
        l=t1_law(-1);c=ThermalFV(1,20,l);old=l.enthalpy(np.full(20,4.));h,r,e=c.step(old,300,-6,4);self.assertLess(abs(r),.01);self.assertLess(h[0],old[0])
