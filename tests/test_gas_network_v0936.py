import unittest
from dataclasses import replace
import numpy as np
from cryogeolab.gas_network1d import GasSoil,GasNetworkColumn,Reservoir,IceOptions,Boundary,PATM,RA,T0
from cryogeolab.gas_network_benchmark import warm_reference
class GasNetworkTests(unittest.TestCase):
    def test_inverse_saturation(self):
        s=GasSoil();v=np.array([.2,.8,.98,.999]);a=s.gas_state(0,2,s.logcap(v));np.testing.assert_allclose(a['S'],v,atol=1e-14)
    def test_invalid_saturation(self):
        for v in [0,.05,1,1.1]:
            with self.assertRaises(ValueError):GasSoil().logcap(v)
    def test_ideal_gas(self):
        s=GasSoil();a=s.gas_state([-10000,0,10000],[-1,2,3],s.logcap([.9,.98,.8]));np.testing.assert_allclose(a['gas']*RA*(T0+a['t']),(PATM+a['pa'])*a['va'],atol=1e-12)
    def test_volume_and_mass(self):
        s=GasSoil();c=GasNetworkColumn(.1,2,s);a=c.gas_state([0,0],[-.5,-1],s.logcap([.9,.98]),[1,2]);np.testing.assert_allclose(1-s.n0+a['vl']+a['vi']+a['va']+a['lens_volume'],a['J']);np.testing.assert_allclose(a['L']+a['matrix_I']+a['lens'],a['m'])
    def test_gas_pressure_range(self):
        with self.assertRaises(ValueError):GasSoil().gas_state(-200000,2,GasSoil().logcap(.98))
    def test_closed_local_gas(self):
        s=GasSoil();c=GasNetworkColumn(.1,4,s,IceOptions(.2,2e-10));r,p=c.integrate_network(0,.2,.98,600,30,lambda t:(Boundary(-3),Boundary(.2)),[300]);self.assertLess(abs(r[-1]['gas_residual_kg_m2']),1e-9);np.testing.assert_allclose([x['gas'] for x in p[:4]],[x['gas'] for x in p[-4:]],atol=1e-9);self.assertLess(abs(r[-1]['mass_residual_kg_m2']),1e-7)
    def test_network_balance(self):
        c=GasNetworkColumn(.1,4,GasSoil(),IceOptions(),Reservoir());r,_=c.integrate_network(0,2,.9,600,30,lambda t:(Boundary(2),Boundary(2,0)),pr=20000);self.assertGreater(r[-1]['net_water_kg_m2'],0);self.assertLess(r[-1]['reservoir_pressure_pa'],20000);self.assertLess(abs(r[-1]['network_residual_kg_m2']),1e-7)
    def test_recharge_balance(self):
        c=GasNetworkColumn(.1,4,GasSoil(),IceOptions(),Reservoir(feed_conductance=1e-5,feed_pressure=20000));r,_=c.integrate_network(0,2,.9,600,30,lambda t:(Boundary(2),Boundary(2,0)));self.assertGreater(r[-1]['external_water_kg_m2'],0);self.assertLess(abs(r[-1]['network_residual_kg_m2']),1e-7)
    def test_vent_balance(self):
        c=GasNetworkColumn(.1,5,GasSoil(rigid=True,gas_mobility=1e-8),vent_top=0);r,_=c.integrate_network(-20000,2,.8,600,30,lambda t:(Boundary(2),Boundary(2,-20000)));self.assertLess(r[-1]['net_gas_kg_m2'],0);self.assertLess(abs(r[-1]['gas_residual_kg_m2']),1e-9)
    def test_warm_equilibrium(self):
        c=GasNetworkColumn(.1,1,GasSoil(rigid=True),reservoir=Reservoir());r,_=c.integrate_network(0,2,.9,7200,60,lambda t:(Boundary(2),Boundary(2,0)),pr=20000);self.assertLess(abs(r[-1]['reservoir_pressure_pa']-warm_reference()['reference_pressure_pa']),.1)
    def test_warm_melting(self):
        c=GasNetworkColumn(.1,4,GasSoil(),IceOptions(.2,2e-10));r,p=c.integrate_network(0,.2,.98,3600,30,lambda t:(Boundary(-3 if t<=600 else 2),Boundary(.2 if t<=600 else 2)),[600]);self.assertGreater(r[1]['lens_kg_m2'],0);self.assertLess(r[-1]['lens_kg_m2'],r[1]['lens_kg_m2']);self.assertLess(abs(r[-1]['heat_residual_J_m2']),.1)
    def test_initial_reservoir_validity(self):
        c=GasNetworkColumn(.1,1,GasSoil(),reservoir=Reservoir());
        with self.assertRaises(ValueError):c.integrate_network(0,2,.9,60,30,lambda t:(Boundary(2),Boundary(2)),pr=-200000)
