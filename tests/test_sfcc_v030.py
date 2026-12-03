import unittest
import numpy as np
import pandas as pd
from cryogeolab.sfcc_transfer import hill,prototype,group_sources,features,weights,paired_bootstrap,FEATURES

class TransferTests(unittest.TestCase):
    def test_bounds_monotonic(self):
        x=np.geomspace(.001,1000,1000)
        for p in ([0,1,.1,.1],[.9,.8,2,9],[1,1,1,1]):
            y=hill(x,p);self.assertTrue(np.all((y>=0)&(y<=1)));self.assertTrue(np.all(np.diff(y)<=1e-12))
    def test_prototype_recovery(self):
        x=np.geomspace(.05,20,25);y=hill(x,[.03,.5,.4,1.5]);p,d=prototype(x,y);np.testing.assert_allclose(hill(x,p),y,atol=1e-5);self.assertEqual(d['n_starts'],6)
    def test_group_union(self):
        m=pd.DataFrame({'source_author_year':['a','b','b','c','d'],'DOI':['abc','https://doi.org/ABC','xyz','xyz',None]});g=group_sources(m);self.assertEqual(len(set(g[:4])),1);self.assertNotEqual(g[0],g[4])
    def test_texture_units(self):
        m=pd.DataFrame({'porosity':[.5,'silt',2],'sat':[1,.5,-1],'sand':[50,.5,50],'silt':[30,.3,.3],'clay':[20,.2,.2]});a=features(m);np.testing.assert_allclose(a.iloc[0][['sand','silt','clay']].to_numpy(float),[.5,.3,.2]);self.assertTrue(a.iloc[2].isna().all())
    def test_source_weights(self):
        t=pd.DataFrame({'group':['a','a','b'],'n_raw':[10,30,50],**{c:[np.nan]*3 for c in FEATURES}});w=weights(t,t.iloc[0],'source_equal');np.testing.assert_allclose(w,[.25,.25,.5]);np.testing.assert_allclose(weights(t,t.iloc[0],'metadata_source_equal'),w)
    def test_bootstrap_paired(self):
        s=pd.DataFrame({'group':['a','a','b','b'],'method':['source_equal','other']*2,'source_median_rmse':[.2,.1,.3,.2]});b=paired_bootstrap(s,n=100);self.assertAlmostEqual(b.mean_paired_delta.iloc[0],-.1);self.assertAlmostEqual(b.ci_low.iloc[0],-.1)
if __name__=='__main__': unittest.main()
