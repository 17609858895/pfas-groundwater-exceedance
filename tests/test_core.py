"""Small synthetic software checks. These are not additional scientific observations."""
from pathlib import Path
import importlib
import sys
import unittest
import tempfile
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from censored_models import CoherentSuperLearner,TobitLinear
bench=importlib.import_module('03_censored_benchmark')


class FixedCurve:
    def __init__(self,curve): self.curve=np.array(curve,dtype=float)
    def fit(self,X,lo,hi,Z=None): return self
    def exceed(self,X,c): return np.tile(self.curve,(len(X),1))


class CoreChecks(unittest.TestCase):
    def test_quotient_intervals_and_eligibility(self):
        d={}
        for a in ['PFOA','PFOS','PFHxS','PFNA']:
            d[a+'_lo']=[0.,0.,0.]
            d[a+'_hi']=[.8,.8,.8]
            d[a+'_det']=[0,0,0]
        d['PFOA_lo']=[0.,8.,0.]
        d['PFOA_hi']=[.8,8.,8.]
        d['PFOA_det']=[0,1,0]
        lo,hi=bench.bounds(pd.DataFrame(d),'Q_reg')
        np.testing.assert_allclose(lo,[0,2,0])
        np.testing.assert_allclose(hi,[.2,2,2])
        np.testing.assert_array_equal((lo>=1)|(hi<1),[True,True,False])

    def test_coherent_order_and_simplex(self):
        X=np.zeros((20,8)); lo=np.r_[np.zeros(10),np.full(10,3.)]; hi=np.where(lo>0,lo,.1)
        def inner(X,lo,groups): return StratifiedKFold(2,shuffle=True,random_state=0).split(X,lo>0)
        m=CoherentSuperLearner({'a':FixedCurve([.2,.8,.3]),'b':FixedCurve([.7,.4,.1])},[.5,1.,2.],inner).fit(X,lo,hi)
        p=m.exceed(X,np.array([.5,1.,2.]))
        self.assertTrue(np.all(np.diff(p,axis=1)<=0))
        self.assertTrue(np.all((p>=0)&(p<=1)))
        self.assertAlmostEqual(sum(m.used_.values()),1.,places=10)

    def test_tobit_probability_curve(self):
        rng=np.random.default_rng(7); X=rng.normal(size=(60,8)); y=np.exp(.4+.3*X[:,0]+rng.normal(scale=.4,size=60))
        lo=np.where(y<.9,0,y); hi=np.where(y<.9,.9,y)
        m=TobitLinear().fit(X,lo,hi)
        p=m.exceed(X[:5],[.5,1,2,4])
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(np.all(np.diff(p,axis=1)<=0))

    def test_portable_plot_helpers(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from plot_style import configure_publication_style,style_axis,numeric_ticks,get_palette
        configure_publication_style()
        fig,ax=plt.subplots()
        ax.plot([0,1,2],[0,.5,1],color=get_palette()[0])
        style_axis(ax,xlabel='Input',ylabel='Response')
        numeric_ticks(ax,n=4)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'helper_check.png'
            fig.savefig(path)
            self.assertGreater(path.stat().st_size,1000)
        plt.close(fig)

    def test_location_shift_recovers_intercept_slope(self):
        shift=importlib.import_module('17_location_shift')
        rng=np.random.default_rng(11); n=4000; scale=0.8
        mu=rng.normal(size=n)
        lnC=mu+scale*rng.logistic(size=n)
        s=1/(1+np.exp(-(mu-0.2)))
        z=shift.logit(s); thr=np.exp(np.linspace(-1,1.5,6))
        est=np.array([shift.fit(z,(lnC>=np.log(c)).astype(int)) for c in thr])
        (a0,a1),r2=shift.line(np.log(thr),est[:,0])
        self.assertAlmostEqual(a1,-1/scale,delta=0.15)
        self.assertGreater(r2,0.98)
        self.assertLess(np.ptp(est[:,1]),0.25)


if __name__=='__main__': unittest.main()
