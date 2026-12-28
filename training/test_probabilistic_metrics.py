"""Run without torch: python -m unittest discover -s training -p test_probabilistic_metrics.py"""
import unittest
import numpy as np
from probabilistic_metrics import marginal_metrics


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.stack(np.meshgrid([0.,2.],[0.,2.]))
        self.mask = np.ones((2,2),bool)

    def test_uniform(self):
        m = marginal_metrics(np.full((1,2,2),.25),self.grid,self.mask,[[0,0]])
        self.assertAlmostEqual(m["mean_x_km"][0],1)
        self.assertAlmostEqual(m["mean_y_km"][0],1)
        self.assertAlmostEqual(m["cov_xx_km2"][0],1)
        self.assertAlmostEqual(m["cov_xy_km2"][0],0)
        self.assertAlmostEqual(m["spread_variance_km2"][0],2)
        self.assertAlmostEqual(m["squared_error_km2"][0],2)
        self.assertAlmostEqual(m["entropy_nats"][0],np.log(4))
        self.assertAlmostEqual(m["nll"][0],np.log(4))
        self.assertTrue(m["coverage_50"][0])
        self.assertAlmostEqual(m["region_mass_50"][0],1) # all ties included

    def test_concentrated(self):
        p = np.array([[[.8,.1],[.05,.05]]])
        m = marginal_metrics(p,self.grid,self.mask,[[2,0]])
        self.assertFalse(m["coverage_50"][0])
        self.assertTrue(m["coverage_90"][0])
        self.assertAlmostEqual(m["target_mass"][0],.1)

    def test_dry_and_outside(self):
        mask = self.mask.copy(); mask[0,0] = False
        p = np.array([[[0,.5],[.25,.25]]]*2)
        m = marginal_metrics(p,self.grid,mask,[[0,0],[10,10]])
        np.testing.assert_array_equal(m["target_dry"],[True,False])
        np.testing.assert_array_equal(m["target_outside"],[False,True])
        self.assertFalse(m["coverage_90"].any())
        self.assertTrue(m["nll_floored"].all())

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            marginal_metrics(np.ones((1,2,2)),self.grid,self.mask,[[0,0]])

    def test_point_mass(self):
        m = marginal_metrics(np.array([[[1.,0.],[0.,0.]]]),self.grid,self.mask,[[0,0]])
        self.assertEqual(m["spread_km"][0],0)
        self.assertEqual(m["nll"][0],0)
        self.assertEqual(m["entropy_nats"][0],0)


if __name__=="__main__":
    unittest.main()
