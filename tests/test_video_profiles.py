import unittest
import numpy as np
from tools.pose.cluster_video_profiles import distribution,COLUMNS

class DistributionTests(unittest.TestCase):
    def test_duration_weighting_and_endpoint(self):
        result=distribution(np.array([0.,90.,180.]),np.array([1.,2.,1.]))
        np.testing.assert_allclose(result[:6],[.25,0,0,.5,0,.25])
        self.assertAlmostEqual(result[:6].sum(),1)

    def test_missing_does_not_enter_denominator(self):
        result=distribution(np.array([15.,np.nan,170.]),np.array([1.,100.,3.]))
        np.testing.assert_allclose(result[[0,5]],[.25,.75])

    def test_fixed_length_and_constant_percentiles(self):
        self.assertEqual(len(COLUMNS),80)
        result=distribution(np.full(20,42.),np.ones(20))
        np.testing.assert_allclose(result[6:9],[42,42,42])

    def test_no_observations_remains_missing(self):
        self.assertTrue(np.isnan(distribution(np.array([np.nan]),np.ones(1))).all())

    def test_weighted_standard_deviation(self):
        result=distribution(np.array([0.,100.,np.nan]),np.array([1.,3.,100.]))
        self.assertAlmostEqual(result[-1],np.sqrt(1875))
        self.assertEqual(distribution(np.full(10,42.),np.ones(10))[-1],0)
