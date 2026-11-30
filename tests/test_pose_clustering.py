import unittest
import numpy as np
from tools.pose.cluster_windows import (
    inclination,
    summarize_window,
    CORE_NAMES,
    FEATURE_NAMES,
)


class ClusteringFeaturesTest(unittest.TestCase):
    def test_inclination_and_degenerate_vector(self):
        result = inclination(
            np.array([[0.0, -2.0], [2.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
        )
        np.testing.assert_allclose(result[:3], [0, 90, 180])
        self.assertTrue(np.isnan(result[3]))

    def test_velocity_uses_elapsed_seconds(self):
        times = np.arange(60) / 30
        descriptors = {name: times * 12 for name in CORE_NAMES}
        values = summarize_window(descriptors, times)
        self.assertEqual(len(values), len(FEATURE_NAMES))
        np.testing.assert_allclose(values[-6:], 12)

    def test_missing_angles_remain_missing(self):
        times = np.arange(60) / 30
        descriptors = {name: np.full(60, np.nan) for name in CORE_NAMES}
        self.assertTrue(np.isnan(summarize_window(descriptors, times)).all())

    def test_velocity_does_not_bridge_tracking_gaps(self):
        times = np.arange(10) * 0.2
        descriptors = {name: times * 12 for name in CORE_NAMES}
        self.assertTrue(np.isnan(summarize_window(descriptors, times)[-6:]).all())
