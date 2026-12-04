import unittest
import numpy as np
from tools.pose.train_group_cnn_lstm import sample_clip, validation_ids


class SequenceTests(unittest.TestCase):
    def test_resample_24fps_to_120_steps(self):
        times = np.arange(96) / 24
        points = np.broadcast_to(times[:, None, None], (96, 33, 3)).copy()
        sampled = sample_clip(times, points, 0)
        self.assertEqual(sampled.shape, (120, 33, 3))
        np.testing.assert_allclose(sampled[:118, 0, 0], np.arange(118) / 30)

    def test_does_not_bridge_long_missing_gap(self):
        times = np.arange(120) / 30
        points = np.ones((120, 33, 3))
        points[30:60] = np.nan
        sampled = sample_clip(times, points, 0)
        self.assertTrue(np.isnan(sampled[35:55]).all())

    def test_no_outside_clip_fill(self):
        times = np.arange(-30, 151) / 30
        points = np.ones((len(times), 33, 3))
        points[(times >= 0) & (times < 4)] = np.nan
        self.assertTrue(np.isnan(sample_clip(times, points, 0)).all())

    def test_validation_stays_in_training_videos(self):
        videos = [
            {"video_id": str(i), "group": "bear", "split": "train" if i < 8 else "test"}
            for i in range(10)
        ]
        selected = validation_ids(videos)
        self.assertEqual(len(selected), 2)
        self.assertTrue(selected.issubset({str(i) for i in range(8)}))
        self.assertEqual(selected, validation_ids(videos))
