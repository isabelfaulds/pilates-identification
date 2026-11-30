import unittest
from collections import Counter
from tools.pose.train_group_baseline import resolve_group, split_videos


class GroupBaselineTests(unittest.TestCase):
    def test_labels_and_ambiguity(self):
        self.assertEqual(resolve_group("elevator lunge; lunge"), "lunge")
        self.assertEqual(resolve_group("elevator lunge"), "lunge")
        self.assertIsNone(resolve_group("bear; quadruped kick"))
        self.assertIsNone(resolve_group("pigeon stretch"))

    def test_video_holdout_and_small_class_exclusion(self):
        videos = [
            {"video_id": f"{group}{i}", "group": group}
            for group, n in [("bear", 12), ("lunge", 6), ("saw", 5)]
            for i in range(n)
        ]
        split = split_videos(videos)
        self.assertEqual(split, split_videos(videos))
        self.assertEqual(
            sum(v == "test" for k, v in split.items() if k.startswith("bear")), 3
        )
        self.assertEqual(
            sum(v == "test" for k, v in split.items() if k.startswith("lunge")), 2
        )
        self.assertFalse(any(k.startswith("saw") for k in split))
