import unittest
from tools.pose.prepare_group_sequences import eligible_group, BASIC_BEARS


class GroupSelectionTests(unittest.TestCase):
    def test_selected_labels_stay_distinct(self):
        selected = {"elevator lunge", "runner lunge", "bear"}
        self.assertEqual(
            eligible_group({"group": "lunge; elevator lunge"}, selected),
            "elevator lunge",
        )
        self.assertEqual(
            eligible_group({"group": "runner lunge"}, selected), "runner lunge"
        )

    def test_ignored_and_ambiguous_excluded(self):
        selected = {"bear", "plank to pike"}
        self.assertIsNone(eligible_group({"group": "bear", "ignore": "1"}, selected))
        self.assertIsNone(eligible_group({"group": "bear; plank to pike"}, selected))

    def test_bear_list_has_twenty_distinct_simple_names(self):
        self.assertEqual(len(set(BASIC_BEARS)), 20)
        self.assertFalse(
            any(
                any(word in name.lower() for word in ["kick", "combo", "pike", "twist"])
                for name in BASIC_BEARS
            )
        )
