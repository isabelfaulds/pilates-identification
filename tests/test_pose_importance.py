import unittest
import numpy as np
from tools.pose.feature_importance import (
    groups,
    permute_sequence,
    summarize_windows,
    fit_summary_imputer,
    permutation_scores,
)
from tools.pose.train_lstm import VALUE_COLUMNS


class ImportanceTests(unittest.TestCase):
    def test_joint_and_family_groups_each_cover_every_feature_once(self):
        all_groups = groups()
        for kind in ["joint", "family"]:
            flattened = [i for group in all_groups[kind].values() for i in group]
            self.assertEqual(sorted(flattened), list(range(len(VALUE_COLUMNS))))
        self.assertEqual(len(all_groups["joint"]), 6)
        self.assertEqual(len(all_groups["family"]), 5)

    def test_permutation_keeps_trajectory_and_validity_together(self):
        x = np.arange(3 * 4 * 6).reshape(3, 4, 6).astype(float)
        permutation = np.array([2, 0, 1])
        changed = permute_sequence(x, [1], permutation)
        np.testing.assert_array_equal(changed[:, :, 1], x[permutation, :, 1])
        np.testing.assert_array_equal(changed[:, :, 4], x[permutation, :, 4])
        np.testing.assert_array_equal(
            changed[:, :, [0, 2, 3, 5]], x[:, :, [0, 2, 3, 5]]
        )
        np.testing.assert_array_equal(x, np.arange(3 * 4 * 6).reshape(3, 4, 6))

    def test_summary_statistics_keep_missingness_without_fabricating_values(self):
        values = np.array([[[1.0, np.nan], [3.0, np.nan], [np.nan, np.nan]]])
        summaries = summarize_windows(values).reshape(1, 2, 5)
        np.testing.assert_allclose(summaries[0, 0], [2, 1, 1, 3, 2 / 3])
        self.assertTrue(np.isnan(summaries[0, 1, :4]).all())
        self.assertEqual(summaries[0, 1, 4], 0)

    def test_imputation_is_fitted_from_supplied_training_rows_only(self):
        values = np.array([[1.0, np.nan], [3.0, np.nan]])
        fill = fit_summary_imputer(values)
        np.testing.assert_array_equal(fill, [2.0, 0.0])
        test = np.array([[100.0, np.nan]])
        np.testing.assert_array_equal(
            np.where(np.isfinite(test), test, fill), [[100, 0]]
        )

    def test_permutation_scores_reliance_with_explicit_class_order(self):
        labels = np.array([0, 1, 0, 1])
        values = np.zeros((4, 2, 2))
        values[:, :, 0] = labels[:, None]
        values[:, :, 1] = 1
        predictor = lambda x: x[:, 0, 0].astype(int)
        result = permutation_scores(
            values,
            labels,
            predictor,
            {"feature": {"signal": [0]}},
            repeats=6,
            class_ids=np.array([0, 1]),
        )
        self.assertEqual(result[0]["baseline_macro_f1"], 1)
        self.assertGreater(result[0]["mean_accuracy_drop"], 0)


if __name__ == "__main__":
    unittest.main()
