"""Checks for outcome leakage, invalid data, and purchase-rate arithmetic."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.analysis import FEATURES, cluster_summary, load_data, prepare_features
from src.download_data import verify_data


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({f: [0, 1, 4, 10] for f in FEATURES})
        self.df['Revenue'] = [False, True, False, True]
        self.df['PageValues'] = [0, 1, 2, 3]

    def test_outcomes_and_page_values_cannot_change_model_inputs(self):
        before, _ = prepare_features(self.df)
        modified = self.df.copy()
        modified['Revenue'] = ~modified.Revenue
        modified['PageValues'] = [999, -100, 0, 10000]
        after, _ = prepare_features(modified)
        np.testing.assert_array_equal(before, after)
        self.assertEqual(before.shape, (4, 6))

    def test_purchase_rates_and_totals(self):
        profile = cluster_summary(self.df, [1, 1, 1, 0])
        self.assertEqual(profile.loc[0, 'purchase_rate'], 1)
        self.assertAlmostEqual(profile.loc[1, 'purchase_rate'], 1/3)
        self.assertEqual(profile.sessions.sum(), 4)
        self.assertEqual(profile.purchases.sum(), 2)

    def test_invalid_features_are_rejected(self):
        for bad in [np.nan, -1, np.inf]:
            with self.subTest(value=bad), tempfile.TemporaryDirectory() as tmp:
                df = self.df.astype({FEATURES[0]: float})
                df.loc[0, FEATURES[0]] = bad
                path = Path(tmp) / 'data.csv'
                df.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    load_data(path)

    def test_invalid_outcome_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            df = self.df.astype({'Revenue': str})
            df.loc[0, 'Revenue'] = 'unknown'
            path = Path(tmp) / 'data.csv'
            df.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                load_data(path)

    def test_changed_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'changed.csv'
            path.write_text('Administrative,Revenue\n1,True\n')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                verify_data(path)


if __name__ == '__main__':
    unittest.main()
