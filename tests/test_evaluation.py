import unittest
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from src.analysis import FEATURES
from src.evaluation import compare_representations, fitted_predictions, wilson_interval


class IntervalTests(unittest.TestCase):
    def test_no_purchases_still_has_uncertainty(self):
        low, high = wilson_interval(0, 100)
        self.assertAlmostEqual(low, 0)
        self.assertAlmostEqual(high, .0369934982, places=7)

    def test_half_purchases_is_symmetric(self):
        low, high = wilson_interval(50, 100)
        self.assertAlmostEqual(low, .4038315304, places=7)
        self.assertAlmostEqual(high, 1-low)

    def test_invalid_counts_fail(self):
        for successes, total in [(0, 0), (-1, 10), (11, 10)]:
            with self.assertRaises(ValueError):
                wilson_interval(successes, total)


class RepresentationTests(unittest.TestCase):
    def test_representation_comparison_preserves_sessions_and_excludes_outcomes(self):
        df = pd.DataFrame([
            [0, 0, 0, 0, 1, 2],
            [0, 0, 0, 0, 2, 4],
            [0, 0, 1, 3, 1, 1],
            [3, 7, 2, 8, 10, 30],
            [4, 9, 3, 9, 12, 40],
            [5, 8, 2, 10, 20, 50],
        ], columns=FEATURES)
        df['Revenue'] = [False, True, False, True, True, False]
        model = KMeans(n_clusters=2, n_init=2, random_state=42)
        with threadpool_limits(limits=1):
            reference = {'KMeans': fitted_predictions(model, df, df)}
            without_log = {'KMeans': fitted_predictions(model, df, df, transform='none')}
            models = {'KMeans': model}
            agreements, profiles, transitions = compare_representations(
                df, models, reference, without_log)
            changed = df.assign(Revenue=~df.Revenue)
            altered_agreements, _, altered_transitions = compare_representations(
                changed, models, reference, without_log)
            with self.assertRaises(ValueError):
                fitted_predictions(model, df, df, features=['Revenue'])
        self.assertEqual(set(agreements.representation),
                         {'all_log', 'all_no_log', 'counts_only', 'durations_only'})
        self.assertEqual(agreements.loc[agreements.representation == 'all_log',
                                        'ari_against_primary'].item(), 1)
        for _, group in profiles.groupby('representation'):
            self.assertEqual(group.sessions.sum(), len(df))
            self.assertEqual(group.purchases.sum(), df.Revenue.sum())
        for _, group in transitions.groupby(['representation', 'primary_cluster']):
            self.assertAlmostEqual(group.share_of_primary.sum(), 1)
        pd.testing.assert_frame_equal(transitions, altered_transitions)
        pd.testing.assert_series_equal(agreements.ari_against_primary,
                                       altered_agreements.ari_against_primary)
