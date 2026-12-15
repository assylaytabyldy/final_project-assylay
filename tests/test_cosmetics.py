import unittest
import pandas as pd
from src.prepare_cosmetics import aggregate_sessions, FEATURES


class SessionTests(unittest.TestCase):
    def events(self):
        rows = [(1, 'a', '2019-10-03 10:00:00', 'view', 10),
                (1, 'a', '2019-10-03 10:02:00', 'view', 11),
                (1, 'a', '2019-10-03 10:05:00', 'purchase', 10),
                (2, 'b', '2019-10-04 10:00:00', 'view', 20)]
        return pd.DataFrame(rows, columns=['user_id', 'user_session', 'event_time', 'event_type', 'product_id'])

    def test_purchase_not_a_feature_or_duration(self):
        events = self.events()
        a, _ = aggregate_sessions(events)
        events.loc[events.event_type.eq('purchase'), 'event_type'] = 'cart'
        b, _ = aggregate_sessions(events)
        pd.testing.assert_frame_equal(a[FEATURES], b[FEATURES])
        self.assertEqual(a.loc[0, 'view_span_seconds'], 120)
        self.assertTrue(a.loc[0, 'Revenue'])
        self.assertFalse(b.loc[0, 'Revenue'])
        self.assertEqual(a.loc[1, 'view_span_seconds'], 0)

    def test_boundaries_and_no_views_excluded(self):
        events = self.events()
        events.loc[events.user_id.eq(1), 'event_time'] = '2019-10-01 23:59:00'
        events.loc[events.user_id.eq(2), 'event_type'] = 'cart'
        df, _ = aggregate_sessions(events)
        self.assertEqual(len(df), 0)

    def test_one_session_per_user_and_order_independence(self):
        events = self.events()
        extra = events.loc[events.user_id.eq(1)].assign(user_session='another')
        events = pd.concat([events, extra], ignore_index=True)
        a, _ = aggregate_sessions(events)
        b, _ = aggregate_sessions(events.sample(frac=1, random_state=9))
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(len(a), 2)
        self.assertNotIn('user_id', a.columns)


if __name__ == '__main__':
    unittest.main()
