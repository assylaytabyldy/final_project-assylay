import unittest
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from src.spectral import make_graph, spectral_labels, normalized_cut, select_count, matched_ari


class SpectralTests(unittest.TestCase):
    def test_graph_symmetry_weights_and_no_self_links(self):
        graph, audit = make_graph(np.array([[0.], [1.], [3.]]), 1)
        np.testing.assert_array_equal(graph.toarray(), [[0, 1, 0], [1, 0, .5], [0, .5, 0]])
        self.assertEqual(audit['connected_components'], 1)
        self.assertEqual(audit['undirected_edges'], 2)

    def test_disconnected_graph_is_rejected(self):
        graph = csr_matrix([[0., 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
        with self.assertRaisesRegex(ValueError, 'Disconnected'):
            spectral_labels(graph, 2)

    def test_normalized_cut_uses_volumes_and_ignores_label_names(self):
        graph = csr_matrix([[0., 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]])
        for labels in [np.array([0, 0, 1, 1]), np.array([8, 8, 3, 3])]:
            self.assertAlmostEqual(normalized_cut(graph, labels), 2/3)

    def test_subsample_comparison_matches_original_row_indices(self):
        self.assertEqual(matched_ari([0, 0, 1, 1], [3, 0, 2], [5, 9, 5]), 1.)
        with self.assertRaises(ValueError):
            matched_ari([0, 0, 1, 1], [0, 0], [5, 5])

    def test_selection_respects_range_and_ignores_purchase_rates(self):
        scores = pd.DataFrame({'neighbors': [30]*4, 'k': [2, 3, 4, 8],
                               'silhouette': [.1, .3, .3, .4], 'purchase_rate': [1, 0, 0, 0]})
        self.assertEqual(select_count(scores), 3)
        self.assertEqual(select_count(scores, max_k=10), 8)
        scores['purchase_rate'] = [0, 0, 1, 0]
        self.assertEqual(select_count(scores), 3)


if __name__ == '__main__':
    unittest.main()
