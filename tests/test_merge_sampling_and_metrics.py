"""Tests for 70/30 annotated/random negative sampling and recall-calibrated metrics."""

import unittest
import pandas as pd
import torch

from neuron_proofreader.merge_proofreading import merge_datamodules
from neuron_proofreader.utils.ml_util import BinaryMetricAccumulator


class TestMergeSamplingAndMetrics(unittest.TestCase):
    def test_annotated_negatives_mix(self):
        ds = object.__new__(merge_datamodules.BrainDataset)
        ds.nonmerge_sites = pd.DataFrame({
            "filename": ["random"] * 10 + [f"ann_{i}.swc" for i in range(10)],
        })
        idxs = ds._sample_neg_indices(10, 20)
        self.assertEqual(len(idxs), 10)
        self.assertEqual(sum(i >= 10 for i in idxs), 7)
        self.assertEqual(sum(i < 10 for i in idxs), 3)

        # Shortfall in annotated pool is filled from random pool
        ds.nonmerge_sites = pd.DataFrame({
            "filename": ["random"] * 10 + ["ann_0.swc", "ann_1.swc"],
        })
        idxs = ds._sample_neg_indices(10, 12)
        self.assertEqual(len(idxs), 10)
        self.assertTrue({10, 11}.issubset(set(idxs)))

    def test_threshold_at_recall_and_metrics(self):
        acc = BinaryMetricAccumulator()
        scores = torch.tensor([0.9, 0.8, 0.6, 0.4, 0.2, 0.1])
        labels = torch.tensor([1, 1, 0, 1, 0, 0])
        acc.update(scores, labels)
        thr = acc.threshold_at_recall(0.95)
        self.assertAlmostEqual(thr, 0.4, places=5)
        m = acc.metrics_at_threshold(thr)
        self.assertAlmostEqual(m["recall"], 1.0, places=5)
        self.assertAlmostEqual(m["precision"], 0.75, places=5)


if __name__ == "__main__":
    unittest.main()
