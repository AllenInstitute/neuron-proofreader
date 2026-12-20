"""Tests for inference AMP, channels_last_3d layout, and pinned TensorDicts."""

import contextlib
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

from arborist.data.datasets import build_tree_sample
from neuron_proofreader.merge_proofreading.merge_inference import (
    MLMergeProofreader,
)
from neuron_proofreader.models.proofreading_models import (
    MergeModel,
    SplitModel,
)
from neuron_proofreader.models.vision_models import (
    CNN3D,
    CenterWeightedPool3D,
)
from neuron_proofreader.split_proofreading.split_inference import (
    LearnedSplitProofreader,
)
from neuron_proofreader.utils import ml_util


def _make_tree_sample():
    """Creates a minimal synthetic TreeSample for multimodal forward tests."""
    curves = [
        np.ones((6, 3), dtype=np.float32),
        np.full((6, 3), -1.0, dtype=np.float32),
    ]
    sample = build_tree_sample(curves, [(0, 1), (0, 2)])
    sample.proposal_length = 12.0
    return sample


def _make_split_inputs(patch_shape):
    """Builds a synthetic SplitModel batch dictionary."""
    empty_edges = torch.empty((2, 0), dtype=torch.long)
    edge_index_dict = {
        ("branch", "to", "branch"): empty_edges,
        ("proposal", "to", "proposal"): empty_edges,
        ("branch", "to", "proposal"): torch.tensor([[0, 1], [0, 1]]),
        ("proposal", "to", "branch"): torch.tensor([[0, 1], [0, 1]]),
    }
    return ml_util.TensorDict(
        {
            "img": torch.randn(2, *patch_shape),
            "tree_samples": [_make_tree_sample(), _make_tree_sample()],
            "edge_index_dict": edge_index_dict,
            "n_branches": 2,
        }
    )


class TestInferencePrecisionAndLayout(unittest.TestCase):
    """Verifies channels_last_3d preparation, AMP helpers, and inference."""

    def test_prepare_inference_model_converts_all_conv3d_layers(self):
        """Every Conv3d weight in CNN3D, MergeModel, and SplitModel updates."""
        patch_shape = (2, 16, 16, 16)
        small_cnn = dict(
            base_channels=4, depth=2, max_channels=8, pool_stage_idxs=(0, -1)
        )
        small_arb = dict(
            curve_latent_dim=8,
            curve_d_token=8,
            curve_n_heads=2,
            curve_n_layers=1,
            curve_d_ff=16,
            graph_n_heads=2,
            graph_n_layers=1,
            graph_d_ff=16,
        )
        models = [
            CNN3D(patch_shape, block_type="res", **small_cnn),
            MergeModel(
                patch_shape,
                img_embed_dim=8,
                arborist_latent_dim=8,
                arborist_kwargs=small_arb,
                **small_cnn,
            ),
            SplitModel(
                patch_shape,
                img_embed_dim=8,
                arborist_latent_dim=8,
                gnn_hidden_dim=8,
                gnn_n_layers=1,
                split_heads=2,
                arborist_kwargs=small_arb,
                **small_cnn,
            ),
        ]
        for model in models:
            ml_util.prepare_inference_model(
                model, device="cpu", use_channels_last=True
            )
            self.assertFalse(model.training)
            conv_layers = [
                m for m in model.modules() if isinstance(m, nn.Conv3d)
            ]
            self.assertGreater(len(conv_layers), 0)
            for conv in conv_layers:
                self.assertTrue(
                    conv.weight.is_contiguous(
                        memory_format=torch.channels_last_3d
                    )
                )

    def test_to_channels_last_3d_handles_tensor_and_tensordict(self):
        """to_channels_last_3d converts 5D tensors and TensorDict['img']."""
        raw = torch.randn(2, 2, 8, 8, 8)
        out = ml_util.to_channels_last_3d(raw)
        self.assertTrue(
            out.is_contiguous(memory_format=torch.channels_last_3d)
        )

        td = ml_util.TensorDict({"img": raw.clone(), "meta": ["a", "b"]})
        out_td = ml_util.to_channels_last_3d(td)
        self.assertIsInstance(out_td, ml_util.TensorDict)
        self.assertTrue(
            out_td["img"].is_contiguous(memory_format=torch.channels_last_3d)
        )
        self.assertEqual(out_td["meta"], ["a", "b"])

    def test_tensordict_pin_memory_preserves_type_and_non_tensors(self):
        """pin_memory keeps TensorDict class and non-tensor entries intact."""
        td = ml_util.TensorDict(
            {
                "img": torch.zeros(1, 2, 4, 4, 4),
                "nested": {"edge": torch.zeros(2, 2, dtype=torch.long)},
                "tree_sample": ["stub"],
            }
        )
        if torch.cuda.is_available():
            pinned = td.pin_memory()
            self.assertTrue(pinned["img"].is_pinned())
        else:
            with mock.patch.object(
                ml_util, "_pin_cpu_tensor", side_effect=lambda t: t
            ) as pin_mock:
                pinned = td.pin_memory()
            self.assertEqual(pin_mock.call_count, 2)
        self.assertIsInstance(pinned, ml_util.TensorDict)
        self.assertEqual(pinned["tree_sample"], ["stub"])
        self.assertIn("edge", pinned["nested"])

    def test_inference_autocast_cpu_returns_nullcontext(self):
        """CPU inference disables autocast without touching CUDA."""
        self.assertIsNone(ml_util.inference_amp_dtype("cpu"))
        ctx = ml_util.inference_autocast("cpu")
        self.assertIsInstance(ctx, contextlib.nullcontext)

    def test_center_weighted_pool_mixed_dtypes_stable(self):
        """CenterWeightedPool3D works across fp32, bf16, and fp16 inputs."""
        pool = CenterWeightedPool3D(sigma=0.4, learnable=True)
        x32 = torch.randn(2, 8, 6, 6, 6, dtype=torch.float32)
        ref = pool(x32)
        for dtype in (torch.bfloat16, torch.float16):
            out = pool(x32.to(dtype))
            self.assertEqual(out.dtype, dtype)
            self.assertTrue(torch.isfinite(out).all())
            torch.testing.assert_close(
                out.float(), ref, atol=2e-2, rtol=2e-2
            )

    def test_merge_and_split_predict_channels_last_parity(self):
        """channels_last_3d inference matches NCDHW logits on CPU."""
        torch.manual_seed(0)
        patch_shape = (2, 16, 16, 16)
        small_cnn = dict(
            base_channels=4, depth=2, max_channels=8, pool_stage_idxs=(0, -1)
        )
        cnn = CNN3D(patch_shape, block_type="res", **small_cnn).eval()
        x = torch.randn(2, *patch_shape)

        # Baseline NCDHW prediction through MLMergeProofreader.predict
        pr = object.__new__(MLMergeProofreader)
        pr.device = "cpu"
        pr.model = cnn
        ref = pr.predict(x)

        # channels_last_3d model weights + input
        ml_util.prepare_inference_model(
            cnn, device="cpu", use_channels_last=True
        )
        got = pr.predict(ml_util.to_channels_last_3d(x))
        np.testing.assert_allclose(got, ref, atol=1e-5)

        # SplitModel prediction via LearnedSplitProofreader.predict
        small_arb = dict(
            curve_latent_dim=8,
            curve_d_token=8,
            curve_n_heads=2,
            curve_n_layers=1,
            curve_d_ff=16,
            graph_n_heads=2,
            graph_n_layers=1,
            graph_d_ff=16,
        )
        split_model = SplitModel(
            patch_shape,
            img_embed_dim=8,
            arborist_latent_dim=8,
            gnn_hidden_dim=8,
            gnn_n_layers=1,
            split_heads=2,
            arborist_kwargs=small_arb,
            **small_cnn,
        )
        split_pr = object.__new__(LearnedSplitProofreader)
        split_pr.device = "cpu"
        split_pr.model = LearnedSplitProofreader.prepare_model(
            split_model, device="cpu"
        )
        batch_inputs = _make_split_inputs(patch_shape)
        fake_data = mock.Mock()
        fake_data.get_inputs.return_value = batch_inputs
        fake_data.idxs_proposals.idx_to_id = {
            0: frozenset({1, 2}),
            1: frozenset({3, 4}),
        }
        preds = split_pr.predict(fake_data)
        self.assertEqual(
            set(preds.keys()), {frozenset({1, 2}), frozenset({3, 4})}
        )
        for score in preds.values():
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
