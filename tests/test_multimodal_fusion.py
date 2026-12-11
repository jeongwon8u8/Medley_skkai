"""Synthetic unit checks; no study data or training."""

import os
import unittest

import torch
from torch import nn

from codl.fusion.cross_attention import AgeSexTokenizer
from codl.fusion.multimodal import METHODS, build_fusion, predict_with_details


class FusionTest(unittest.TestCase):
    def test_forward_backward_shapes_and_repeatability(self):
        device = os.environ.get("FUSION_TEST_DEVICE", "cpu")
        for channels in (7, 20):
            for hidden in (False, True):
                tokens = 10 if hidden else 2
                for method in METHODS:
                    with self.subTest(channels=channels, hidden=hidden, method=method):
                        torch.manual_seed(5)
                        model = build_fusion(
                            method, channels, nn.Identity() if hidden else AgeSexTokenizer(32),
                            8 if hidden else 32,
                        ).to(device).eval()
                        eeg = torch.randn(3, channels, 128, device=device)
                        clinical = (torch.randn(3, 10, 8, device=device) if hidden else
                                    torch.tensor([[0., 0.], [1., 1.], [-1., 0.]], device=device))
                        pred, details = predict_with_details(model, eeg, clinical)
                        self.assertEqual(pred.shape, (3,))
                        self.assertTrue(torch.isfinite(pred).all())
                        self.assertTrue(all(torch.isfinite(x).all() for x in details.values()))
                        torch.testing.assert_close(pred, model(eeg, clinical))
                        if method in ("eeg_to_clinical", "parallel_bidirectional"):
                            self.assertEqual(details["eeg_to_clinical"].shape,
                                             (3, 4, channels, tokens))
                        if method in ("clinical_to_eeg", "parallel_bidirectional"):
                            self.assertEqual(details["clinical_to_eeg"].shape,
                                             (3, 4, tokens, channels))
                        if method == "gmu":
                            self.assertEqual(details["gate"].shape, (3, 32))
                            self.assertTrue(((details["gate"] > 0) & (details["gate"] < 1)).all())
                        if method.startswith("prediction_"):
                            torch.testing.assert_close(pred, (details["eeg_prediction"] +
                                                              details["clinical_prediction"]) / 2)
                        pred.square().mean().backward()
                        for parameter in model.parameters():
                            self.assertIsNotNone(parameter.grad)
                            self.assertTrue(torch.isfinite(parameter.grad).all())
                        if not hidden:
                            print(channels, method, sum(p.numel() for p in model.parameters()))

    def test_parallel_rejects_single_clinical_token(self):
        model = build_fusion("parallel_bidirectional", 7, nn.Identity(), 8)
        with self.assertRaisesRegex(ValueError, "multiple clinical tokens"):
            model(torch.zeros(2, 7, 128), torch.zeros(2, 1, 8))

    def test_rank_limit_changes_parameter_count(self):
        smaller = build_fusion("lmf", 7, nn.Identity(), 8, rank=1)
        larger = build_fusion("lmf", 7, nn.Identity(), 8, rank=4)
        self.assertLess(sum(p.numel() for p in smaller.parameters()),
                        sum(p.numel() for p in larger.parameters()))
        with self.assertRaises(ValueError):
            build_fusion("lmf", 7, nn.Identity(), 8, rank=9)


if __name__ == "__main__":
    unittest.main()
