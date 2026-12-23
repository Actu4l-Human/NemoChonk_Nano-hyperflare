from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
try:
    import torch
    sys.path.insert(0, str(ROOT / 'tools/recipe_overlay'))
    import slim_bf16 as slim
except ImportError:  # CI has no torch, triton or ignition
    slim = None


@unittest.skipIf(slim is None, 'needs the exporter environment (torch, triton, ignition)')
class SlimLayout(unittest.TestCase):
    def assert_exact(self, weight):
        encoded = slim.encode_slim_bf16(weight)
        rebuilt = slim.reconstruct_slim_bf16(encoded)
        self.assertTrue(torch.equal(rebuilt.view(torch.int16), weight.view(torch.int16)))
        self.assertEqual(encoded.lo.numel() + encoded.hi.numel(), weight.numel() * 3 // 2)
        return encoded

    def test_outliers_outside_the_exponent_window_round_trip_exactly(self):
        torch.manual_seed(0)
        weight = (torch.randn(64, 256) * 0.02).to(torch.bfloat16)
        weight[0, 0] = 0.0
        weight[1, 5] = -0.0
        weight[2, 127] = 3.75
        weight[2, 128] = -1e-30
        weight[63, 255] = float('inf')
        encoded = self.assert_exact(weight)
        counts = encoded.row_ptr[1:] - encoded.row_ptr[:-1]
        self.assertGreaterEqual(int(counts[2]), 2)
        self.assertEqual(encoded.max_row_outliers, int(counts.max()))

    def test_matrix_without_outliers_keeps_valid_placeholder_planes(self):
        weight = torch.full((8, 128), 0.0234375, dtype=torch.bfloat16)
        weight[::2] *= -1
        encoded = self.assert_exact(weight)
        self.assertEqual(int(encoded.row_ptr[-1]), 0)
        self.assertEqual(encoded.max_row_outliers, 0)
        self.assertEqual(encoded.col.numel(), 1)

    def test_rejects_widths_that_do_not_fill_whole_blocks(self):
        with self.assertRaises(ValueError):
            slim.encode_slim_bf16(torch.zeros(4, 192, dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            slim.encode_slim_bf16(torch.zeros(4, 256, dtype=torch.float32))
