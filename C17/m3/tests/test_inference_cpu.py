"""Check target exclusion and numerical equivalence of export acceleration."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import unittest
import torch
from c17.models import N2VUNet
from c17.selfsup import configure, grid_mask, mask_input, denoise_n2v
from c17.inference_cpu import prepare, mask_input_pool, denoise


class ExportInference(unittest.TestCase):
    def test_mask_equivalence_and_exclusion(self):
        configure()
        x = torch.rand(2, 3, 29, 35)
        mask = grid_mask(x, torch.tensor([0, 7]), 4)
        actual = mask_input_pool(x, mask)
        torch.testing.assert_close(actual, mask_input(x, mask), atol=2e-7, rtol=1e-6)
        changed = torch.where(mask, x+0.7, x)
        torch.testing.assert_close(actual, mask_input_pool(changed, mask), atol=0, rtol=0)

    def test_fused_prediction_equivalence(self):
        configure()
        model = N2VUNet().eval()
        x = torch.rand(1, 3, 29, 35)
        torch.testing.assert_close(denoise(prepare(model), x), denoise_n2v(model, x), atol=2e-6, rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
