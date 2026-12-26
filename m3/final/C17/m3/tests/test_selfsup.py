import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from c17.models import N2VUNet
from c17.selfsup import configure, grid_mask, mask_input, denoise_n2v, make_n2n, downsample_pair


class MaskingTests(unittest.TestCase):
    def setUp(self):
        configure(681,2)

    def test_every_pixel_predicted_once(self):
        x=torch.rand(2,3,17,19)
        coverage=torch.zeros_like(x[:,:1],dtype=torch.int64)
        for phase in range(16):
            coverage+=grid_mask(x,torch.full((2,),phase),4)
        self.assertTrue(torch.equal(coverage,torch.ones_like(coverage)))

    def test_all_hidden_values_are_excluded(self):
        x=torch.rand(1,3,16,16)
        mask=grid_mask(x,torch.tensor([0]),4)
        changed=torch.where(mask,x+100,x)
        torch.testing.assert_close(mask_input(x,mask),mask_input(changed,mask),rtol=0,atol=0)

    def test_visible_values_are_preserved(self):
        x=torch.rand(1,3,16,16)
        mask=grid_mask(x,torch.tensor([2]),4)
        torch.testing.assert_close(mask_input(x,mask)[~mask.expand_as(x)],x[~mask.expand_as(x)],rtol=0,atol=0)

    def test_border_padding_cannot_reveal_target(self):
        model=N2VUNet().eval()
        x=torch.rand(1,3,17,19)
        changed=x.clone()
        changed[:,:,16,18]+=100
        a=denoise_n2v(model,x)
        b=denoise_n2v(model,changed)
        torch.testing.assert_close(a[:,:,16,18],b[:,:,16,18],rtol=0,atol=0)
        self.assertEqual(a.shape,x.shape)

    def test_m2_n2n_architecture_and_views(self):
        self.assertEqual(sum(p.numel() for p in make_n2n().parameters()),22275)
        x=torch.arange(4,dtype=torch.float32).reshape(1,1,2,2).repeat(1,3,1,1)
        a,b=downsample_pair(x)
        self.assertTrue(torch.equal(a,torch.full_like(a,1.5)))
        self.assertTrue(torch.equal(b,torch.full_like(b,1.5)))


if __name__=='__main__':
    unittest.main()
