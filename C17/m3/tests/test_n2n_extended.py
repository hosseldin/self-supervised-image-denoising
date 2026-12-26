"""Check phase mapping, transform inversion and deterministic interrupted runs."""
import argparse
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from c17.n2n_extended import phase_views, merge_views, augment, undo_augment, predict
import run_n2n_extended as runner


class Zero(torch.nn.Module):
    def forward(self,x):return torch.zeros_like(x)


class ExtensionTests(unittest.TestCase):
    def test_rgb_phase_roundtrip_and_identity(self):
        x=torch.rand(2,3,17,23)
        for stride in (1,2,4):
            views,shape=phase_views(x,stride)
            self.assertTrue(torch.equal(x,merge_views(views,shape,stride)))
            for ensemble in (False,True):
                self.assertTrue(torch.allclose(x,predict(Zero(),x,stride,ensemble),atol=2e-7,rtol=0))

    def test_eight_transform_inverse(self):
        x=torch.arange(3*17*23).reshape(1,3,17,23)
        for rotation in range(4):
            for flip in (False,True):
                self.assertTrue(torch.equal(x,undo_augment(augment(x,rotation,flip),rotation,flip)))

    def test_resume_matches_uninterrupted_and_rejects_changed_input(self):
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as tmp:
            base=Path(tmp)
            image=np.random.default_rng(17).integers(0,256,(32,32,3),dtype=np.uint8)
            Image.fromarray(image).save(base/'noisy.png');Image.fromarray(image).save(base/'reference.png')
            args=argparse.Namespace(data=str(base),seed=681,threads=1)
            row={'id':'synthetic','scene':'synthetic','noisy':'noisy.png','clean':'reference.png'}
            recipe={'name':'resume_test','patch_size':16,'pd_stride':2}
            reference=runner.adapt_crop(row,args,base/'direct',recipe,300,[300],[False])
            original_save=runner.atomic_torch
            def interrupt(path,obj):
                original_save(path,obj)
                if path.name=='progress.pt' and obj['step']==250:raise InterruptedError('Synthetic interruption')
            with patch.object(runner,'atomic_torch',interrupt):
                with self.assertRaises(InterruptedError):runner.adapt_crop(row,args,base/'resumed',recipe,300,[300],[False])
            resumed=runner.adapt_crop(row,args,base/'resumed',recipe,300,[300],[False])
            self.assertEqual(reference['candidates'][0]['prediction_sha256'],resumed['candidates'][0]['prediction_sha256'])
            self.assertEqual(resumed['resumes'],1)
            Image.fromarray(np.zeros_like(image)).save(base/'noisy.png')
            with self.assertRaises(ValueError):runner.adapt_crop(row,args,base/'resumed',recipe,300,[300],[False])


if __name__=='__main__':unittest.main()
