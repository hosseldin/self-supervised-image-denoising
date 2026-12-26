"""Check DND coordinate mapping and exact reuse of the selected adaptation loop."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import export_dnd_n2n as exporter
import run_n2n_extended as original


class DNDExportTests(unittest.TestCase):
    def test_matlab_coordinates_and_rgb_order(self):
        source = np.zeros((3,530,520), dtype=np.float32)
        source[0] = np.arange(530)[:,None]/1000
        source[1] = np.arange(520)[None,:]/1000
        source[2] = .75
        crop = exporter.read_crop(source, np.array([5,9,516,520]))
        self.assertEqual(crop.shape, (512,512,3))
        np.testing.assert_array_equal(crop[0,0], np.array([.008,.004,.75],dtype=np.float32))
        np.testing.assert_array_equal(crop[-1,-1], np.array([.519,.515,.75],dtype=np.float32))
        with self.assertRaises(ValueError):
            exporter.read_crop(source, np.array([5.5,9,516,520]))

    def test_original_loop_equivalence_and_exact_resume(self):
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as tmp:
            base = Path(tmp)
            pixels = np.random.default_rng(18).integers(0,256,(32,32,3),dtype=np.uint8)
            noisy = pixels.astype(np.float32)/255.
            Image.fromarray(pixels).save(base/'noisy.png')
            Image.fromarray(pixels).save(base/'reference.png')
            recipe = dict(name='equivalence',patch_size=16,pd_stride=2)
            args = argparse.Namespace(data=str(base),seed=681,threads=1)
            row = dict(id='synthetic',scene='synthetic',noisy='noisy.png',clean='reference.png')
            old = original.adapt_crop(row,args,base/'original',recipe,300,[300],[True])
            direct = exporter.adapt_noisy(noisy,base/'direct','synthetic',recipe,300,True,681,1)
            with np.load(base/'original'/old['candidates'][0]['prediction_file']) as z:
                self.assertEqual(exporter.image_sha(z['image']),direct['prediction_sha256'])
            atomic = exporter.atomic_torch
            def interrupt(path,obj):
                atomic(path,obj)
                if path.name == 'progress.pt' and obj['step'] == 250:
                    raise InterruptedError('Synthetic interruption')
            with patch.object(exporter,'atomic_torch',interrupt):
                with self.assertRaises(InterruptedError):
                    exporter.adapt_noisy(noisy,base/'resumed','synthetic',recipe,300,True,681,1)
            resumed = exporter.adapt_noisy(noisy,base/'resumed','synthetic',recipe,300,True,681,1)
            self.assertEqual(direct['prediction_sha256'],resumed['prediction_sha256'])
            self.assertEqual(resumed['resumes'],1)
            with self.assertRaises(ValueError):
                exporter.adapt_noisy(noisy*.5,base/'resumed','synthetic',recipe,300,True,681,1)
            with self.assertRaises(ValueError):
                exporter.adapt_noisy(noisy,base/'resumed','synthetic',recipe,301,True,681,1)


if __name__ == '__main__':
    unittest.main()
