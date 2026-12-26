"""Input checks for the M3 runner, using synthetic crops only."""
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import RUN_C17 as runner


def encode(image: Image.Image, level: int) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG", compress_level=level)
    return buf.getvalue()


class TestPngInputs(unittest.TestCase):
    def test_reference_table_matches_test_split(self):
        self.assertEqual(runner.digest(runner.RGB_HASHES), runner.RGB_TABLE_SHA256)
        ids = [r["id"] for r in runner.rows(runner.MANIFEST) if r["split"] == "test"]
        self.assertEqual([r["id"] for r in runner.rows(runner.RGB_HASHES)], ids)

    def test_only_lossless_reencoding_is_accepted(self):
        image = Image.new("RGB", (256, 256), (30, 80, 110))
        expected = hashlib.sha256(image.tobytes()).hexdigest()
        original, compressed = encode(image, 0), encode(image, 9)
        self.assertNotEqual(original, compressed)
        self.assertTrue(runner.matches_rgb(compressed, expected))
        self.assertFalse(runner.matches_rgb(compressed[:40], expected))
        self.assertFalse(runner.matches_rgb(encode(image.convert("RGBA"), 9), expected))
        # Same byte sequence, different dimensions.
        reshaped = Image.frombytes("RGB", (128, 512), image.tobytes())
        self.assertFalse(runner.matches_rgb(encode(reshaped, 9), expected))
        image.putpixel((0, 0), (31, 80, 110))
        self.assertFalse(runner.matches_rgb(encode(image, 9), expected))

    def test_fallback_uses_the_correct_image_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "manifest.csv").write_bytes(runner.MANIFEST.read_bytes())
            crop = {"id": "test1", "noisy": "noisy.png", "clean": "clean.png"}
            files, pixels = {"id": crop["id"]}, {"id": crop["id"]}
            for key, color in (("noisy", "gray"), ("clean", "white")):
                image = Image.new("RGB", (256, 256), color)
                original = encode(image, 0)
                files[key + "_sha256"] = hashlib.sha256(original).hexdigest()
                pixels[key + "_rgb_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
                (data / crop[key]).write_bytes(original if key == "noisy" else encode(image, 9))

            with patch.object(runner, "rows", side_effect=[[files], [pixels]]):
                self.assertEqual(runner.verify_inputs(data, [crop]), 1)
            (data / crop["clean"]).write_bytes((data / crop["noisy"]).read_bytes())
            with patch.object(runner, "rows", side_effect=[[files], [pixels]]):
                with self.assertRaisesRegex(ValueError, r"test1 \(clean\)"):
                    runner.verify_inputs(data, [crop])
