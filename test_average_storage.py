import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import crackle
import numpy as np
import tifffile

from storage import load_marker, save_marker
from reconstruct_marker import load_aliases, resolve_markers


class AverageStorageTests(unittest.TestCase):
    def test_bundled_zfin_aliases(self):
        aliases = load_aliases()
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(resolve_markers(["sst6.1", "slc6a9"], ["cort", "glyt1"], aliases), {"cort", "glyt1"})
        self.assertIn("Warning", output.getvalue())
        with self.assertRaisesRegex(ValueError, "ambiguous alias"):
            resolve_markers(["cck"], ["ccka", "ccka-hcr"], aliases)

    def make_script(self, root, aliases):
        directory = root / "scripts"
        directory.mkdir()
        for name in ("reconstruct_marker.py", "storage.py"):
            shutil.copyfile(Path(__file__).parent / name, directory / name)
        (directory / "marker_aliases.json").write_text(json.dumps(aliases), encoding="utf-8")
        return directory / "reconstruct_marker.py"

    def test_round_trip_flat_files_and_reconstruction_with_region_mask(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            results = root / "results"
            mask = np.zeros((3, 4, 5), dtype=np.uint8)
            mask[0, 0, 1] = 1
            mask[2, 1, 4] = 1
            image = np.zeros(mask.shape, dtype=np.float32)
            image[0, 0, 1] = 0.25
            image[2, 1, 4] = 0.8
            save_marker(results, "cort", mask, image)
            np.testing.assert_array_equal(crackle.decompress((results / "cort.crackle").read_bytes()), mask)
            np.testing.assert_allclose(np.load(results / "cort.npy"), [25, 80])
            np.testing.assert_allclose(load_marker(results / "cort.crackle"), image * 100)
            with self.assertRaises(FileExistsError):
                save_marker(results, "cort", mask, image)
            region = np.ones(mask.shape, dtype=np.uint8)
            region[2, 1, 4] = 0
            tifffile.imwrite(root / "region.tif", region, photometric="minisblack")
            destination = root / "reconstructed"
            script = self.make_script(root, {"cort": ["synthetic_alias"]})
            process = subprocess.run(
                [sys.executable, str(script),
                 "--input-dir", str(results), "--output-dir", str(destination),
                 "--mask", str(root / "region.tif"), "SYNTHETIC_ALIAS"],
                capture_output=True, text=True,
            )
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertIn("resolved to 'cort'", process.stdout)
            np.testing.assert_allclose(tifffile.imread(destination / "cort.tif"), image * region * 100)

    def test_fuzzy_suggestion_and_no_nested_marker_discovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = np.ones((2, 2, 2), dtype=np.uint8)
            save_marker(root, "cort", mask, mask)
            save_marker(root / "nested", "other", mask, mask)
            script = self.make_script(root, {})
            base = [sys.executable, str(script), "--input-dir", str(root), "--output-dir", str(root / "output")]
            fuzzy = subprocess.run(base + ["cor"], capture_output=True, text=True)
            self.assertNotEqual(fuzzy.returncode, 0)
            self.assertIn("suggested exact names: cort", fuzzy.stderr)
            nested = subprocess.run(base + ["other"], capture_output=True, text=True)
            self.assertNotEqual(nested.returncode, 0)
            self.assertIn("Marker names must match exactly", nested.stderr)

    def test_exact_name_priority_and_ambiguous_aliases(self):
        available = ["marker_a", "marker_b"]
        aliases = {"marker_a": ["shared"], "marker_b": ["shared", "marker_a"]}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(resolve_markers(["marker_a"], available, aliases), {"marker_a"})
        self.assertEqual(output.getvalue(), "")
        with self.assertRaisesRegex(ValueError, "ambiguous alias.*marker_a, marker_b"):
            resolve_markers(["shared"], available, aliases)
        with self.assertRaisesRegex(ValueError, "ambiguous alias.*marker_a, marker_b"):
            resolve_markers(["MARKER_A"], available, aliases)
        with contextlib.redirect_stdout(output):
            self.assertEqual(resolve_markers(["MARKER_B"], available, aliases), {"marker_b"})
        self.assertIn("resolved to 'marker_b'", output.getvalue())


if __name__ == "__main__":
    unittest.main()
