import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from storage import load_marker
from thresholding import correlation_dimension, threshold_image


class PipelineTests(unittest.TestCase):
    def test_thresholding_and_correlation(self):
        mask = np.ones((10, 20, 20), dtype=bool)
        mask[:, :, :2] = False
        image = np.zeros(mask.shape, dtype=np.float32)
        image[1:3, 5:10, 5:10] = 100
        image[:, :, :2] = 10000
        image[0, 3, 3] = -7
        positive, normalized = threshold_image(image, mask, depth_correction=False)
        self.assertFalse(positive[~mask].any())
        self.assertEqual(int(positive.sum()), 50)
        self.assertEqual(float(normalized.max()), 1.0)
        points = np.random.default_rng(1).normal(size=(200, 3))
        self.assertTrue(np.isfinite(correlation_dimension(points)))

    def test_cli_pipeline_and_reconstruction(self):
        script_dir = Path(__file__).parent
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            processed = root / 'HCR' / '3_processed_images_uploaded'
            folder = processed / 'cort' / 'transformations_average' / 'skin_removed'
            folder.mkdir(parents=True)
            brain_mask = np.ones((10, 20, 20), dtype=np.uint8)
            brain_mask[:, :, :2] = 0
            tifffile.imwrite(root / 'brain.tif', brain_mask, photometric='minisblack')
            volume = np.zeros(brain_mask.shape, dtype=np.uint8)
            volume[1:3, 5:10, 5:10] = 8
            volume[:, :, :2] = 100
            tifffile.imwrite(folder / 'T_AVG_cort.tif', volume, photometric='minisblack')
            output = root / 'results'
            command = [sys.executable, str(script_dir / 'process_markers.py'), '--hcr-path', str(root / 'HCR'), '--mask-path', str(root / 'brain.tif'), '--output-dir', str(output), '--limit', '1']
            process = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertIn('Brightness depth adjustment: disabled', process.stdout)
            self.assertEqual([p.name for p in output.glob('*.crackle')], ['cort.crackle'])
            corrected_command = command.copy()
            corrected_command[corrected_command.index(str(output))] = str(root / 'corrected')
            corrected_command.append('--depth-correction')
            corrected = subprocess.run(corrected_command, capture_output=True, text=True)
            self.assertEqual(corrected.returncode, 0, corrected.stdout + corrected.stderr)
            self.assertIn('dividing slices by a linear 1-to-2 depth profile', corrected.stdout)
            restored = load_marker(output / 'cort.crackle')
            np.testing.assert_array_equal(restored, (volume == 8).astype(np.float32) * 100)
            region = brain_mask.copy()
            region[:2] = 0
            tifffile.imwrite(root / 'region.tif', region, photometric='minisblack')
            command = [sys.executable, str(script_dir / 'reconstruct_marker.py'), '--input-dir', str(output), '--output-dir', str(root / 'reconstructed'), '--mask', str(root / 'region.tif'), 'cort']
            process = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            reconstructed = tifffile.imread(root / 'reconstructed' / 'cort.tif')
            np.testing.assert_array_equal(reconstructed, (volume == 8).astype(np.float32) * region * 100)
            command[-1] = 'cortt'
            process = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('cort', process.stderr)
            process = subprocess.run([sys.executable, str(script_dir / 'process_markers.py')], capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('--hcr-path', process.stderr)
            self.assertIn('--mask-path', process.stderr)


if __name__ == '__main__':
    unittest.main()
