import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import nrrd
import numpy as np
import tifffile

from discovery import discover_images
from storage import load_marker, save_marker
from thresholding import correlation_dimension, threshold_image


class PipelineTests(unittest.TestCase):
    def test_roundtrip_masks_and_intensities(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index, mask in enumerate((np.zeros((4, 5, 6), bool), np.ones((4, 5, 6), bool), np.random.default_rng(1).random((4, 5, 6)) > 0.7)):
                image = np.random.default_rng(index).random(mask.shape).astype(np.float32)
                save_marker(root, 'sample', str(index), np.asfortranarray(mask), image)
                result = load_marker(root / 'sample' / f'{index}.crackle')
                np.testing.assert_array_equal(result[~mask], 0)
                np.testing.assert_allclose(result[mask], image[mask] * 100)
                with self.assertRaises(FileExistsError):
                    save_marker(root, 'sample', str(index), mask, image)

    def test_discovery_rules(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'PTU_treated'
            for relative in ('agrn_alh1a2_3/T_agrn.nrrd', 'agrn_alh1a2_3/T_alh1a2.nrrd', 'agrn_alh1a2_3/T_gcamp_agrn_alh1a2_3.nrrd', 'si_dkey-237h12.3_fox_1/T_si_dkey-237h12.3.nrrd', 'si_dkey-237h12.3_fox_1/T_fox.nrrd', 'sst2.1_sstr1a_1/T_sst2.1_sstr1a_1_ch2_sstr1a.nrrd', 'sst2.1_sstr1a_1/T_sst2.1_sstr1a_1_ch3_sst2.1.nrrd', 'cfos/cfos_22_deg_3/T_cfos_22_deg_3_cfos.nrrd', 'cfos/cfos_22_deg_3/T_cfos_22_deg_2_cfos.nrrd'):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            found = {paper: {marker for marker, _ in images} for paper, images in discover_images(root)}
            self.assertEqual(found['agrn_alh1a2_3'], {'agrn', 'alh1a2'})
            self.assertEqual(found['si_dkey-237h12.3_fox_1'], {'si_dkey-237h12.3', 'fox'})
            self.assertEqual(found['sst2.1_sstr1a_1'], {'sst2.1', 'sstr1a'})
            self.assertEqual(found['cfos__cfos_22_deg_3'], {'cfos'})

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
            folder = root / 'HCR' / '2_aligned_images' / 'PTU_treated' / 'agrn_alh1a2_3'
            folder.mkdir(parents=True)
            brain_mask = np.ones((10, 20, 20), dtype=np.uint8)
            brain_mask[:, :, :2] = 0
            tifffile.imwrite(root / 'brain.tif', brain_mask, photometric='minisblack')
            volume = np.zeros(brain_mask.shape, dtype=np.float32)
            volume[1:3, 5:10, 5:10] = 8
            volume[:, :, :2] = 100
            for marker in ('agrn', 'alh1a2'):
                nrrd.write(str(folder / f'T_{marker}.nrrd'), volume, index_order='C')
            (folder / 'T_gcamp_agrn_alh1a2_3.nrrd').write_bytes(b'not a nrrd')
            output = root / 'results'
            command = [sys.executable, str(script_dir / 'process_markers.py'), '--hcr-path', str(root / 'HCR'), '--mask-path', str(root / 'brain.tif'), '--output-dir', str(output), '--limit', '1', '--no-depth-correction']
            process = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            self.assertEqual(len(list(output.rglob('*.crackle'))), 2)
            region = brain_mask.copy()
            region[:2] = 0
            tifffile.imwrite(root / 'region.tif', region, photometric='minisblack')
            command = [sys.executable, str(script_dir / 'reconstruct_marker.py'), '--input-dir', str(output), '--output-dir', str(root / 'reconstructed'), '--mask', str(root / 'region.tif'), 'agrn']
            process = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            restored = tifffile.imread(root / 'reconstructed' / folder.name / 'agrn.tif')
            np.testing.assert_array_equal(restored, (volume == 8).astype(np.float32) * region * 100)
            command[-1] = 'agrnn'
            process = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('agrn', process.stderr)
            process = subprocess.run([sys.executable, str(script_dir / 'process_markers.py')], capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn('--hcr-path', process.stderr)
            self.assertIn('--mask-path', process.stderr)


if __name__ == '__main__':
    unittest.main()
