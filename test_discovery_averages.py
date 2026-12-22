from pathlib import Path
from tempfile import TemporaryDirectory
import contextlib
import io
import unittest

from discovery import discover_images, find_average_folder


class AverageDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name) / '3_processed_images_uploaded'
        self.root.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def add_image(self, folder, name):
        target = self.root / folder / 'transformations_average' / 'skin_removed' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
        return target

    def test_folder_names_define_markers_and_known_filename_exceptions(self):
        first = self.add_image('satb2', 'T_AVG_sat2b.tif')
        second = self.add_image('cyp19a1b-hcr', 'T__AVG_cyp19a1b-hcr.tif')
        third = self.add_image('cdk1-hcr', 'T_AVG_cdk1_1.tif')
        self.add_image('Uploaded 03-11-2022/adarb2', 'T_AVG_adarb2.tif')
        self.add_image('satb2', '.DS_Store')
        self.add_image('satb2', 'T_individual.tif')
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(dict(discover_images(self.root)), {'satb2': first, 'cyp19a1b-hcr': second, 'cdk1-hcr': third})
        self.assertIn('known typo', output.getvalue())

    def test_dated_upload_is_ignored_when_main_folder_exists(self):
        first = self.add_image('p27-hcr', 'T_AVG_p27-hcr.tif')
        second = self.add_image('Uploaded 05-10-2022/p27-hcr', 'T_AVG_p27-hcr.tif')
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = discover_images(self.root)
        self.assertEqual(result, [('p27-hcr', first)])
        self.assertNotIn(str(second), output.getvalue())

    def test_uploads_without_main_folder_are_skipped(self):
        self.add_image('Uploaded A/p27-hcr', 'T_AVG_p27-hcr.tif')
        self.add_image('Uploaded B/p27-hcr', 'T_AVG_p27-hcr.tif')
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = discover_images(self.root)
        self.assertEqual(result, [])
        self.assertEqual(output.getvalue(), '')

    def test_multiple_candidates_in_same_folder_are_skipped(self):
        self.add_image('cort', 'T_AVG_cort.tif')
        self.add_image('cort', 'T_AVG_cort.tiff')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(discover_images(self.root), [])

    def test_find_processed_folder(self):
        self.assertEqual(find_average_folder(self.root), self.root)
        self.assertEqual(find_average_folder(self.root.parent), self.root)
        with self.assertRaises(ValueError):
            find_average_folder(self.root / 'missing')


if __name__ == '__main__':
    unittest.main()
