import argparse
import sys
from pathlib import Path

import nrrd
import numpy as np
import tifffile

from discovery import discover_images, find_ptu_folder
from storage import save_marker
from thresholding import threshold_image


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def main():
    parser = argparse.ArgumentParser(description='Threshold aligned PTU-treated HCR marker images.')
    parser.add_argument('--hcr-path', type=Path, required=True, help='HCR root, aligned-images folder, or PTU_treated folder')
    parser.add_argument('--mask-path', type=Path, required=True, help='whole-brain TIFF mask in aligned space')
    parser.add_argument('--output-dir', type=Path, default=Path('marker_output'))
    parser.add_argument('--limit', type=positive_integer, help='process only the first N specimen folders')
    parser.add_argument('--no-depth-correction', action='store_true', help='disable depth brightness correction')
    args = parser.parse_args()

    try:
        ptu_folder = find_ptu_folder(args.hcr_path)
        if not args.mask_path.is_file():
            raise ValueError(f'Whole-brain mask does not exist: {args.mask_path}')
        print(f'Scanning all PTU-treated specimen filenames in {ptu_folder}', flush=True)
        papers = discover_images(ptu_folder)
        if args.limit:
            papers = papers[:args.limit]
        if not papers:
            raise ValueError('No single-marker aligned NRRD files found in PTU_treated')
        total_images = sum(len(images) for _, images in papers)
        print(f'Loading whole-brain mask: {args.mask_path}', flush=True)
        brain_mask = tifffile.imread(args.mask_path) != 0
        if brain_mask.ndim != 3 or not brain_mask.any():
            raise ValueError(f'Whole-brain mask must be a nonempty 3D TIFF, got shape {brain_mask.shape}')
        print(f'Processing {total_images} marker images across {len(papers)} specimen folders', flush=True)
        image_number = 0
        failures = []
        for paper_number, (paper, images) in enumerate(papers, 1):
            for marker, image_path in images:
                image_number += 1
                label = f'[{image_number}/{total_images}; specimen {paper_number}/{len(papers)}] {paper}/{marker}'
                print(f'{label}: loading single-marker NRRD', flush=True)
                try:
                    marker_output = args.output_dir / paper / marker
                    if (args.output_dir / paper / f'{marker}.crackle').exists() or (args.output_dir / paper / f'{marker}.npy').exists():
                        raise FileExistsError(f'Marker output already exists: {marker_output}; choose a new output directory')
                    image, _ = nrrd.read(str(image_path), index_order='C')
                    if image.ndim != 3 or image.shape != brain_mask.shape:
                        raise ValueError(f'Image shape {image.shape} does not match mask ZYX shape {brain_mask.shape}')
                    if not np.issubdtype(image.dtype, np.number):
                        raise ValueError('Image must contain numeric values')
                    print(f'{label}: applying whole-brain mask and thresholding', flush=True)
                    positive_mask, normalized_image = threshold_image(image, brain_mask, depth_correction=not args.no_depth_correction)
                    del image
                    print(f'{label}: saving and checking Crackle mask and intensity percentages', flush=True)
                    save_marker(args.output_dir, paper, marker, positive_mask, normalized_image)
                    print(f'{label}: complete ({int(positive_mask.sum())} positive voxels)', flush=True)
                except Exception as error:
                    failures.append(f'{paper}/{marker}: {error}')
                    print(f'{label}: ERROR: {error}', file=sys.stderr, flush=True)
        print(f'Finished {total_images - len(failures)}/{total_images} images', flush=True)
        if failures:
            print('\n'.join(failures), file=sys.stderr)
            return 1
        return 0
    except (ValueError, OSError) as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
