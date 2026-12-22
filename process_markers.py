import argparse
import sys
from pathlib import Path

import nrrd
import numpy as np
import tifffile

from discovery import discover_images, find_average_folder
from storage import save_marker
from thresholding import threshold_image


def positive_integer(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def main():
    parser = argparse.ArgumentParser(description='Threshold skin-removed average HCR marker images.')
    parser.add_argument('--hcr-path', type=Path, required=True, help='HCR root or 3_processed_images_uploaded folder')
    parser.add_argument('--mask-path', type=Path, required=True, help='whole-brain TIFF mask in aligned space')
    parser.add_argument('--output-dir', type=Path, default=Path('marker_output'))
    parser.add_argument('--limit', type=positive_integer, help='process only the first N average marker images')
    correction = parser.add_mutually_exclusive_group()
    correction.add_argument('--depth-correction', action='store_true', help='enable depth brightness correction')
    correction.add_argument('--no-depth-correction', action='store_false', dest='depth_correction', help=argparse.SUPPRESS)
    parser.set_defaults(depth_correction=False)
    args = parser.parse_args()

    try:
        average_folder = find_average_folder(args.hcr_path)
        if not args.mask_path.is_file():
            raise ValueError(f'Whole-brain mask does not exist: {args.mask_path}')
        print(f'Scanning processed-image filenames in {average_folder}', flush=True)
        images = discover_images(average_folder)
        if args.limit:
            images = images[:args.limit]
        if not images:
            raise ValueError('No unambiguous skin-removed average marker images found')
        total_images = len(images)
        print(f'Loading whole-brain mask: {args.mask_path}', flush=True)
        brain_mask = tifffile.imread(args.mask_path) != 0
        if brain_mask.ndim != 3 or not brain_mask.any():
            raise ValueError(f'Whole-brain mask must be a nonempty 3D TIFF, got shape {brain_mask.shape}')
        print(f'Processing {total_images} skin-removed average marker images', flush=True)
        failures = []
        for image_number, (marker, image_path) in enumerate(images, 1):
            label = f'[{image_number}/{total_images}] {marker}'
            print(f'{label}: loading skin-removed average {image_path.suffix[1:].upper()}: {image_path}', flush=True)
            try:
                if (args.output_dir / f'{marker}.crackle').exists() or (args.output_dir / f'{marker}.npy').exists():
                    raise FileExistsError(f'Marker output already exists: {args.output_dir / marker}; choose a new output directory')
                if image_path.suffix.lower() == '.nrrd':
                    image, _ = nrrd.read(str(image_path), index_order='C')
                else:
                    image = tifffile.imread(image_path)
                if image.ndim != 3 or image.shape != brain_mask.shape:
                    raise ValueError(f'Image shape {image.shape} does not match mask ZYX shape {brain_mask.shape}')
                if not np.issubdtype(image.dtype, np.number):
                    raise ValueError('Image must contain numeric values')
                print(f'{label}: applying whole-brain mask and thresholding', flush=True)
                positive_mask, normalized_image = threshold_image(image, brain_mask, depth_correction=args.depth_correction)
                del image
                print(f'{label}: saving and checking Crackle mask and intensity percentages', flush=True)
                save_marker(args.output_dir, marker, positive_mask, normalized_image)
                print(f'{label}: complete ({int(positive_mask.sum())} positive voxels)', flush=True)
            except Exception as error:
                failures.append(f'{marker}: {error}')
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
