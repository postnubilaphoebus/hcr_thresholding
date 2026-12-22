import argparse
import difflib
import sys
from pathlib import Path

import tifffile

from storage import load_marker


def parse_arguments():
    parser = argparse.ArgumentParser(description="Reconstruct marker intensity images as TIFF files")
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory containing processed paper folders")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for reconstructed TIFF files")
    parser.add_argument("--mask", type=Path, help="Optional 3D TIFF region mask in the same ZYX orientation")
    parser.add_argument("markers", nargs="+", help="Exact marker names")
    return parser.parse_args()


def reconstruct(arguments):
    if not arguments.input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {arguments.input_dir}")
    marker_files = sorted(arguments.input_dir.glob("*/*.crackle"))
    available = sorted({path.stem for path in marker_files})
    if not available:
        raise ValueError(f"No marker files found in {arguments.input_dir}")
    missing = [marker for marker in dict.fromkeys(arguments.markers) if marker not in available]
    if missing:
        messages = []
        for marker in missing:
            suggestions = difflib.get_close_matches(marker, available, n=5, cutoff=0.4)
            matches = ", ".join(suggestions) if suggestions else "none"
            messages.append(f"{marker!r}: suggested exact names: {matches}")
        raise ValueError("Marker names must match exactly. " + "; ".join(messages))
    selected = [path for path in marker_files if path.stem in set(arguments.markers)]
    region_mask = None
    if arguments.mask is not None:
        try:
            region_mask = tifffile.imread(arguments.mask)
        except Exception as error:
            raise ValueError(f"Cannot load region mask {arguments.mask}: {error}") from error
        if region_mask.ndim != 3:
            raise ValueError("The region mask must be a 3D TIFF in ZYX orientation")

    for path in selected:
        image = load_marker(path)
        if region_mask is not None and region_mask.shape != image.shape:
            raise ValueError(f"Region mask shape {region_mask.shape} does not match {path}: {image.shape}")

    for index, path in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] Reconstructing {path.parent.name}/{path.stem}", flush=True)
        image = load_marker(path)
        if region_mask is not None:
            image[region_mask == 0] = 0
        destination = arguments.output_dir / path.parent.name / f"{path.stem}.tif"
        destination.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(destination, image, photometric="minisblack")
        print(f"Saved {destination}", flush=True)


def main():
    arguments = parse_arguments()
    try:
        reconstruct(arguments)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
