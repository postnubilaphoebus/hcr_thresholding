import argparse
import difflib
import json
import sys
from pathlib import Path

import tifffile

from storage import load_marker


def parse_arguments():
    parser = argparse.ArgumentParser(description="Reconstruct marker intensity images as TIFF files")
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory containing processed marker files")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for reconstructed TIFF files")
    parser.add_argument("--mask", type=Path, help="Optional 3D TIFF region mask in the same ZYX orientation")
    parser.add_argument("markers", nargs="+", help="Exact marker names")
    return parser.parse_args()


def load_aliases():
    aliases_path = Path(__file__).with_name("marker_aliases.json")
    try:
        aliases = json.loads(aliases_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot load marker aliases from {aliases_path}: {error}") from error
    if not isinstance(aliases, dict) or any(
        not isinstance(marker, str)
        or not isinstance(names, list)
        or any(not isinstance(name, str) or not name for name in names)
        for marker, names in aliases.items()
    ):
        raise ValueError(f"Invalid marker aliases in {aliases_path}")
    return aliases


def resolve_markers(requested, available, aliases):
    available_set = set(available)
    alias_matches = {}
    for marker in available:
        for alias in [marker, *aliases.get(marker, [])]:
            alias_matches.setdefault(alias.casefold(), set()).add(marker)
    resolved = []
    errors = []
    for marker in dict.fromkeys(requested):
        if marker in available_set:
            resolved.append(marker)
            continue
        matches = sorted(alias_matches.get(marker.casefold(), set()))
        if len(matches) == 1:
            print(f"Warning: marker alias {marker!r} resolved to {matches[0]!r}", flush=True)
            resolved.append(matches[0])
        elif len(matches) > 1:
            errors.append(f"{marker!r}: ambiguous alias; specify an exact marker name: {', '.join(matches)}")
        else:
            suggestions = difflib.get_close_matches(marker, available, n=5, cutoff=0.4)
            names = ", ".join(suggestions) if suggestions else "none"
            errors.append(f"{marker!r}: suggested exact names: {names}")
    if errors:
        raise ValueError("Marker names must match exactly or be unambiguous aliases. " + "; ".join(errors))
    return set(resolved)


def reconstruct(arguments):
    if not arguments.input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {arguments.input_dir}")
    marker_files = sorted(arguments.input_dir.glob("*.crackle"))
    available = sorted({path.stem for path in marker_files})
    if not available:
        raise ValueError(f"No marker files found in {arguments.input_dir}")
    resolved = resolve_markers(arguments.markers, available, load_aliases())
    selected = [path for path in marker_files if path.stem in resolved]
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
        print(f"[{index}/{len(selected)}] Reconstructing {path.stem}", flush=True)
        image = load_marker(path)
        if region_mask is not None:
            image[region_mask == 0] = 0
        destination = arguments.output_dir / f"{path.stem}.tif"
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
