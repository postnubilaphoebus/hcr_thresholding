import argparse
import csv
import difflib
import sys
import tempfile
from pathlib import Path

import crackle
import numpy as np
import tifffile

from plots import region_plot_paths, write_region_plots


COLUMNS = [
    "region", "marker", "positive_voxels", "region_voxels", "positive_fraction",
    "scaled_occupancy_score", "relative_peak_percent", "occupancy_rank", "peak_rank",
]


def parse_arguments():
    parser = argparse.ArgumentParser(description="Rank processed markers in registered 3D TIFF region masks")
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory of processed marker files")
    parser.add_argument("--mask-dir", required=True, type=Path, help="Directory of 3D TIFF region masks")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for the table and plots")
    parser.add_argument("--regions", nargs="+", help="Exact mask names without .tif or .tiff; default: all masks")
    parser.add_argument("--top", type=int, default=20, help="Number of markers to show per plot (default: 20)")
    return parser.parse_args()


def find_regions(mask_dir, requested):
    if not mask_dir.is_dir():
        raise ValueError(f"Mask directory does not exist: {mask_dir}")
    paths = sorted(path for path in mask_dir.iterdir() if path.is_file() and path.suffix.casefold() in {".tif", ".tiff"})
    if not paths:
        raise ValueError(f"No TIFF region masks found in {mask_dir}")
    regions = {}
    for path in paths:
        if path.stem in regions:
            raise ValueError(f"Duplicate region name {path.stem!r}: {regions[path.stem]} and {path}")
        regions[path.stem] = path
    if requested is None:
        return regions
    unknown = [name for name in dict.fromkeys(requested) if name not in regions]
    if unknown:
        messages = []
        for name in unknown:
            suggestions = difflib.get_close_matches(name, regions, n=5, cutoff=0.4)
            messages.append(f"{name!r}: suggested exact names: {', '.join(suggestions) if suggestions else 'none'}")
        raise ValueError("Unknown region names; specify exact names without the TIFF extension. " + "; ".join(messages))
    return {name: regions[name] for name in dict.fromkeys(requested)}


def load_region(path):
    try:
        region = tifffile.imread(path)
    except Exception as error:
        raise ValueError(f"Cannot load region mask {path}: {error}") from error
    if region.ndim != 3 or not (np.issubdtype(region.dtype, np.number) or np.issubdtype(region.dtype, np.bool_)):
        raise ValueError(f"Region mask must be a numeric 3D TIFF: {path}")
    if not np.all(np.isfinite(region)):
        raise ValueError(f"Region mask contains non-finite values: {path}")
    region = region != 0
    if not np.any(region):
        raise ValueError(f"Region mask has no nonzero voxels: {path}")
    return region


def load_marker_data(path):
    intensity_path = path.with_suffix(".npy")
    try:
        mask = crackle.decompress(path.read_bytes())
        intensities = np.load(intensity_path, allow_pickle=False)
    except Exception as error:
        raise ValueError(f"Cannot load marker files for {path}: {error}") from error
    if mask.ndim != 3 or not np.all((mask == 0) | (mask == 1)):
        raise ValueError(f"Invalid 3D binary marker mask in {path}")
    if intensities.ndim != 1 or intensities.dtype != np.float32:
        raise ValueError(f"Invalid intensity array in {intensity_path}")
    if len(intensities) != np.count_nonzero(mask):
        raise ValueError(f"Intensity count does not match the mask in {intensity_path}")
    if not np.all(np.isfinite(intensities)) or np.any(intensities < 0) or np.any(intensities > 100):
        raise ValueError(f"Invalid intensity percentages in {intensity_path}")
    return np.ascontiguousarray(mask, dtype=bool), intensities


def assign_ranks(rows, field, rank_field):
    ordered = sorted(rows, key=lambda row: (-row[field], row["marker"]))
    previous_value = None
    rank = 0
    for position, row in enumerate(ordered, 1):
        if previous_value is None or row[field] != previous_value:
            rank = position
        row[rank_field] = rank
        previous_value = row[field]


def measure_region(positive, intensities, packed_path):
    packed = np.memmap(packed_path, dtype=np.uint8, mode="r")
    try:
        positive_flat = positive.ravel(order="C")
        positive_offset = 0
        positive_count = 0
        peak = 0.0
        bytes_per_chunk = 1 << 20
        for byte_start in range(0, len(packed), bytes_per_chunk):
            start = byte_start * 8
            length = min(bytes_per_chunk * 8, positive_flat.size - start)
            positive_chunk = positive_flat[start:start + length]
            count = int(np.count_nonzero(positive_chunk))
            if count:
                byte_end = min(byte_start + bytes_per_chunk, len(packed))
                region_chunk = np.unpackbits(packed[byte_start:byte_end], count=length, bitorder="little")
                selected = region_chunk[positive_chunk].astype(bool, copy=False)
                if np.any(selected):
                    values = intensities[positive_offset:positive_offset + count][selected]
                    positive_count += int(values.size)
                    peak = max(peak, float(np.max(values)))
            positive_offset += count
        return positive_count, peak
    finally:
        packed._mmap.close()


def score_regions(marker_paths, regions):
    rows_by_region = {name: [] for name in regions}
    with tempfile.TemporaryDirectory(prefix="hcr-region-cache-") as cache_dir:
        region_details = {}
        for index, (name, path) in enumerate(regions.items(), 1):
            print(f"[{index}/{len(regions)}] Checking and caching region mask {name}", flush=True)
            mask = load_region(path)
            packed_path = Path(cache_dir) / f"{index}.bin"
            np.packbits(mask.ravel(order="C"), bitorder="little").tofile(packed_path)
            region_details[name] = (mask.shape, int(np.count_nonzero(mask)), packed_path)
            del mask

        for index, path in enumerate(marker_paths, 1):
            print(f"[{index}/{len(marker_paths)}] Loading marker {path.stem} and measuring regions", flush=True)
            positive, intensities = load_marker_data(path)
            for region_name, (shape, region_voxels, packed_path) in region_details.items():
                if positive.shape != shape:
                    raise ValueError(f"Region {region_name} shape {shape} does not match marker {path.stem} shape {positive.shape}; inputs must be registered in the same ZYX space")
                positive_count, peak = measure_region(positive, intensities, packed_path)
                rows_by_region[region_name].append({
                    "region": region_name,
                    "marker": path.stem,
                    "positive_voxels": positive_count,
                    "region_voxels": region_voxels,
                    "positive_fraction": positive_count / region_voxels,
                    "relative_peak_percent": peak,
                })

    all_rows = []
    for name, rows in rows_by_region.items():
        fractions = [row["positive_fraction"] for row in rows]
        minimum, maximum = min(fractions), max(fractions)
        if minimum == maximum:
            print(f"Region {name}: occupancy fractions are identical; scaled scores are 0", flush=True)
        for row in rows:
            row["scaled_occupancy_score"] = (row["positive_fraction"] - minimum) / (maximum - minimum) if maximum != minimum else 0.0
        assign_ranks(rows, "positive_fraction", "occupancy_rank")
        assign_ranks(rows, "relative_peak_percent", "peak_rank")
        all_rows.extend(sorted(rows, key=lambda row: (-row["positive_fraction"], row["marker"])))
    return all_rows


def write_scores(rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / "region_marker_scores.csv"
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}; choose a new output directory")
    with destination.open("x", encoding="utf-8", newline="") as handle:
        try:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        except Exception:
            handle.close()
            destination.unlink(missing_ok=True)
            raise
    print(f"Saved {destination}", flush=True)


def query(arguments):
    if not arguments.input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {arguments.input_dir}")
    if arguments.top < 1:
        raise ValueError("--top must be a positive integer")
    marker_paths = sorted(arguments.input_dir.glob("*.crackle"))
    if not marker_paths:
        raise ValueError(f"No marker files found in {arguments.input_dir}")
    regions = find_regions(arguments.mask_dir, arguments.regions)
    output_paths = [arguments.output_dir / "region_marker_scores.csv", *region_plot_paths(regions, arguments.output_dir).values()]
    existing = [str(path) for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError("Output already exists; choose a new output directory: " + ", ".join(existing))
    rows = score_regions(marker_paths, regions)
    write_scores(rows, arguments.output_dir)
    write_region_plots(rows, arguments.output_dir, top_n=arguments.top)


def main():
    arguments = parse_arguments()
    try:
        query(arguments)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
