import os
import tempfile
from pathlib import Path

import crackle
import numpy as np


def save_marker(output_dir, paper, marker, positive_mask, normalized_image):
    mask = np.asarray(positive_mask)
    image = np.asarray(normalized_image)
    if mask.ndim != 3 or image.shape != mask.shape:
        raise ValueError("The positive mask and intensity image must have the same 3D shape")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("The positive mask must contain only 0 and 1")
    if not np.all(np.isfinite(image)) or np.any(image < 0) or np.any(image > 1):
        raise ValueError("The normalized intensity image must contain finite values from 0 to 1")
    for name in (paper, marker):
        if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
            raise ValueError(f"Invalid paper or marker name: {name!r}")

    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    compressed = crackle.compress(mask, allow_pins=False, markov_model_order=0)
    decoded = crackle.decompress(compressed)
    if decoded.shape != mask.shape or not np.array_equal(decoded, mask):
        raise ValueError("Crackle failed to reproduce the positive mask exactly")
    intensities = np.asarray(image.ravel(order="C")[mask.ravel(order="C").astype(bool)] * 100, dtype=np.float32)

    directory = Path(output_dir) / paper
    directory.mkdir(parents=True, exist_ok=True)
    mask_path = directory / f"{marker}.crackle"
    intensity_path = directory / f"{marker}.npy"
    if mask_path.exists() or intensity_path.exists():
        raise FileExistsError(f"Marker output already exists: {directory / marker}; choose a new output directory")
    temporary_paths = []
    try:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as mask_file:
            temporary_paths.append(Path(mask_file.name))
            mask_file.write(compressed)
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as intensity_file:
            temporary_paths.append(Path(intensity_file.name))
            np.save(intensity_file, intensities, allow_pickle=False)
        os.replace(temporary_paths[1], intensity_path)
        os.replace(temporary_paths[0], mask_path)
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)


def load_marker(mask_path):
    mask_path = Path(mask_path)
    intensity_path = mask_path.with_suffix(".npy")
    try:
        mask = crackle.decompress(mask_path.read_bytes())
        intensities = np.load(intensity_path, allow_pickle=False)
    except Exception as error:
        raise ValueError(f"Cannot load marker files for {mask_path}: {error}") from error
    if mask.ndim != 3 or not np.all((mask == 0) | (mask == 1)):
        raise ValueError(f"Invalid 3D binary mask in {mask_path}")
    if intensities.ndim != 1 or intensities.dtype != np.float32:
        raise ValueError(f"Invalid intensity array in {intensity_path}")
    if len(intensities) != np.count_nonzero(mask):
        raise ValueError(f"Intensity count does not match the mask in {intensity_path}")
    if not np.all(np.isfinite(intensities)) or np.any(intensities < 0) or np.any(intensities > 100):
        raise ValueError(f"Invalid intensity percentages in {intensity_path}")
    image = np.zeros(mask.shape, dtype=np.float32)
    image.ravel(order="C")[mask.ravel(order="C").astype(bool)] = intensities
    return image
