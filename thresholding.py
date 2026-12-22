import numpy as np
import skdim
from skimage.filters import threshold_otsu


def correlation_dimension(coords, max_points=5000, random_seed=0):
    if len(coords) < 70:
        return np.nan
    if len(coords) > max_points:
        random = np.random.default_rng(random_seed)
        coords = coords[random.choice(len(coords), max_points, replace=False)]
    try:
        dimension = float(skdim.id.CorrInt(k1=10, k2=60).fit(coords).dimension_)
    except (ValueError, RuntimeError, FloatingPointError, ZeroDivisionError):
        return np.nan
    return dimension if np.isfinite(dimension) else np.nan


def find_threshold(threshold_image, brain_mask, random_seed=0, max_sample_voxels=2000000):
    histogram = np.zeros(256, dtype=np.int64)
    for image_slice, mask_slice in zip(threshold_image, brain_mask):
        histogram += np.bincount(image_slice[mask_slice], minlength=256)
    if np.count_nonzero(histogram) <= 1:
        print('  Thresholding: constant brain intensity; no positive voxels', flush=True)
        return None
    print('  Thresholding: computing Otsu threshold within the brain mask', flush=True)
    otsu = int(threshold_otsu(hist=histogram))
    positive_fraction = histogram[otsu + 1:].sum() / histogram.sum()
    if positive_fraction <= 0.1:
        print(f'  Otsu threshold: {otsu}; positive brain fraction: {positive_fraction:.3f}', flush=True)
        return otsu
    if histogram[101:].sum() <= 1000:
        print('  Thresholding: fewer than 1001 bright brain voxels; no positive voxels', flush=True)
        return None
    print(f'  Otsu positive brain fraction {positive_fraction:.3f} exceeds 0.1; evaluating correlation dimension', flush=True)
    random = np.random.default_rng(random_seed)
    sample_size = min(max_sample_voxels, threshold_image.size)
    sampled_indices = random.choice(threshold_image.size, sample_size, replace=False)
    valid = brain_mask.flat[sampled_indices]
    sampled_indices = sampled_indices[valid]
    sampled_values = threshold_image.flat[sampled_indices]
    best_threshold = None
    best_dimension = np.inf
    for threshold in range(1, 100):
        if threshold == 1 or threshold % 10 == 0 or threshold == 99:
            print(f'  Correlation dimension: testing threshold {threshold}/99', flush=True)
        selected_indices = sampled_indices[sampled_values > threshold]
        if len(selected_indices) > 5000:
            selected_indices = random.choice(selected_indices, 5000, replace=False)
        if len(selected_indices) < 70:
            continue
        coords = np.column_stack(np.unravel_index(selected_indices, threshold_image.shape)).astype(np.float64)
        dimension = correlation_dimension(coords, random_seed=random_seed)
        if np.isfinite(dimension) and dimension < best_dimension:
            best_dimension = dimension
            best_threshold = threshold
    if best_threshold is None:
        print(f'  Correlation dimension unavailable; using Otsu threshold {otsu}', flush=True)
        return otsu
    print(f'  Correlation dimension threshold: {best_threshold} (dimension {best_dimension:.3f})', flush=True)
    return best_threshold


def threshold_image(image_zyx, brain_mask, depth_correction=True):
    image = np.asarray(image_zyx)
    mask = np.asarray(brain_mask, dtype=bool)
    if image.ndim != 3 or image.shape != mask.shape:
        raise ValueError(f'Image and brain mask must be matching 3D ZYX volumes; got {image.shape} and {mask.shape}')
    if not mask.any():
        raise ValueError('Brain mask is empty')
    if not np.issubdtype(image.dtype, np.number):
        raise ValueError('Image must contain numeric intensities')
    print('  Brightness depth adjustment: ' + ('dividing slices by a linear 1-to-2 depth profile' if depth_correction else 'disabled'), flush=True)
    factors = np.linspace(1.0, 2.0, image.shape[0]) if depth_correction else np.ones(image.shape[0])
    corrected = np.empty(image.shape, dtype=np.float32)
    minimum = np.inf
    maximum = -np.inf
    negative_voxels = 0
    for z, factor in enumerate(factors):
        image_slice = image[z].astype(np.float32)
        negative_voxels += int(np.count_nonzero(image_slice[mask[z]] < 0))
        np.maximum(image_slice, 0, out=image_slice)
        corrected[z] = image_slice / factor
        valid_values = corrected[z][mask[z]]
        if valid_values.size:
            if not np.isfinite(valid_values).all():
                raise ValueError('Image contains non-finite intensities inside the brain mask')
            minimum = min(minimum, float(valid_values.min()))
            maximum = max(maximum, float(valid_values.max()))
    if negative_voxels:
        print(f'  Clipped {negative_voxels} negative brain voxels to zero', flush=True)
    if maximum <= minimum or maximum <= 0:
        print('  Thresholding: constant or zero brain intensity; no positive voxels', flush=True)
        return np.zeros(image.shape, dtype=bool), np.zeros(image.shape, dtype=np.float32)
    scaled = np.zeros(image.shape, dtype=np.uint8)
    scale = 255.0 / (maximum - minimum)
    for z in range(image.shape[0]):
        valid_values = corrected[z][mask[z]]
        scaled[z][mask[z]] = np.clip((valid_values - minimum) * scale, 0, 255).astype(np.uint8)
        corrected[z][mask[z]] = valid_values / maximum
        corrected[z][~mask[z]] = 0
    threshold = find_threshold(scaled, mask)
    if threshold is None:
        positive = np.zeros(image.shape, dtype=bool)
    else:
        positive = (scaled > threshold) & mask
    return positive, corrected
