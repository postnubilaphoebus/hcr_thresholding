from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re


def find_average_folder(hcr_path):
    root = Path(hcr_path).expanduser()
    if not root.is_dir():
        raise ValueError(f'HCR path is not a directory: {root}')
    if root.name.casefold() == '3_processed_images_uploaded':
        return root
    candidate = root / '3_processed_images_uploaded'
    if candidate.is_dir():
        return candidate
    raise ValueError(f'Cannot find 3_processed_images_uploaded under: {root}')


def discover_images(average_folder):
    root = Path(average_folder)
    if not root.is_dir():
        raise ValueError(f'Processed images path is not a directory: {root}')
    marker_folders = []
    for folder in sorted((path for path in root.iterdir() if path.is_dir()), key=lambda path: path.name.casefold()):
        if not folder.name.casefold().startswith('uploaded '):
            marker_folders.append(folder)
    def scan_folder(folder):
        skin_folder = folder / 'transformations_average' / 'skin_removed'
        if not skin_folder.is_dir():
            return folder, None
        return folder, sorted((path for path in skin_folder.iterdir() if path.is_file() and path.suffix.casefold() in ('.tif', '.tiff', '.nrrd') and re.match(r'^T_+AVG_', path.stem, re.IGNORECASE)), key=lambda path: path.name.casefold())

    with ThreadPoolExecutor(max_workers=16) as executor:
        scanned_folders = list(executor.map(scan_folder, marker_folders))
    candidates_by_marker = {}
    for folder, images in scanned_folders:
        if images is None:
            print(f'Skipping {folder}: no transformations_average/skin_removed folder')
            continue
        if not images:
            print(f'Skipping {folder}: no skin-removed average image found')
        for path in images:
            if folder.name.casefold() == 'satb2' and path.stem.casefold() == 't_avg_sat2b':
                print(f'Using {path} as marker satb2 (the filename contains a known typo)')
            candidates_by_marker.setdefault(folder.name.casefold(), []).append((folder.name, path))
    selected = []
    for marker_key, candidates in sorted(candidates_by_marker.items()):
        if len(candidates) != 1:
            print(f'Skipping {marker_key}: multiple skin-removed average images found: ' + ', '.join(str(path) for _, path in candidates))
            continue
        selected.append(candidates[0])
    return selected
