from pathlib import Path
import re


def find_ptu_folder(hcr_path):
    root = Path(hcr_path).expanduser()
    if not root.is_dir():
        raise ValueError(f'HCR path is not a directory: {root}')
    if root.name.casefold() == 'ptu_treated':
        return root
    candidates = [root / 'PTU_treated', root / '2_aligned_images' / 'PTU_treated']
    matches = [path for path in candidates if path.is_dir()]
    if len(matches) != 1:
        raise ValueError(f'Cannot find a unique PTU_treated folder under: {root}')
    return matches[0]


def discover_images(ptu_folder):
    root = Path(ptu_folder)
    all_files = sorted((path for path in root.rglob('*') if path.is_file()), key=lambda path: path.as_posix().casefold())
    files_by_folder = {}
    for path in all_files:
        files_by_folder.setdefault(path.parent, {})[path.name] = path
    images = []
    for folder in sorted((path for path in root.iterdir() if path.is_dir()), key=lambda path: path.name.casefold()):
        if folder.name.casefold() == 'cfos':
            for sample in sorted((path for path in folder.iterdir() if path.is_dir()), key=lambda path: path.name.casefold()):
                files = files_by_folder.get(sample, {})
                candidates = [files[name] for name in (f'T_{sample.name}_cfos.nrrd', f'T_c{sample.name}_cfos.nrrd') if name in files]
                if len(candidates) == 1:
                    images.append((f'cfos__{sample.name}', [('cfos', candidates[0])]))
                elif candidates:
                    print(f'Skipping {sample}: multiple aligned cfos images match the sample')
                else:
                    print(f'Skipping {sample}: no aligned cfos marker image found')
            continue
        if folder.name.casefold() == 'refbrain':
            continue
        sample_match = re.fullmatch(r'(.+)_(\d+)', folder.name)
        if not sample_match:
            print(f'Skipping {folder}: sample name does not end in a replicate number')
            continue
        pair, replicate = sample_match.groups()
        files = files_by_folder.get(folder, {})
        matching_pairs = []
        for position, character in enumerate(pair):
            if character != '_':
                continue
            markers = (pair[:position], pair[position + 1:])
            selected = []
            for marker in markers:
                names = [f'T_{marker}.nrrd', f'T_{marker}_{replicate}.nrrd']
                names.extend(f'T_{folder.name}_ch{channel}_{marker}.nrrd' for channel in (2, 3))
                candidates = [files[name] for name in names if name in files]
                if len(candidates) != 1:
                    break
                selected.append((marker, candidates[0]))
            if len(selected) == 2:
                matching_pairs.append(selected)
        if len(matching_pairs) == 1:
            images.append((folder.name, matching_pairs[0]))
        elif matching_pairs:
            print(f'Skipping {folder}: multiple marker pairs match its name')
        else:
            print(f'Skipping {folder}: no unambiguous pair of aligned marker NRRDs found')
    return images
