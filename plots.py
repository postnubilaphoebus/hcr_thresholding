import hashlib
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt


def region_plot_name(region):
    slug = re.sub(r'[^A-Za-z0-9_-]+', '_', region).strip('_-')[:80] or 'region'
    digest = hashlib.sha256(region.encode('utf-8')).hexdigest()[:12]
    return f'{slug}_{digest}.png'


def region_plot_paths(regions, output_dir):
    output_dir = Path(output_dir)
    paths = {}
    names = set()
    for region in sorted(set(map(str, regions)), key=lambda value: (value.casefold(), value)):
        filename = region_plot_name(region)
        base = Path(filename).stem
        suffix = 2
        while filename.casefold() in names:
            filename = f'{base}_{suffix}.png'
            suffix += 1
        names.add(filename.casefold())
        paths[region] = output_dir / filename
    return paths


def write_region_plots(rows, output_dir, top_n=20):
    if top_n < 1:
        raise ValueError('top_n must be at least 1')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    regions = {}
    for row in rows:
        regions.setdefault(str(row['region']), []).append(row)

    written_paths = []
    paths = region_plot_paths(regions, output_dir)
    existing = [path for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(f'Plot already exists: {existing[0]}')
    for region, path in paths.items():
        region_rows = regions[region]
        panels = [
            ('Positive volume', 'Positive voxels (% of region)', 'positive_fraction', 100, '#2563a6'),
            ('Regional peak', "Peak (% of marker's own image maximum)", 'relative_peak_percent', 1, '#a35170'),
        ]
        height = max(3.5, 1.8 + 0.32 * min(top_n, len(region_rows)))
        figure, axes = plt.subplots(1, 2, figsize=(16, height), layout='constrained')
        for axis, (title, xlabel, field, scale, color) in zip(axes, panels):
            selected = sorted(region_rows, key=lambda row: (-float(row[field]), str(row['marker']).casefold(), str(row['marker'])))[:top_n]
            values = [float(row[field]) * scale for row in selected]
            bars = axis.barh([str(row['marker']) for row in selected], values, color=color)
            axis.invert_yaxis()
            maximum = max(values, default=0)
            axis_limit = min(100, maximum * 1.15) if field == 'positive_fraction' and maximum > 0 else (1 if field == 'positive_fraction' else 100)
            axis.set_xlim(0, axis_limit)
            for bar, value in zip(bars, values):
                inside = value >= axis_limit * 0.89
                position = value - axis_limit * 0.015 if inside else value + axis_limit * 0.01
                axis.text(position, bar.get_y() + bar.get_height() / 2, f'{value:.3g}%', va='center', ha='right' if inside else 'left', color='white' if inside else 'black', fontsize=8)
            axis.set_title(title)
            axis.set_xlabel(xlabel)
            axis.grid(axis='x', alpha=0.25)
            axis.set_axisbelow(True)
        figure.suptitle(f'{region} — top {min(top_n, len(region_rows))} markers per metric')
        try:
            with path.open('xb') as plot_file:
                try:
                    figure.savefig(plot_file, format='png', dpi=150)
                except Exception:
                    path.unlink(missing_ok=True)
                    raise
        finally:
            plt.close(figure)
        written_paths.append(path)
        print(f'Wrote region plot: {path}', flush=True)
    return written_paths
