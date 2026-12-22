# HCR marker database

```bash
python -m pip install -r requirements.txt

python process_markers.py --hcr-path /path/to/HCR --mask-path /path/to/brain.tif --output-dir average_results --limit 3

python query_regions.py --input-dir average_results --mask-dir /path/to/region_masks --output-dir region_results
python query_regions.py --input-dir average_results --mask-dir /path/to/region_masks --output-dir selected_regions --regions habenula pallium

python reconstruct_marker.py --input-dir average_results --output-dir reconstructed cort agrn
python reconstruct_marker.py --input-dir average_results --output-dir reconstructed --mask /path/to/habenula.tif cort
```

Processing selects top-level `transformations_average/skin_removed` images; dated `Uploaded ...` folders are excluded. Omit `--limit` to process all markers. Add `--depth-correction` to enable the optional linear correction; it may overboost ventral regions. Processing needs several GB of RAM.

Region queries use all TIFF masks in the supplied folder unless `--regions` selects exact filenames without extensions. The CSV ranks markers per region by the fraction of region voxels that passed the threshold and by the highest threshold-positive intensity. It also gives an occupancy score scaled between the minimum and maximum across the available markers, separately for each region. When all markers have identical occupancy, scaled scores are zero. The figures show the top markers for each measure; `--top` changes how many are shown. Existing result files are not overwritten; masks are temporarily cached in packed form.

Intensities are percentages of **each marker's own maximum** in the processing brain mask. Regional peaks therefore describe relative intensity, not calibrated absolute expression across markers. The database does not retain subthreshold intensities. Occupancy depends on the threshold; the scaled score changes when markers are added or removed.

Masks must be nonempty 3D TIFFs registered to the same space and ZYX orientation as the marker images. Matching shapes alone cannot prove registration. The whole region-mask volume is used as the occupancy denominator, so use regions contained within the processing brain mask.

Each marker has a binary `.crackle` volume and a `.npy` vector of positive-voxel intensities, ordered by C-order flattened ZYX index. Reconstruction accepts exact names or unambiguous aliases, with a warning for aliases. Aliases come from ZFIN's [Previous Names](https://zfin.org/downloads/aliases.txt) and [Genetic Markers](https://zfin.org/downloads/genetic_markers.txt) reports; `marker_synonym_sources.tsv` records match status. Use a new output directory for average images; old specimen-based outputs use a different layout.
