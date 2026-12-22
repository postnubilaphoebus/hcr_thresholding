# HCR average marker thresholding

Install with Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
```

Supply the HCR root or `3_processed_images_uploaded` folder, and a whole-brain TIFF mask registered in the same space:

```bash
python process_markers.py --hcr-path /path/to/HCR --mask-path /path/to/whole_brain_mask.tif --output-dir average_results --limit 3
```

The script selects one average from each marker's `transformations_average/skin_removed` folder. Marker names come from top-level folder names, including any `-hcr` suffix; dated `Uploaded ...` folders are excluded. Omit `--limit` to process all markers. Negative intensities inside the brain are clipped to zero. Large volumes require several GB of RAM.

Depth correction is off by default. Add `--depth-correction` to enable the linear slice correction; it can boost ventral regions too much in some images. It divides TIFF-order slices by factors from 1 to 2; it is not the GCaMP-based, wavelength-specific correction for raw CZI images.

```bash
python reconstruct_marker.py --input-dir average_results --output-dir reconstructed cort agrn
python reconstruct_marker.py --input-dir average_results --output-dir reconstructed --mask /path/to/habenula.tif cort
```

Exact marker names take priority. Unambiguous synonyms resolve with a warning; ambiguous names and unknown names require an exact choice. The bundled offline aliases use the ZFIN [Previous Names](https://zfin.org/downloads/aliases.txt) and [Genetic Markers](https://zfin.org/downloads/genetic_markers.txt) reports downloaded on 22 December 2026. `marker_synonym_sources.tsv` records matched, unmatched, and ambiguous identifiers; unmatched markers remain searchable by their folder names. The optional region mask must already be registered in the same space and have the same ZYX shape and orientation as the supplied brain mask and average images. Nonzero mask pixels are kept. Reconstruction is a float32 TIFF with intensities from 0 to 100; TIFFs do not retain spatial registration metadata. Shape matching alone cannot establish registration or whether a mask covers the intended brain regions.

Each marker has two files: a losslessly verified `.crackle` binary volume and a `.npy` float32 vector. For each positive voxel, in increasing C-order flattened ZYX index (`(z * Y + y) * X + x`), the vector holds its depth-corrected intensity as a percentage of the maximum within the supplied brain mask. Other voxels reconstruct as zero. Existing output pairs are not overwritten. Use a new output directory for averages; outputs from the older specimen-based script use a different layout.

Thresholding adapts [`tune_final.py`](https://github.com/postnubilaphoebus/hcr_thresholding) (local source commit `1ac2e7cbedbb875a5b9a9e84630b68af84a12e11`): masked Otsu, followed when needed by the correlation-dimension sweep. The dimension calculation samples voxels for memory efficiency; constant images yield no positives and a failed dimension sweep falls back to Otsu. As in the original rule, a broad Otsu foreground with at most 1,000 voxels above 100/255 yields an empty mask.
