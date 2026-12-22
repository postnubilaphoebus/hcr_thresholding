# HCR marker thresholding

Install with Python 3.10 or later:

```bash
python -m pip install -r requirements.txt
```

Process the PTU-treated aligned images, supplying the HCR root, `2_aligned_images`, or `PTU_treated`, and a whole-brain TIFF mask in aligned space:

```bash
python process_markers.py --hcr-path /path/to/HCR --mask-path /path/to/HCR_skinning_mask_no_eyes.tif --output-dir results --limit 3
```

Omit `--limit` to process all specimen folders. The scan selects aligned single-marker NRRDs by specimen and marker names, including the observed channel and c-fos naming exceptions; ambiguous or TIFF-only folders are reported and skipped. Negative intensities inside the brain are clipped to zero. Large volumes require several GB of RAM. Add `--no-depth-correction` to disable the default linear slice correction; this correction can boost ventral regions too much in some images. It divides TIFF-order slices by factors from 1 to 2; it is not the GCaMP-based, wavelength-specific correction for raw CZI images.

```bash
python reconstruct_marker.py --input-dir results --output-dir reconstructed agrn alh1a2
python reconstruct_marker.py --input-dir results --output-dir reconstructed --mask /path/to/habenula.tif agrn
```

Names must match exactly; every matching specimen is reconstructed. The optional region mask must already be registered in the same space and have the same ZYX shape and orientation as the brain mask and aligned images. Nonzero mask pixels are kept. Reconstruction is a float32 TIFF with intensities from 0 to 100; TIFFs do not retain spatial registration metadata.

Each specimen/marker has two files: a losslessly verified `.crackle` binary volume and a `.npy` float32 vector. For each positive voxel, in increasing C-order flattened ZYX index (`(z * Y + y) * X + x`), the vector holds its depth-corrected intensity as a percentage of the maximum within the whole-brain mask. Other voxels reconstruct as zero. Existing output pairs are not overwritten.

Thresholding adapts [`tune_final.py`](https://github.com/postnubilaphoebus/hcr_thresholding) (local source commit `1ac2e7cbedbb875a5b9a9e84630b68af84a12e11`): masked Otsu, followed when needed by the correlation-dimension sweep. The dimension calculation samples voxels for memory efficiency; constant images yield no positives and a failed dimension sweep falls back to Otsu.
