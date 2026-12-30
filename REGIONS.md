# Fetal echo region attribution audit

**Team project · Varsha S Rao and collaborators**

What did the region label in the original one-class SVM demonstration mean? This audit checks the notebook's printed labels and measures how much the fixed search windows overlap before thresholding.

## What did the notebook actually report?

The preview loop processed the first five CHD images in file enumeration order. It flagged four and printed **RA** (right atrium) for all four. The fifth image received no region label. The full evaluation counted image flags but did not report a region breakdown.

| Output | Images with a CHD label | Flagged | Printed region labels |
|---|---:|---:|---|
| Preview | 5 | 4 | 4 RA |
| Full evaluation | 24 | 18 | Unavailable |

The preview comes from the same source directory as the evaluation. It provides no independent test of localization. The saved results contain no reference region labels against which to score these four assignments. The normal comparison group in the evaluation reused 300 training images.

## How much did the windows overlap?

The CHD preview passed no annotation file. The feature extractor resized each image to 256 × 256 and applied Otsu thresholding within five fixed 80 × 80 windows. Their combined footprint covered **27,100 of 65,536 pixels (41.35%)**. Exactly 4,900 pixels fell in two windows, all within the central window labelled Aorta.

| Window label | Centre (x, y) | Pixels shared with another window | Share of window |
|---|---|---:|---:|
| LV | 80, 80 | 1,024 | 16.00% |
| RV | 170, 80 | 1,216 | 19.00% |
| LA | 80, 170 | 1,216 | 19.00% |
| RA | 170, 170 | 1,444 | 22.56% |
| Aorta | 128, 128 | 4,900 | 76.56% |

These counts describe search areas before thresholding. The saved outputs cannot establish which pixels survived thresholding across the preview or whether the selected windows contained the named structures.

## How was the region chosen?

The SVM scored a standardized vector of 40 features. For each flagged image, a separate rule compared eight raw features per region with their training means. It chose the region with the largest Euclidean distance. Differences in scale between area, perimeter, ratios and texture can affect that ranking. The selected label does not identify which region drove the SVM decision.

The extractor also used the first connected component for several features but drew a box around all foreground pixels in the window. A future evaluation could compare the selected regions with independent annotations and use a separate normal test set. Whether either change would affect the observed results remains unknown.

## Reproduce the audit

Run these commands from the repository root with Python 3.12. The analysis uses the standard library, region_summary.json and the existing recorded.json.

~~~bash
python region_audit.py
python -m unittest -v test_region_audit
~~~

The optional --notebook argument checks the original private notebook locally. The checker reads literal window centres and aggregate preview counts from the saved code and text output without executing the notebook. The image size and half-width come from the original resize and slice operations. The checker prints aggregate results only. No training or inference was repeated.
