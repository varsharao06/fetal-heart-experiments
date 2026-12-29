# Fetal echo pilot with 100 visual words

**Team project by Varsha S Rao and collaborators**

This fourth notebook uses a separate ten-image test split. Keep it separate from the 25-word experiment with 43 test images. The collections may overlap.

## What the models missed

Both models classified all five images labelled normal correctly. The classical support vector machine (SVM) identified all five congenital heart disease (CHD) labels. The quantum kernel classifier (QSVC) identified two.

| Recorded result | SVM | QSVC |
|---|---:|---:|
| Correct overall | 10 / 10 | 7 / 10 |
| CHD recall | 5 / 5 | 2 / 5 |
| Specificity | 5 / 5 | 5 / 5 |
| CHD precision | 5 / 5 | 2 / 2 |
| Missed CHD labels | 0 | 3 |

The QSVC returned only two positive calls. Both were correct, so its positive precision was 100% even though its recall was 40%. With five positive images, each missed label changes recall by 20 percentage points.

The saved text reports show precision, recall, F1 and support rounded to two decimals. Each report is consistent with just one integer confusion matrix given five images per class. The aggregate file records those inferred counts. Counts are in the order true negatives, false positives, false negatives and true positives.

## What the notebook did

1. It split 47 images (24 CHD and 23 normal) by image with stratification and seed 42. It reserved five of each class for testing. Patient independence and the relationship between acquisition source and label were not established.
2. It expanded the 37 training images to 38 by transforming one normal training image. The extra copy is not an independent observation. The saved output reports 19 examples per class after augmentation.
3. It resized each grayscale image to 256 × 256, applied a bilateral filter and local contrast enhancement, segmented it with Chan–Vese and extracted SIFT descriptors from the binary mask.
4. It clustered 6,643 training descriptors into 100 visual words and normalized each image histogram by its Euclidean norm. An ANOVA F-test on training labels selected 12 bins for the two classifiers.
5. It compared an RBF SVM with a QSVC using a two-repetition ZZ feature map. This notebook used the full mask. The first-row indexing error in the separate segmentation audit does not apply here.

A single small image split cannot demonstrate clinical performance or establish that either model generalizes better. No private model training was repeated. The historical results include the one transformed training image.

## Verify the results

Run the commands from the repository root with Python 3.12. Running the summary needs no image data.

~~~sh
python -m pip install -r requirements.txt
python pilot.py
python -m unittest -v
~~~

The existing 25-word runner remains the default for its original command. The new runner passes a separate feature extractor to the shared manifest reader. The eight added tests cover the split, counts, class support, missing descriptors, original default and optional kernel construction.

## Run a new experiment

Use only authorized, de-identified images outside the repository. Follow the existing README manifest format with image, group, source, split and label columns. Keep patients in one split each and independently review near duplicates and source balance. The reader rejects repeated decoded images, shared patient groups across splits and sources containing only one label.

~~~sh
python pilot.py /path/to/private.csv
python -m pip install -r requirements-quantum.txt
python pilot.py /path/to/private.csv --quantum
~~~

The new runner uses the supplied split without augmentation. It stops if any training image lacks descriptors, while the notebook skipped those images. A test image with no descriptors keeps a zero histogram. The quantum option may be slow. This is a new protocol, so the historical scores are not targets for reruns.

Only aggregate results are printed. This repository excludes images, masks, private manifests, weights, case identifiers and individual predictions.
