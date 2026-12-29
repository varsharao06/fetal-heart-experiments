# Fetal congenital heart disease experiments

**Team project · Varsha S Rao and collaborators**

Three Colab notebooks ask how well image features distinguish congenital heart disease (CHD) from non-CHD examples. Each uses a different evaluation set. Counts refer to images. The records do not establish performance on unseen patients.

## What the recorded runs show

| Experiment | Method | Correct | CHD recall | Specificity |
|---|---|---:|---:|---:|
| CARDIUM | Radiomics SVM, cutoff 0.38 | 24 / 40 | 90% | 30% |
| CARDIUM | Radiomics SVM, cutoff 0.60 | 24 / 40 | 30% | 90% |
| CARDIUM | 25 visual words, SVM | 21 / 40 | 60% | 45% |
| CARDIUM | 25 visual words, QSVC | 21 / 40 | 65% | 40% |
| Mixed sources | 25 visual words, SVM | 43 / 43 | 100% | 100% |
| Mixed sources | 25 visual words, QSVC | 33 / 43 | 70% | 82.6% |
| Anomaly detection | One-class SVM | 286 / 324 | 75% | 89.3%* |

*The anomaly detector scored the same 300 non-CHD examples it used for training. Its overall accuracy and specificity include those reused images.*

### 1. CARDIUM — what accuracy hides

The 0.38 configuration missed two CHD images and flagged 14 non-CHD images. The 0.60 configuration missed 14 CHD images and flagged two non-CHD images. Both scored 60%. Class weights, preprocessing and feature selection also varied, so changing the cutoff alone cannot explain the difference.

![CHD recall and specificity for four recorded CARDIUM configurations](tradeoffs.png)

The notebook started with a balanced subset of 200 images per class. Its random split by image assigned 300 to training, 60 to validation and 40 to testing. Labels came from folder names. Patient separation was not verified. Multiple configurations used the same 40 test images, so these comparisons are exploratory.

The [CARDIUM project](https://bcv-uniandes.github.io/CardiumPage/) and [source repository](https://github.com/BCV-Uniandes/Cardium) document the dataset. The experiment used an image subset and a custom split. Its scores do not reproduce the dataset authors' multimodal benchmark.

### 2. Mixed sources — why 43 out of 43 needs a new test

The notebook pooled 223 non-CHD and 189 CHD images. The splits contained 308 training, 61 validation and 43 test images. Normal images included an external source. The original script also pooled CHD folders previously labeled train, validation and test before splitting again.

On the 25-word run, the classical support vector machine (SVM) got all 43 test labels right. The quantum-kernel support vector classifier (QSVC) missed six CHD images and flagged four non-CHD images. Source, acquisition and preprocessing differences could separate the labels. The original providers and patient overlap remain unverified. The perfect score needs a fresh test with both classes represented within each source.

### 3. Anomaly detection — a reused reference set

The one-class SVM learned from 300 normal images. It flagged 18 of 24 CHD images and 32 of its 300 training images. Of the 50 flagged images, 18 carried a CHD label, giving 36% precision. The CHD path used five fixed windows with local thresholding. The normal path could use polygon annotations. This difference in feature extraction could itself affect scores.

## How the models worked

- Radiomics combined texture statistics, intensity summaries and Hu moments. Feature selection retained five or six values. The four classical configurations used radial basis function kernels and different class penalties.
- The shared 25-word pipeline enhanced the central image region, applied Chan–Vese segmentation and extracted SIFT descriptors. K-means learned a vocabulary from the training set. Each image became a normalized histogram of visual words.
- The phase-scaled QSVC used eight principal components, angle scaling and a two-repetition ZZ feature map. It trained on 30 examples from each class. The classical model used the full training split. This comparison cannot isolate the effect of the kernel.
- The one-class model used eight geometric and texture measurements across each of five regions with a radial basis function kernel and nu of 0.05.

## Verify the aggregate record

Use Python 3.12 from the repository root. The first command installs the dependencies for the review and local classical models.

~~~bash
python -m pip install -r requirements.txt
python metrics.py
python overview.py
python -m unittest -v
~~~

Open review.ipynb for a walkthrough. The summary reads recorded.json. Each matrix is stored in the order true negatives, false positives, false negatives and true positives, with CHD positive. The cell number is one-based. The extractor reads 21 complete text matrices from the two supervised notebooks. A repeated CARDIUM cell is counted once. A separate mixed-source QSVC summary reported 51.16% accuracy without a matrix and is excluded from the matrix viewer. The final matrix was transcribed from the anomaly notebook's heatmap and reordered from CHD-first labels.

## Optional private reruns

The new local runner adapts the four radiomics configurations, the 25-word pipelines and the one-class detector. It uses fixed classical parameters for the 25-word model from the mixed-source run instead of tuning again. It excludes fixed-window fallback masks, checks for group overlap and rejects exact duplicate decoded images. These changes define a new protocol. The recorded numbers above come from the original outputs.

Prepare a separate local CSV for each experiment. Use relative paths from the CSV folder and keep all inputs outside version control.

| Column | Meaning |
|---|---|
| image | Local image path |
| group | Stable pseudonymous patient group across sources |
| source | Acquisition source, with both labels represented overall |
| split | train or test. Reserve test groups before model development |
| label | 0 for non-CHD, 1 for CHD. One-class training accepts only 0 |
| annotation | Required for anomaly runs only. Local JSON with LV, RV, LA, RA and Aorta polygons as x,y pairs on a 256 × 256 grid |

~~~bash
python experiment.py private/cardium.csv r38
python experiment.py private/mixed.csv words
python experiment.py private/anomaly.csv anomaly
python -m pip install -r requirements-quantum.txt
python experiment.py private/mixed.csv words --quantum
~~~

Other radiomics modes are r55, r58 and r60. The quantum option constructs a local fidelity kernel. Only aggregate counts and scores are printed. The source check cannot rule out differences in class proportions or near-duplicates. Independently review source balance, annotations and near-duplicate groups before interpreting a new evaluation.

This package contains no medical images, patient records, sample identifiers, model weights or individual predictions. The private training runs were not repeated. The software checks cover arithmetic, privacy safeguards and kernel construction. This is an educational research review with no clinical validation.
