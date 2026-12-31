# CARDIUM · How often could two runs disagree?

**Team project · Varsha S Rao and collaborators**

## Five runs tied at 24 correct out of 40

The radiomics SVM runs labelled 0.38 and 0.60 both reached 60% accuracy. If they used the same 40 labelled images, they must have disagreed on **at least 24 and at most 32 images**. The saved matrices cannot give the exact count.

| Run | False positives | False negatives | Correct |
|---|---:|---:|---:|
| Radiomics 0.38 · SVM | 14 | 2 | 24 |
| Radiomics 0.58 · SVM | 3 | 13 | 24 |
| Radiomics 0.60 · SVM | 2 | 14 | 24 |
| Radiomics variant 2 · QSVC | 9 | 7 | 24 |
| 50 words · SVM | 7 | 9 | 24 |

The two radiomics runs labelled 0.58 and 0.60 illustrate a different possibility. They also tied at 60%, yet their predictions could disagree on as few as 2 images or as many as 18.

## What the aggregate counts tell us

Among the 20 non-CHD images, the 0.38 and 0.60 runs made 14 and 2 errors respectively. If both errors in the second run also occurred in the first, the runs disagreed on 12 images. If the error sets were disjoint, they disagreed on 16. The counts reverse among the 20 images labelled with congenital heart disease (CHD), giving the same range again.

Even identical matrices leave uncertainty. The 25-word SVM and radiomics QSVC variant 4 each recorded 11 false positives and 8 false negatives. Their predictions could disagree on anywhere from 0 to 34 images in steps of two.

## How the bounds work

The script selects 14 CARDIUM test matrices from [recorded.json](recorded.json) and evaluates all 91 pairs. Each matrix lists true negatives, false positives, false negatives and true positives in that order. The script checks that each class contains 20 images. It excludes mixed-source and anomaly runs.

Within one reference class of size n, let a and b be the two error counts. Binary predictions differ exactly when one run is wrong and the other is correct. With k shared errors, the disagreement count is a + b − 2k. The minimum is |a − b| and the maximum is the smaller of a + b and 2n − a − b. Add the two class minima and the two class maxima separately. Each step between attainable counts changes the total by two.

These are pairwise bounds. Matching class totals cannot verify that the same images were used. The records do not establish patient independence. The [experiment code](experiment.py) varies preprocessing, feature selection and class weights across configurations, so a cutoff alone cannot explain the differences.

## Reproduce the results

Run with Python 3.12 and the standard library from the existing repository root.

```sh
python disagreement.py
python -m unittest -v test_disagreement
```

The JSON output contains aggregate run counts and pairwise bounds. No images, individual predictions, identifiers or model weights are required. No training or inference was repeated.
