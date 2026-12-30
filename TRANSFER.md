# CARDIUM image transfer audit

**Team project by Varsha S Rao and collaborators**

The balanced CARDIUM experiment asked for 200 images per class. Its saved transfer summary reported 400 images copied. The destination already contained 400 directory entries when the cell started.

## What the transfer did

| Counter | Non-CHD | CHD | Total |
|---|---:|---:|---:|
| Target | 200 | 200 | 400 |
| Entries at start | 200 | 200 | 400 |
| Reported as copied | 200 | 200 | 400 |
| New copies in this run | 0 | 0 | 0 |
| Entries at recount | 200 | 200 | 400 |

The notebook initialized each counter with the length of the destination directory listing. Its first check inside the directory walk stopped the loop because both counters already met the target. That check came before extension filtering, image decoding and copying. The final message printed the cumulative counters under “Images Copied”.

The later balance check counted both directories again. It reported success because the two counts were equal and positive. This explains how a run could show 1:1 balance without opening any images. An earlier run may have populated the folders.

## How the split compares

The next cell selected non-hidden names matching `*.*` in each class directory. It held out 25% per class, then assigned 40% of that holdout to testing. Both shuffles used seed 42. If all 200 entries per class matched, the expected counts were as follows.

| Split | Non-CHD | CHD | Total |
|---|---:|---:|---:|
| Training | 150 | 150 | 300 |
| Validation | 30 | 30 | 60 |
| Test | 20 | 20 | 40 |

All 14 CARDIUM test reports in `recorded.json` have 20 reference examples per class. The audit sums true negatives and false positives for the non-CHD count, then false negatives and true positives for the CHD count. These are repeated reports on a test split. Adding them together would overstate the number of images.

## Evidence and limits

The nine retained lines came from the original transfer and verification cells. The new checker compares the starting counts, final counters, summary total and recount. For other runs, a counter increase alone cannot prove a unique file was added. A file could replace an existing one.

Directory entries can include unreadable files, subdirectories and non-image files. The records cannot establish which files qualified for splitting, whether images were duplicated or whether the same patient appeared in multiple splits. This audit does not change the historical scores. It covers only the balanced image experiment, separate from the broader CARDIUM patient audit.

## Run the checks

From the existing repository root, run these commands with Python 3.12. The new audit uses only the standard library and the repository’s existing metrics module.

```sh
python transfer_audit.py
python -m unittest -v test_transfer_audit
```

Pass a plain-text log containing one transfer summary followed by the matching verification output to check another run locally. This mode prints counts only and skips the comparison with historical reports. It does not read, write or move any images.
