"""Review the 100-word pilot or run a new comparison on private grouped inputs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.segmentation import chan_vese
from sklearn.cluster import KMeans
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC

from experiment import quantum_model, read_manifest
from features import histogram
from metrics import measures

WORDS = 100
SELECTED = 12


def recorded():
    return json.loads(Path(__file__).with_name("pilot_counts.json").read_text())


def summary(data):
    result = {}
    for label in ("normal", "chd"):
        if data["original"][label] != data["train"][label] + data["test"][label]:
            raise ValueError("Inconsistent split totals")
    for method in ("svm", "qsvc"):
        counts = [data[method][key] for key in ("tn", "fp", "fn", "tp")]
        if (sum(counts[:2]), sum(counts[2:])) != (
            data["test"]["normal"],
            data["test"]["chd"],
        ):
            raise ValueError("Test support differs from the classification report")
        result[method] = dict(counts=counts, **measures(counts))
    return result


def mask_descriptors(image):
    resized = cv2.resize(image, (256, 256))
    smooth = cv2.bilateralFilter(resized, 9, 75, 75)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(smooth)
    mask = chan_vese(
        enhanced.astype(np.float32) / 255.0,
        mu=0.25,
        lambda1=1.0,
        lambda2=1.0,
        tol=1e-3,
        max_num_iter=150,
        dt=0.5,
    )
    if mask.shape != resized.shape or mask.dtype != np.bool_:
        raise ValueError("Expected a full boolean mask")
    return cv2.SIFT_create().detectAndCompute(mask.astype(np.uint8) * 255, None)[1]


def encode(train, labels, test):
    if any(d is None or not len(d) for d in train):
        raise ValueError("A training image has no descriptors")
    if sum(map(len, train)) < WORDS:
        raise ValueError("Insufficient descriptors for 100 visual words")
    vocabulary = KMeans(n_clusters=WORDS, random_state=42, n_init=10).fit(
        np.vstack(train)
    )
    if np.unique(vocabulary.cluster_centers_, axis=0).shape[0] != WORDS:
        raise ValueError("Degenerate vocabulary")
    x, z = (
        np.stack([histogram(d, vocabulary) for d in group]) for group in (train, test)
    )
    selector = SelectKBest(f_classif, k=SELECTED).fit(x, labels)
    if np.count_nonzero(~np.isnan(selector.scores_)) < SELECTED:
        raise ValueError("Insufficient usable features")
    return selector.transform(x), selector.transform(z)


def run(path, quantum=False):
    (train, labels), (test, truth) = read_manifest(
        path, "words", word_features=mask_descriptors
    )
    if any(np.count_nonzero(labels == c) < 2 for c in (0, 1)):
        raise ValueError("Need at least two training images per class")
    x, z = encode(train, labels, test)
    models = {"svm": SVC(kernel="rbf", C=1.0, probability=True, random_state=42)}
    if quantum:
        models["qsvc"] = quantum_model(SELECTED, "full")
    report = {}
    for name, model in models.items():
        predictions = model.fit(x, labels).predict(z)
        counts = confusion_matrix(truth, predictions, labels=[0, 1]).ravel().tolist()
        report[name] = dict(counts=counts, **measures(counts))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, nargs="?")
    parser.add_argument("--quantum", action="store_true")
    args = parser.parse_args()
    if args.quantum and not args.manifest:
        parser.error("--quantum requires a private manifest")
    try:
        results = (
            run(args.manifest, args.quantum) if args.manifest else summary(recorded())
        )
    except (OSError, ValueError, KeyError, TypeError, cv2.error):
        parser.exit(1, "Check counts, image files, labels and private split.\n")
    print(json.dumps(results, indent=2, allow_nan=False))
