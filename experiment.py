"""Optional local reruns. Aggregate output only. No downloading, uploads or saved models."""

import argparse
import csv
import json
from functools import partial
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC, OneClassSVM

from features import descriptors, histogram, radiomics, regions
from metrics import measures

# Threshold, C, class weights, feature count, phase cap as a fraction of pi,
# entanglement and training examples per class for the quantum kernel.
CONFIG = {
    "r38": (0.38, 2.0, {0: 1.0, 1: 2.2}, 6, 0.90, "full", 60),
    "r58": (0.58, 2.0, {0: 1.5, 1: 1.0}, 5, 0.80, "linear", 60),
    "r55": (0.55, 1.0, None, 6, 0.85, "linear", 60),
    "r60": (0.60, 1.5, {0: 1.8, 1: 1.0}, 6, 1.0, "full", 50),
}


def check_manifest(rows, anomaly):
    groups = {}
    classes = {"train": set(), "test": set()}
    sources = {}
    for r in rows:
        group, source, split = r["group"].strip(), r["source"].strip(), r["split"]
        if (
            not group
            or not source
            or split not in classes
            or r["label"] not in ("0", "1")
        ):
            raise ValueError("Missing group, source or invalid split/label.")
        if groups.setdefault(group, split) != split:
            raise ValueError("A group crosses the train/test boundary.")
        classes[split].add(r["label"])
        sources.setdefault(source, set()).add(r["label"])
    if classes["test"] != {"0", "1"} or classes["train"] != (
        {"0"} if anomaly else {"0", "1"}
    ):
        raise ValueError("Unexpected label coverage in train or test.")
    if any(len(labels) < 2 for labels in sources.values()):
        raise ValueError("A source has a single label. Check source confounding.")


def read_manifest(path, mode, *, word_features=descriptors):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    check_manifest(rows, mode == "anomaly")
    seen = set()
    splits = {"train": ([], []), "test": ([], [])}
    for row in rows:
        img_path = path.parent / row["image"]
        img = cv2.imdecode(np.frombuffer(img_path.read_bytes(), dtype=np.uint8), 0)
        if img is None:
            raise ValueError("Image decoding failed.")
        digest = sha256(img.tobytes()).digest()
        if digest in seen:
            raise ValueError(
                "Repeated decoded image. Resolve duplicates before fitting."
            )
        seen.add(digest)
        if mode == "anomaly":
            v = regions(img, json.loads((path.parent / row["annotation"]).read_text()))
        elif mode == "words":
            v = word_features(img)
        else:
            v = radiomics(img, wide=mode in ("r38", "r60"))
        x, y = splits[row["split"]]
        x.append(v)
        y.append(int(row["label"]))
    return [(x, np.array(y)) for x, y in splits.values()]


def quantum_model(k, entanglement):
    from qiskit.circuit.library import zz_feature_map
    from qiskit_machine_learning.algorithms import QSVC
    from qiskit_machine_learning.kernels import FidelityQuantumKernel

    fmap = zz_feature_map(feature_dimension=k, reps=2, entanglement=entanglement)
    return QSVC(quantum_kernel=FidelityQuantumKernel(feature_map=fmap))


def run(manifest, mode, quantum=False):
    (x, y), (test, truth) = read_manifest(manifest, mode)
    if mode == "words":
        pool = [d for d in x if d is not None]
        if not pool or sum(map(len, pool)) < 25:
            raise ValueError(
                "Insufficient training descriptors for a 25-word vocabulary."
            )
        vocabulary = KMeans(n_clusters=25, n_init=10, random_state=42).fit(
            np.vstack(pool)
        )
        x, test = ([histogram(d, vocabulary) for d in data] for data in (x, test))
    scale = StandardScaler().fit(x)
    x, test = scale.transform(x), scale.transform(test)
    if mode == "anomaly":
        if quantum:
            raise ValueError("The anomaly experiment is one-class only.")
        oc = OneClassSVM(kernel="rbf", gamma="scale", nu=0.05).fit(x)
        pred = (oc.predict(test) == -1).astype(int)
    else:
        if mode == "words":
            k, cap, entangle, n = 8, 1.0, "full", 30
            if quantum:
                pca = PCA(n_components=k, random_state=42).fit(x)
                x, test = pca.transform(x), pca.transform(test)
            else:
                # Fixed parameters recorded in the mixed-source notebook.
                pred = (
                    SVC(C=0.1, kernel="rbf", gamma="scale", class_weight="balanced")
                    .fit(x, y)
                    .predict(test)
                )
        else:
            threshold, c, weights, k, cap, entangle, n = CONFIG[mode]
            score = (
                partial(mutual_info_classif, random_state=42)
                if mode == "r38"
                else f_classif
            )
            selector = SelectKBest(score_func=score, k=k).fit(x, y)
            x, test = selector.transform(x), selector.transform(test)
            if not quantum:
                model = SVC(
                    C=c, class_weight=weights, probability=True, random_state=42
                ).fit(x, y)
                pred = (model.predict_proba(test)[:, 1] >= threshold).astype(int)
        if quantum:
            angles = MinMaxScaler(feature_range=(0, cap * np.pi)).fit(x)
            selected = np.concatenate([np.flatnonzero(y == c)[:n] for c in (0, 1)])
            if len(selected) != 2 * n:
                raise ValueError(
                    "Insufficient examples for the balanced quantum subset."
                )
            q = quantum_model(k, entangle).fit(
                angles.transform(x[selected]), y[selected]
            )
            pred = q.predict(angles.transform(test))
    counts = confusion_matrix(truth, pred, labels=[0, 1]).ravel().tolist()
    return dict(counts=counts, **measures(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("mode", choices=["words", "anomaly", *CONFIG])
    p.add_argument("--quantum", action="store_true")
    args = p.parse_args()
    print(json.dumps(run(args.manifest, args.mode, args.quantum), indent=2))
