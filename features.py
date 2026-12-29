"""Feature paths adapted from the three notebooks for private, annotated inputs."""

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops
from skimage.segmentation import chan_vese

REGIONS = ["LV", "RV", "LA", "RA", "Aorta"]


def central(image, radiomics=False, enhanced_contrast=False):
    d, sigma, contrast, radius = (
        (7, 50, 2.5 if enhanced_contrast else 2.0, 0.38)
        if radiomics
        else (9, 75, 2.5, 0.40)
    )
    filtered = cv2.bilateralFilter(image, d, sigma, sigma)
    enhanced = cv2.createCLAHE(clipLimit=contrast, tileGridSize=(8, 8)).apply(filtered)
    h, w = enhanced.shape
    mask = np.zeros_like(enhanced)
    cv2.ellipse(
        mask, (w // 2, h // 2), (int(w * radius), int(h * radius)), 0, 0, 360, 255, -1
    )
    return cv2.bitwise_and(enhanced, enhanced, mask=mask), mask


def radiomics(image, wide=False):
    focused, mask = central(image, True, wide)
    glcm = graycomatrix(
        focused,
        [1, 2] if wide else [1],
        [0, np.pi / 4],
        levels=256,
        symmetric=True,
        normed=True,
    )
    texture = [
        graycoprops(glcm, k).mean()
        for k in ["contrast", "homogeneity", "energy", "correlation"]
    ]
    vals = focused[mask > 0]
    mean, std = vals.mean(), vals.std()
    skew = ((vals - mean) ** 3).mean() / (std**3 + 1e-6)
    hu = cv2.HuMoments(cv2.moments(focused)).ravel()[:4]
    return np.r_[texture, mean, std, skew, -np.sign(hu) * np.log10(abs(hu) + 1e-6)]


def descriptors(image):
    focused, _ = central(image)
    mask = chan_vese(
        focused / 255.0, mu=0.7, lambda1=1.0, lambda2=1.0, tol=0.001, max_num_iter=30
    )
    _, desc = cv2.SIFT_create(nfeatures=200).detectAndCompute(
        mask.astype("uint8") * 255, None
    )
    return desc


def histogram(desc, vocabulary):
    k = vocabulary.n_clusters
    if desc is None:
        return np.zeros(k)
    counts = np.bincount(vocabulary.predict(desc), minlength=k)
    return counts / max(np.linalg.norm(counts), 1.0)


def regions(image, polygons):
    """Require five real polygon annotations in the 256 by 256 coordinate system."""
    img = cv2.resize(image, (256, 256))
    features = []
    for region in REGIONS:
        points = np.asarray(polygons[region], dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 3
            or not np.isfinite(points).all()
            or points.min() < 0
            or points.max() >= 256
        ):
            raise ValueError("Invalid polygon in the 256-pixel coordinate frame.")
        mask = np.zeros_like(img)
        vertices = points.astype(np.int32)
        if cv2.contourArea(vertices) <= 0:
            raise ValueError("Degenerate polygon.")
        cv2.fillPoly(mask, [vertices], 1)
        prop = regionprops(label(mask))[0]
        area, perim = prop.area, max(prop.perimeter, 1e-5)
        y, x, h, w = prop.bbox
        pixels = img[y:h, x:w] // 16
        texture = [0.0, 0.0, 0.0]
        if pixels.min() != pixels.max():
            matrix = graycomatrix(
                pixels, [1], [0], levels=16, symmetric=True, normed=True
            )
            texture = [
                graycoprops(matrix, key)[0, 0]
                for key in ("contrast", "energy", "homogeneity")
            ]
        features.extend(
            [
                area,
                perim,
                4 * np.pi * area / perim**2,
                prop.major_axis_length / (prop.minor_axis_length + 1e-5),
                prop.eccentricity,
                *texture,
            ]
        )
    return np.asarray(features)
