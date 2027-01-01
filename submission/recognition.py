"""Experiments II and III. Preserve A3's descriptor settings and gallery draws."""
import csv

import cv2 as cv
import numpy as np

from detection import read_image
from models import MOBILE, R50, SFACE

IMAGE_SIZE = 128
GALLERY_DRAWS = 100
TEST_SEED = 43
CLASSICAL = {"LBP": 2560, "HOG": 8100, "Dense SIFT": 6272}
DEEP = {"MobileNetV3-Large": 512, "SFace": 128, "InsightFace R50": 512}
# OpenCV FaceRecognizerSF::alignCrop, in 112 px coordinates (face_recognize.cpp).
TEMPLATE_112 = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
])


def lbp(image, grid_size):
    center = image[1:-1, 1:-1]
    neighbors = np.stack([
        image[:-2, :-2], image[:-2, 1:-1], image[:-2, 2:],
        image[1:-1, 2:], image[2:, 2:], image[2:, 1:-1],
        image[2:, :-2], image[1:-1, :-2],
    ])
    bits = neighbors >= center
    transitions = np.count_nonzero(bits != np.roll(bits, 1, axis=0), axis=0)
    labels = np.where(transitions <= 2, bits.sum(axis=0), 9)

    histograms = []
    for row in np.array_split(labels, grid_size, axis=0):
        for cell in np.array_split(row, grid_size, axis=1):
            counts = np.bincount(cell.ravel(), minlength=10)
            histograms.append(np.sqrt(counts / cell.size))
    return np.concatenate(histograms)


def hog_extractor(cell_size):
    block = 2 * cell_size
    hog = cv.HOGDescriptor(
        (IMAGE_SIZE, IMAGE_SIZE), (block, block),
        (cell_size, cell_size), (cell_size, cell_size), 9,
    )
    return hog.compute


def dense_sift_extractor(diameter):
    sift = cv.SIFT_create()
    positions = range(16, 113, 16)
    points = [cv.KeyPoint(x, y, diameter, 0) for y in positions for x in positions]
    expected_positions = [point.pt for point in points]

    def extract(image):
        keypoints, descriptors = sift.compute(image, points)
        if descriptors is None or [point.pt for point in keypoints] != expected_positions:
            raise ValueError("Dense SIFT must return one descriptor per grid point in grid order.")
        totals = descriptors.sum(axis=1, keepdims=True)
        return np.sqrt(descriptors / np.where(totals > 0, totals, 1))

    return extract


def gallery_trials(labels, seed):
    identities, identity_columns = np.unique(labels, return_inverse=True)
    groups = [np.flatnonzero(identity_columns == i) for i in range(len(identities))]
    if len(identities) < 5 or any(len(group) < 2 for group in groups):
        raise ValueError("Rank-5 needs at least five identities with a gallery image and a probe each.")
    rng = np.random.default_rng(seed)
    trials = []
    for _ in range(GALLERY_DRAWS):
        gallery = np.array([rng.choice(group) for group in groups])
        probe_mask = np.ones(len(labels), dtype=bool)
        probe_mask[gallery] = False
        probes = np.flatnonzero(probe_mask)
        trials.append((gallery, probes, identity_columns[probes]))
    return trials


def probe_ranks(similarity, available, gallery, probes, true_columns):
    scores = similarity[np.ix_(probes, gallery)]
    # Missing distractors cannot win. Missing genuine pairs fail at all ranks.
    scores[:, ~available[gallery]] = -np.inf
    genuine = scores[np.arange(len(probes)), true_columns]
    comparable = available[probes] & np.isfinite(genuine)
    ranks = np.full(len(probes), np.inf)
    # Count the genuine itself and every equally good or better score (worst tie).
    ranks[comparable] = (scores[comparable] >= genuine[comparable, None]).sum(axis=1)
    return ranks


def crop(image, box):
    # Round outwards so the crop contains the entire predicted rectangle.
    x, y = np.maximum(0, np.floor(box[:2]).astype(int))
    right, bottom = np.minimum(image.shape[1::-1], np.ceil(box[:2] + box[2:]).astype(int))
    if x >= right or y >= bottom:
        raise ValueError(f"Empty crop for {box}")
    return image[y:bottom, x:right]


def align(image, face, sface):
    # Warp the original image, using only the winning detector's five landmarks.
    # OpenCV fits a similarity transform to the standard 112 px face template.
    row = np.r_[face.box, face.points.ravel(), face.score].astype(np.float32)
    return sface.alignCrop(image, row)


def align_gray(gray, points):
    """Fit the same five-point layout directly at the classical descriptors' resolution."""
    # OpenCV's alignCrop always outputs 112 px. Warp the original grayscale
    # image once to avoid upsampling a smaller crop and changing its texture.
    target = TEMPLATE_112 * (IMAGE_SIZE / 112)
    # One scale and rotation for both axes: x' = ax - by + tx, y' = bx + ay + ty.
    equations = []
    for x, y in points:
        equations.extend([[x, -y, 1, 0], [y, x, 0, 1]])
    params, _, rank, _ = np.linalg.lstsq(equations, target.ravel(), rcond=None)
    if rank != 4 or not np.isfinite(params).all():
        raise ValueError("Invalid landmarks for similarity alignment")
    a, b, tx, ty = params
    transform = np.array([[a, -b, tx], [b, a, ty]])
    return cv.warpAffine(gray, transform, (IMAGE_SIZE, IMAGE_SIZE))


def rgb_extractor(path):
    net = cv.dnn.readNetFromONNX(str(path))

    def embed(image):
        # MobileNetV3 and R50 both expect RGB with zero at mid-gray.
        blob = cv.dnn.blobFromImage(image, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
        net.setInput(blob)
        return net.forward()

    return embed


def extract_features(data, weights, test, faces):
    sface = cv.FaceRecognizerSF.create(str(weights / SFACE), "")
    extractors = {
        "LBP": lambda image: lbp(image, 16),
        "HOG": hog_extractor(8),
        "Dense SIFT": dense_sift_extractor(8),
        "MobileNetV3-Large": rgb_extractor(weights / MOBILE),
        # SFace's wrapper swaps BGR to RGB and its ONNX graph handles scaling.
        "SFace": sface.feature,
        "InsightFace R50": rgb_extractor(weights / R50),
    }
    methods = CLASSICAL | DEEP
    views = ["whole", "box"]
    if any(f and f.points is not None for f in faces):
        views.append("aligned")
    matrices = {(view, name): np.zeros((len(test), dim), np.float32)
                for view in views for name, dim in methods.items()}
    for i, (sample, face) in enumerate(zip(test, faces, strict=True)):
        image = read_image(data, sample.idx)
        # Match A3's direct JPEG grayscale decoding for classical descriptors.
        gray = read_image(data, sample.idx, cv.IMREAD_GRAYSCALE)
        for view in views:
            if view != "whole" and face is None:
                continue  # retain its row, masked as a failure during ranking
            if view == "aligned":
                gray_input = align_gray(gray, face.points)
                color_input = align(image, face, sface)
            else:
                color = image if view == "whole" else crop(image, face.box)
                mono = gray if view == "whole" else crop(gray, face.box)
                gray_input = cv.resize(mono, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv.INTER_AREA)
                color_input = cv.resize(color, (112, 112), interpolation=cv.INTER_AREA)
            for name, dimension in methods.items():
                pixels = gray_input if name in CLASSICAL else color_input
                vector = extractors[name](pixels).ravel().astype(np.float32)
                norm = np.linalg.norm(vector)
                if vector.size != dimension or not np.isfinite(norm) or norm == 0:
                    raise ValueError(f"Invalid {view} {name} embedding for {sample.idx}: "
                                     f"shape {vector.shape}, norm {norm}")
                matrices[view, name][i] = vector / norm
        if (i + 1) % 50 == 0:
            print(f"Embedded {i+1}/{len(test)}", flush=True)
    return matrices


def recognition(data, weights, out, test, winner, faces):
    matrices = extract_features(data, weights, test, faces)
    labels = np.array([s.identity for s in test])
    trials = gallery_trials(labels, TEST_SEED)
    ids = np.array([s.idx for s in test])
    np.savetxt(out / "galleries.csv", [ids[g] for g, _, _ in trials], delimiter=",", fmt="%d")
    found = np.array([f is not None for f in faces])
    with (
        (out / "recognition.csv").open("w") as summary,
        (out / "cmc.csv").open("w") as curves,
        (out / "per_image.csv").open("w") as details,
        (out / "aligned_r50_errors.csv").open("w") as errors,
    ):
        failures = csv.writer(errors)
        failures.writerow(["draw", "identity", "probe", "genuine_gallery", "rank"])
        table, cmc, cases = csv.writer(summary), csv.writer(curves), csv.writer(details)
        table.writerow(["view", "model", "detector", "dimensions", "rank1", "rank5",
                        "rank1_draw_sd", "rank5_draw_sd", "rank50"])
        cmc.writerow(["view", "model", *range(1, len(np.unique(labels)) + 1)])
        cases.writerow(["view", "model", "idx", "attempts", "rank1_hits", "rank5_hits"])
        for (view, name), matrix in matrices.items():
            available = np.ones(len(test), bool) if view == "whole" else found
            # Cosine similarity is a dot product after L2 normalization.
            similarity = matrix @ matrix.T
            ranks = np.stack([probe_ranks(similarity, available, *trial) for trial in trials])
            if view == "aligned" and name == "InsightFace R50":
                for draw, (gallery, probes, columns) in enumerate(trials):
                    for j in np.flatnonzero(ranks[draw] > 1):
                        probe, genuine = probes[j], gallery[columns[j]]
                        failures.writerow([draw + 1, labels[probe], ids[probe], ids[genuine], ranks[draw, j]])
            cutoffs = np.arange(1, len(trials[0][0]) + 1)
            draw_cmc = (ranks[:, :, None] <= cutoffs).mean(axis=1)
            curve = draw_cmc.mean(axis=0)
            table.writerow([view, name, "" if view == "whole" else winner, matrix.shape[1],
                            curve[0], curve[4], *draw_cmc[:, [0, 4]].std(axis=0, ddof=1), curve[-1]])
            cmc.writerow([view, name, *curve])
            # Count how often each image succeeds when it is a probe.
            probes = np.concatenate([p for _, p, _ in trials])
            attempts = np.bincount(probes, minlength=len(ids))
            hits = [np.bincount(probes[ranks.ravel() <= k], minlength=len(ids)) for k in (1, 5)]
            for row in zip(ids, attempts, *hits, strict=True):
                cases.writerow([view, name, *row])
            print(f"{view:8} {name:18} R1 {curve[0]:.2%}, R5 {curve[4]:.2%}")
