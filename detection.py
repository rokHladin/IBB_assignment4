"""Experiment I. Boxes are (left, top, width, height) in original pixels."""
import csv
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from models import SCRFD, YUNET

SIDE = 320  # The primary portrait usually fills most of the square frame.
SIZE = (SIDE, SIDE)
VJ = "VJ + fallback"
DETECTORS = ("VJ default", "VJ tuned", VJ, "YuNet", "SCRFD")
CALIBRATED = (VJ, "YuNet", "SCRFD")


@dataclass
class Sample:
    idx: int
    identity: int
    split: str
    gt: np.ndarray


@dataclass
class Face:
    box: np.ndarray
    points: np.ndarray | None = None  # eyes, nose, mouth corners
    score: float | None = None


def load_samples(data):
    primary = {}
    with (data / "CelebA-HQ-small.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            idx, identity = int(row["idx"]), int(row["identity"])
            box = np.array([float(row[k]) for k in ("x_1", "y_1", "width", "height")])
            old = primary.get(idx)
            if old and (identity, row["split"]) != (old.identity, old.split):
                raise ValueError(f"Inconsistent labels for image {idx}")
            if old is None or box[2:].prod() > old.gt[2:].prod():
                primary[idx] = Sample(idx, identity, row["split"], box)
    samples = [primary[i] for i in sorted(primary)]
    train = [s for s in samples if s.split == "train"]
    test = [s for s in samples if s.split == "test"]
    if (len(samples), len(train), len(test)) != (856, 461, 395):
        raise ValueError("Expected the Assignment 3 subset with 461 train and 395 test images.")
    if {s.identity for s in train} & {s.identity for s in test}:
        raise ValueError("Train and test identities overlap")
    return train, test


def read_image(data, idx, mode=cv.IMREAD_COLOR):
    path = data / "CelebA-HQ-small" / f"{idx}.jpg"
    image = cv.imread(str(path), mode)
    if image is None or image.shape[:2] != (1024, 1024):
        raise ValueError(f"Expected a readable 1024 x 1024 image at {path}")
    return image


def iou(face, gt):
    if face is None:
        return 0.0
    box = face.box
    lo = np.maximum(box[:2], gt[:2])
    hi = np.minimum(box[:2] + box[2:], gt[:2] + gt[2:])
    intersection = np.maximum(hi - lo, 0).prod()
    return intersection / (box[2:].prod() + gt[2:].prod() - intersection)


def cascade(name):
    path = cv.data.haarcascades + f"haarcascade_{name}.xml"
    model = cv.CascadeClassifier(path)
    if model.empty():
        raise FileNotFoundError(path)
    return model


def viola_jones(gray, cascades):
    def largest(model, scale=1.03, neighbors=1, side=250, flip=False):
        image = cv.flip(gray, 1) if flip else gray
        boxes = model.detectMultiScale(image, scale, neighbors, minSize=(side, side))
        if len(boxes):
            return Face(np.array(max(boxes, key=lambda b: (b[2] * b[3], -b[1], -b[0])), float))

    default, alt, alt2, profile = cascades
    baseline = largest(default, 1.10, 5, 30)
    tuned = largest(alt)
    fallback = tuned or largest(alt2) or largest(default) or largest(profile)
    if fallback is None:
        fallback = largest(profile, flip=True)
        if fallback:
            x, _, w, _ = fallback.box
            fallback.box[0] = gray.shape[1] - x - w
    return baseline, tuned, fallback


def scrfd_face(net, image):
    # The first (highest confidence) face survives greedy NMS. For one
    # portrait we can take this maximum directly, without decoding other boxes.
    blob = cv.dnn.blobFromImage(image, 1 / 128, SIZE, (127.5,) * 3, swapRB=True)
    net.setInput(blob)
    outputs = net.forward(net.getUnconnectedOutLayersNames())
    best = None
    for stride in (8, 16, 32):
        width = SIDE // stride
        count = 2 * width**2  # two anchors at each grid point
        # Identify tensors by shape, since DNN backends can reorder outputs.
        scores, boxes, landmarks = [next(a for a in outputs if a.shape == (count, d))
                                    for d in (1, 4, 10)]
        index = int(scores.argmax())
        score = float(scores[index, 0])
        if score < 0.5 or (best and score <= best.score):
            continue
        y, x = divmod(index // 2, width)
        left, top, right, bottom = boxes[index]
        box = np.array([x - left, y - top, left + right, top + bottom], float)
        points = landmarks[index].reshape(5, 2) + [x, y]
        scale = stride * image.shape[0] / SIDE
        best = Face(box * scale, points * scale, score)
    return best


def yunet_face(net, image):
    _, faces = net.detect(cv.resize(image, SIZE, interpolation=cv.INTER_AREA))
    if faces is None or not len(faces):
        return None
    face = faces[faces[:, -1].argmax()].astype(float)
    scale = image.shape[0] / SIDE
    return Face(face[:4] * scale, face[4:14].reshape(5, 2) * scale, face[-1])


def detect(data, weights, samples):
    cascades = [cascade(k) for k in ("frontalface_default", "frontalface_alt",
                                     "frontalface_alt2", "profileface")]
    yunet = cv.FaceDetectorYN.create(str(weights / YUNET), "", SIZE, 0.8, 0.3)
    scrfd = cv.dnn.readNetFromONNX(str(weights / SCRFD))
    results = {name: [] for name in DETECTORS}
    for i, sample in enumerate(samples, 1):
        gray = read_image(data, sample.idx, cv.IMREAD_GRAYSCALE)
        image = read_image(data, sample.idx)
        faces = (*viola_jones(gray, cascades), yunet_face(yunet, image), scrfd_face(scrfd, image))
        for name, face in zip(DETECTORS, faces, strict=True):
            if face is None:
                print(f"{sample.split} {sample.idx}: {name} missed", flush=True)
            elif not np.isfinite(face.box).all() or min(face.box[2:]) <= 0:
                raise ValueError(f"Invalid {name} box for {sample.idx}")
            results[name].append(face)
        if i % 100 == 0:
            print(f"Detected {i}/{len(samples)}", flush=True)
    return results


def fit_calibration(samples, predictions):
    # Fit the annotation convention on training portraits only, as in A3.
    params = []
    for sample, face in zip(samples, predictions, strict=True):
        if face is not None:
            size = face.box[2:]
            offset = (sample.gt[:2] - face.box[:2]) / size
            params.append(np.r_[offset, sample.gt[2:] / size])
    return np.median(params, axis=0)


def calibrate(face, params):
    if face is None:
        return None
    size = face.box[2:]
    start = face.box[:2] + params[:2] * size
    end = start + params[2:] * size
    start, end = np.clip([start, end], 0, 1024)
    if np.any(end <= start):
        raise ValueError(f"Empty calibrated box for {face}")
    return Face(np.r_[start, end - start], face.points, face.score)


def experiment_one(data, weights, out, train, test):
    raw = detect(data, weights, train + test)
    predictions = {name: faces[len(train):] for name, faces in raw.items()}
    with (out / "calibration.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "dx", "dy", "sx", "sy"])
        for name in CALIBRATED:
            params = fit_calibration(train, raw[name][:len(train)])
            writer.writerow([name, *params])
            predictions[name + " calibrated"] = [calibrate(f, params) for f in predictions[name]]

    means = {}
    with (out / "detection.csv").open("w") as summary, (out / "boxes.csv").open("w") as details:
        table, boxes = csv.writer(summary), csv.writer(details)
        table.writerow(["model", "misses", "mean", "median", "iou50", "iou70", "iou80"])
        boxes.writerow(["model", "idx", "iou", "score", "x", "y", "w", "h",
                        *[f"{a}{i}" for i in range(5) for a in "xy"]])
        for name, faces in predictions.items():
            values = []
            for sample, face in zip(test, faces, strict=True):
                value = iou(face, sample.gt)
                values.append(value)
                points = face.points.ravel() if face and face.points is not None else [None] * 10
                boxes.writerow([name, sample.idx, value, face.score if face else None,
                                *(face.box if face else [None] * 4), *points])
            values = np.asarray(values)
            means[name] = values.mean()
            table.writerow([name, faces.count(None), means[name], np.median(values),
                            *[(values >= t).mean() for t in (0.5, 0.7, 0.8)]])
            print(f"{name}: mean IoU {means[name]:.4f}", flush=True)
    winner = max(means, key=means.get)
    print("Experiment III detector:", winner, flush=True)
    return winner, predictions[winner]
