"""Small file and display helpers shared by the five study notebooks."""
import csv
from pathlib import Path
import sys

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "assignment3" / "data"
OUT = ROOT / "outputs"
WEIGHTS = ROOT / "weights"
sys.path.insert(0, str(ROOT))

from detection import Face, read_image

cv.setNumThreads(4)


def rows(filename):
    with (OUT / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def saved_faces(model="YuNet calibrated"):
    """Read the actual detector output. A missing prediction stays missing."""
    faces = {}
    for row in rows("boxes.csv"):
        if row["model"] != model:
            continue
        idx = int(row["idx"])
        if not row["x"]:
            faces[idx] = None
            continue
        box = np.array([float(row[k]) for k in ("x", "y", "w", "h")])
        points = None
        if row["x0"]:
            points = np.array([[float(row[f"x{i}"]), float(row[f"y{i}"])] for i in range(5)])
        score = float(row["score"]) if row["score"] else None
        faces[idx] = Face(box, points, score)
    return faces


def show(images, *, target=None, predicted=None, points=None):
    """Display a short row of BGR images, with optional boxes or landmarks."""
    fig, axes = plt.subplots(1, len(images), figsize=(3.1 * len(images), 3.2), squeeze=False)
    for ax, (title, bgr) in zip(axes[0], images.items(), strict=True):
        ax.imshow(bgr[:, :, ::-1])
        ax.set_title(title, fontsize=11)
        ax.axis("off")
        for box, color, style in [(target, "#fff16d", "-"), (predicted, "#19fadc", "--")]:
            if box is not None:
                ax.add_patch(Rectangle(box[:2], *box[2:], fill=False, ec=color, ls=style, lw=2))
        if points is not None:
            ax.scatter(*points.T, s=35, c="#fff16d", edgecolors="#14293b")
    fig.tight_layout()
    plt.show()
