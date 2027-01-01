"""Rebuild report graphics from the saved test outputs. No detector is rerun."""
import csv

import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator, PercentFormatter
import numpy as np

from detection import Face, read_image
from models import SFACE
from recognition import align, crop

STYLES = {
    "LBP": ("#536475", "o", "--"),
    "HOG": ("#1164ac", "s", "-"),
    "Dense SIFT": ("#009583", "^", "--"),
    "MobileNetV3-Large": ("#c66a00", "D", "-."),
    "SFace": ("#ae3575", "v", "--"),
    "InsightFace R50": ("#35277b", "o", "-"),
}


def plot_curves(out):
    with (out / "cmc.csv").open() as stream:
        curves = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.38), gridspec_kw={"width_ratios": [1, 1, .84]})
    fig.subplots_adjust(left=.067, right=.985, bottom=.295, top=.88, wspace=.31)
    for ax, view, title in zip(axes, ("whole", "box", "aligned"),
                               ("II   Whole image", "III   Resized box", "III   Aligned face"), strict=True):
        ax.set_title(title, fontsize=9, weight="bold", loc="left")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(.95, 53)
        if view == "aligned":
            ax.set_ylim(.94, 1.003)
            ax.set_yticks([.94, .96, .98, 1])
        else:
            ax.set_ylim(0, 1.04)
            ax.set_yticks(np.arange(0, 1.01, .2))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(color="#dce2e7", linewidth=.5)
        ax.tick_params(length=0, pad=3, labelsize=7)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Rank", fontsize=8, labelpad=1)
        for row in curves:
            if row["view"] != view:
                continue
            name = row["model"]
            color, symbol, line = STYLES[name]
            ranks = range(1, 51)
            ax.plot(ranks, [float(row[str(k)]) for k in ranks], label=name, color=color,
                    marker=symbol, markevery=[0, 4, 9, 19, 49], ms=3, mew=.4,
                    markeredgecolor="white", lw=1.25, ls=line)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6,
               fontsize=7.6, frameon=False, handletextpad=.45, columnspacing=1.1)
    fig.savefig(out / "cmc.pdf")
    plt.close(fig)


def get_face(row):
    if not row["x"]:
        return None
    box = np.array([float(row[k]) for k in ("x", "y", "w", "h")])
    pts = np.array([[float(row[f"x{i}"]), float(row[f"y{i}"])] for i in range(5)])
    return Face(box, pts, float(row["score"]))


def examples(data, weights, out, test, winner):
    if winner != "YuNet calibrated":
        print("Skipping the case studies, which refer specifically to calibrated YuNet.")
        return
    with (out / "boxes.csv").open() as stream:
        boxes = {(r["model"], int(r["idx"])): r for r in csv.DictReader(stream)}
    samples = {s.idx: s for s in test}
    fig, axes = plt.subplots(1, 4, figsize=(7.05, 2.01))
    fig.subplots_adjust(left=.001, right=.999, top=.895, bottom=.065, wspace=.045)
    for ax, idx, title in zip(axes, [10380, 7887, 13551, 11327],
                              ["VJ miss", "SCRFD miss", "Lowest YuNet IoU", "Median YuNet IoU"],
                              strict=True):
        image = read_image(data, idx)
        prediction = boxes[winner, idx]
        face = get_face(prediction)
        ax.imshow(image[:, :, ::-1])
        for box, color, line in [(samples[idx].gt, "#fff265", "-"), (face.box, "#00ecff", "--")]:
            ax.add_patch(Rectangle(box[:2], *box[2:], fill=False, lw=1.4, ec=color, ls=line))
        ax.set_axis_off()
        ax.set_title(title, fontsize=8, weight="bold", pad=3)
        ax.text(.5, -.025, f"#{idx}    IoU {float(prediction['iou']):.3f}", fontsize=8,
                ha="center", va="top", transform=ax.transAxes)
    fig.savefig(out / "detection.pdf", dpi=250, bbox_inches="tight", pad_inches=.015)
    plt.close(fig)

    sface = cv.FaceRecognizerSF.create(str(weights / SFACE), "")
    fig, axes = plt.subplots(1, 3, figsize=(3.42, 1.29))
    fig.subplots_adjust(left=0, right=1, top=.85, bottom=0, wspace=.04)
    for ax, idx in zip(axes, [3694, 13261, 20578], strict=True):
        face = get_face(boxes[winner, idx])
        ax.imshow(align(read_image(data, idx), face, sface)[:, :, ::-1])
        ax.set_title(f"#{idx}", fontsize=8, pad=3)
        ax.set_axis_off()
    fig.savefig(out / "label118.pdf", dpi=224, bbox_inches="tight", pad_inches=.015)
    plt.close(fig)

    idx = 14573
    image = read_image(data, idx)
    face = get_face(boxes[winner, idx])
    inputs = [image, crop(image, face.box), align(image, face, sface)]
    fig, axes = plt.subplots(1, 3, figsize=(3.42, 1.29))
    fig.subplots_adjust(left=0, right=1, top=.85, bottom=0, wspace=.04)
    for ax, pixels, title in zip(axes, inputs, ["Whole", "Box", "Aligned"], strict=True):
        square = cv.resize(pixels, (112, 112), interpolation=cv.INTER_AREA)
        ax.imshow(square[:, :, ::-1])
        ax.set_title(title, fontsize=8, pad=3)
        ax.set_axis_off()
    fig.savefig(out / "inputs.pdf", dpi=224, bbox_inches="tight", pad_inches=.015)
    plt.close(fig)


def figures(data, weights, out, test, winner):
    plt.rcParams["pdf.fonttype"] = 42
    plot_curves(out)
    examples(data, weights, out, test, winner)
