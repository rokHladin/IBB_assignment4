# /// script
# requires-python = ">=3.11"
# dependencies = ["opencv-python==4.14.0.94", "numpy==2.6.0", "matplotlib==3.11.2"]
# ///
"""Run with uv run --python 3.13 run.py --data /path/to/data."""
import argparse
from pathlib import Path

import cv2 as cv

from detection import experiment_one, load_samples
from figures import figures
from models import prepare_weights
from recognition import recognition

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "assignment3" / "data")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    cv.setNumThreads(4)
    train, test = load_samples(args.data)
    prepare_weights(args.weights)
    args.out.mkdir(exist_ok=True, parents=True)
    winner, faces = experiment_one(args.data, args.weights, args.out, train, test)
    recognition(args.data, args.weights, args.out, test, winner, faces)
    figures(args.data, args.weights, args.out, test, winner)


if __name__ == "__main__":
    main()
