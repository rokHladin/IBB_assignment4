# Assignment 4 · Deep face recognition

The ready-to-upload archive is [assignment4.zip](assignment4.zip). It contains the five Python scripts and [the two-page report](output/pdf/report.pdf). The data, models, test suite, working files and study notes stay outside the archive.

## Reproduce the experiments

From this directory, with uv installed, run

```sh
uv run --python 3.13 run.py
```

The script pins the three direct dependencies in its header. The default data location is the sibling Assignment 3 directory. To run from an extracted copy of the archive, point to the folder containing both `CelebA-HQ-small.csv` and `CelebA-HQ-small/<idx>.jpg`.

```sh
uv run --python 3.13 run.py --data /path/to/data --weights ./weights --out ./outputs
```

On first use the script downloads missing checkpoints from the publishers and verifies each file against the SHA-256 digest in [models.py](models.py). For offline use, put those five ONNX files in the weights directory first. No upload of portraits is needed. The [InsightFace model zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo) restricts its pretrained models to non-commercial research.

For a conventional virtual environment, the tested setup is Python 3.13 with the following packages.

```sh
python -m pip install opencv-python==4.14.0.94 numpy==2.6.0 matplotlib==3.11.2
python run.py
python -m unittest -v
```

The last command runs the local edge-case tests in the project directory. Rebuild the report after generating outputs with `cd report && latexmk -pdf report.tex` using TeX Live with IEEEtran. The LaTeX tables and discussion refer to the verified run. Check them against the CSVs if you change the experiment.

## Follow one image through the code

1. [detection.py](detection.py) groups annotations by image ID, retains the largest target, runs all three detector families and fits median box corrections on the training set. The test mean IoU determines which predictions go forward. No test annotation is used to crop a recognition input.
2. [recognition.py](recognition.py) uses the same sorted test IDs, gallery sampling and classical descriptors as A3. All six extractors use whole images, resized boxes and five-point aligned faces. The alignment template is scaled to 128 × 128 for the grayscale descriptors and 112 × 112 for the networks. Both sample the original image directly. The embeddings stay in memory. All draws index the resulting cosine similarity matrices.
3. [figures.py](figures.py) plots all 50 CMC ranks from the CSV and reconstructs the illustrated inputs from saved detections. The example IDs refer to the original split and are used only for the report.
4. [run.py](run.py) ties the steps together. A detector miss is logged. Unreadable images, invalid boxes, incorrect weights and invalid feature vectors stop the run.

## Audit the saved results

| Files under `outputs/` | What to check |
| --- | --- |
| `calibration.csv`, `boxes.csv`, `detection.csv` | Training medians, test predictions, misses and IoU statistics. Blank coordinates mean no detection. |
| `galleries.csv` | One draw per row, with enrolled image IDs in ascending identity order. There is no header. |
| `cmc.csv`, `recognition.csv` | Fractions from 0 to 1. Multiply by 100 for percentages. Draw standard deviations describe gallery variation. |
| `per_image.csv`, `aligned_r50_errors.csv` | Probe counts and hits, then each aligned R50 Rank-1 error with its genuine gallery image. |
| `cmc.pdf`, `detection.pdf`, `inputs.pdf`, `label118.pdf` | Four figures included in the report. |

## Model sources

- [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) provides boxes and five landmarks. The brief allows an alternative to the course YOLO checkpoint.
- [InsightFace buffalo_l](https://github.com/deepinsight/insightface/tree/master/model_zoo) supplies SCRFD-10GF and the WebFace600K ResNet-50. OpenCV DNN runs both ONNX files directly. The detector follows the publisher's [stride and anchor decoding](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/scrfd.py).
- [OpenCV SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) uses a MobileFaceNet backbone and SFace loss. OpenCV's [recognizer implementation](https://github.com/opencv/opencv/blob/4.x/modules/objdetect/src/face_recognize.cpp) supplies the five-point warp and BGR to RGB conversion.
- [MobileNetV3-Large](https://github.com/yakhyo/face-recognition/releases/tag/v0.0.1) is the A3 MS1MV2 face checkpoint.

See [oral defense notes](ORAL_DEFENSE.md) for a short walkthrough.
