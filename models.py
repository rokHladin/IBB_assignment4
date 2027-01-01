"""Public face checkpoints for the assignment. Verify local and downloaded copies."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile
import shutil

SCRFD = "det_10g.onnx"
R50 = "w600k_r50.onnx"
YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"
MOBILE = "mobilenetv3_large_mcp.onnx"

BUFFALO = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models"
URLS = {
    YUNET: f"{ZOO}/face_detection_yunet/{YUNET}",
    SFACE: f"{ZOO}/face_recognition_sface/{SFACE}",
    MOBILE: f"https://github.com/yakhyo/face-recognition/releases/download/v0.0.1/{MOBILE}",
}
DIGESTS = {
    SCRFD: "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
    R50: "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    YUNET: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    SFACE: "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    MOBILE: "0e48f8e11f070211716d03e5c65a3db35a5e917cfb5bc30552358629775a142a",
}


def download(url, path):
    print("Downloading", url, flush=True)
    with urlopen(url, timeout=120) as source, path.open("wb") as target:
        shutil.copyfileobj(source, target)


def prepare_weights(root: Path):
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root) as directory:
        temp = Path(directory)
        missing = [name for name in DIGESTS if not (root / name).exists()]
        if SCRFD in missing or R50 in missing:
            download(BUFFALO, temp / "buffalo_l.zip")
            with ZipFile(temp / "buffalo_l.zip") as archive:
                for name in (SCRFD, R50):
                    if name in missing:
                        archive.extract(name, temp)
        for name, digest in DIGESTS.items():
            if name in missing and name in URLS:
                download(URLS[name], temp / name)
            path = (temp if name in missing else root) / name
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Wrong SHA-256 for {name}. Check the model source and version.")
            if name in missing:
                path.replace(root / name)
