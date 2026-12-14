"""Image preprocessing shared by training and the demo app (must be identical in both)."""
import cv2
import numpy as np
from .config import IMG


def to_gray(img):
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return img


def process_gray(gray):
    """Gray uint8 image -> (IMG, IMG, 3) uint8 with CLAHE contrast boost."""
    gray = to_gray(gray)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.resize(gray, (IMG, IMG), interpolation=cv2.INTER_AREA)
    return np.stack([gray] * 3, axis=-1)


def load_path(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return process_gray(to_gray(img))


def load_bytes(data: bytes):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not decode the uploaded image.")
    return process_gray(to_gray(img))
