"""Create FAKE X-ray-like images so you can test that the whole pipeline and app run
before the real dataset is ready. Results from this data are meaningless.

Usage:  python -m src.make_synthetic
"""
import cv2
import numpy as np
from . import config as C


def fake(rng, tb):
    img = rng.normal(90, 25, (512, 512)).astype(np.float32)
    cv2.ellipse(img, (170, 256), (90, 170), 0, 0, 360, 60, -1)   # "lungs"
    cv2.ellipse(img, (342, 256), (90, 170), 0, 0, 360, 60, -1)
    if tb:
        for _ in range(rng.integers(2, 5)):
            cv2.circle(img, (int(rng.integers(120, 400)), int(rng.integers(120, 400))),
                       int(rng.integers(15, 35)), 170, -1)
    img = cv2.GaussianBlur(img, (0, 0), 6)
    return np.clip(img, 0, 255).astype(np.uint8)


def main(n_mc=60, n_sz=240):
    rng = np.random.default_rng(0)
    out = C.DATA_RAW / "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    for i in range(n_mc):
        cv2.imwrite(str(out / f"MCUCXR_{i:04d}_{i % 2}.png"), fake(rng, i % 2))
    for i in range(n_sz):
        cv2.imwrite(str(out / f"CHNCXR_{i:04d}_{i % 2}.png"), fake(rng, i % 2))
    print("Fake images written to", out)


if __name__ == "__main__":
    main()
