import os
os.environ["SAFESCREEN_WEIGHTS"] = "none"
import numpy as np
from src.preprocess import process_gray
from src.uncertainty import decide, band_stats, conformal_band, LIKELY_TB, LIKELY_NORMAL, NOT_SURE


def test_decide():
    assert decide(0.9, 0.2, 0.8) == LIKELY_TB
    assert decide(0.1, 0.2, 0.8) == LIKELY_NORMAL
    assert decide(0.5, 0.2, 0.8) == NOT_SURE


def test_band_stats_counts_missed_tb():
    y = np.array([1, 1, 0, 0]); p = np.array([0.9, 0.1, 0.1, 0.5])
    s = band_stats(y, p, 0.2, 0.8)
    assert s["tb_called_normal"] == 1 and abs(s["coverage"] - 0.75) < 1e-9


def test_preprocess_shape():
    out = process_gray(np.random.randint(0, 255, (300, 400), dtype=np.uint8))
    assert out.shape == (224, 224, 3) and out.dtype == np.uint8


def test_model_builds_and_predicts():
    from src.model import build
    m = build(5)
    p = m.predict(np.zeros((1, 224, 224, 3), "float32"), verbose=0)
    assert p.shape == (1, 2) and abs(p.sum() - 1) < 1e-4


def test_conformal_band_limits_missed_tb():
    rng = np.random.default_rng(1)
    def sample(n):
        y = rng.integers(0, 2, n)
        p = np.clip(np.where(y == 1, rng.normal(0.75, 0.2, n), rng.normal(0.25, 0.2, n)), 0, 1)
        return y, p
    yc, pc = sample(2000); yt, pt = sample(4000)
    lo, hi, _ = conformal_band(yc, pc, alpha=0.1)
    s = band_stats(yt, pt, lo, hi)
    assert s["referral_safe_recall"] >= 0.88          # about 1 - alpha, allowing sampling noise
    assert 0 < s["coverage"] < 1
