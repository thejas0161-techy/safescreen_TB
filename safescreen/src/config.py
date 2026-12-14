"""Central settings for SafeScreen. Change values here, not inside other files."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
GRADCAM_DIR = RESULTS / "gradcam"
SAMPLES = ROOT / "app" / "sample_xrays"

IMG = 224
SEED = 42
BATCH = 16
CLASS_NAMES = ["Normal", "TB"]

# "imagenet" downloads pretrained weights once (needs internet the first time).
# Set SAFESCREEN_WEIGHTS=none to skip (only for pipeline testing).
WEIGHTS = os.environ.get("SAFESCREEN_WEIGHTS", "imagenet")
if WEIGHTS.lower() == "none":
    WEIGHTS = None

# FAST mode = tiny epochs, only for checking that the pipeline runs.
FAST = os.environ.get("SAFESCREEN_FAST", "0") == "1"

# Training recipe (same for central, single-clinic and federated, so the comparison is fair)
HEAD_EPOCHS = 2 if FAST else 6          # stage 1: train only the new classifier head
FT_EPOCHS = 2 if FAST else 10           # stage 2: fine-tune the last layers
HEAD_LR = 1e-3
FT_LR = 3e-5
FT_LAST_LAYERS = 30

# Federated learning
FED_ROUNDS = 3 if FAST else 12
FED_LOCAL_EPOCHS = 1 if FAST else 2
FED_LR = 3e-4
FED_UNFREEZE = 20

# Safety settings
TARGET_RECALL = 0.95        # standard-threshold metrics: threshold chosen on validation for this recall
CONFORMAL_ALPHA = 0.10      # conformal risk level: at most ~10% of TB cases may be called "Likely normal"
                            # (use 0.05 for a safer, more cautious model)

DISCLAIMER = ("SafeScreen is a research prototype and screening aid. It is NOT a diagnostic "
              "tool and has not been clinically validated. Always confirm with a doctor.")
