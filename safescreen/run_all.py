"""Run the whole SafeScreen pipeline in order.

  python run_all.py --root data/raw/kaggle_cxr          (real data, full training)
  python run_all.py --synthetic --fast                  (quick pipeline check with FAKE data)
"""
import argparse
import os
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data/raw/kaggle_cxr")
ap.add_argument("--synthetic", action="store_true", help="use fake images (pipeline test only)")
ap.add_argument("--fast", action="store_true", help="tiny epochs (pipeline test only)")
a = ap.parse_args()

env = dict(os.environ)
env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
if a.fast:
    env["SAFESCREEN_FAST"] = "1"
root = a.root
if a.synthetic:
    env["SAFESCREEN_WEIGHTS"] = env.get("SAFESCREEN_WEIGHTS", "imagenet")
    root = "data/raw/synthetic"

steps = []
if a.synthetic:
    steps.append(["-m", "src.make_synthetic"])
steps += [["-m", "src.data_prep", "--root", root], ["-m", "src.train_local"], ["-m", "src.train_central"],
          ["-m", "src.federated"], ["-m", "src.evaluate"], ["-m", "src.export_tflite"], ["-m", "src.make_samples"]]
for s in steps:
    print("\n=== python", " ".join(s), "===", flush=True)
    if subprocess.call([sys.executable] + s, env=env) != 0:
        sys.exit(f"Step failed: {' '.join(s)}")
print("\nAll done. Start the demo with:  streamlit run app/app.py")
