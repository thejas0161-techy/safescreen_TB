import json
import shutil
import tempfile
import numpy as np
import tensorflow as tf
from . import config as C
from .evaluate import metrics
from .tflite_utils import get_interpreter
from .train_utils import load_npz


def run_tflite(interp, x):
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    probs = []
    for img in x:
        interp.set_tensor(inp["index"], img[None].astype("float32"))
        interp.invoke()
        probs.append(float(interp.get_tensor(out["index"]).copy()[0, 1]))
    return np.array(probs)


def main():
    final = json.loads((C.MODELS / "final.json").read_text())
    keras_path = C.MODELS / final["model"]
    model = tf.keras.models.load_model(keras_path)

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = []
    conv.target_spec.supported_types = [tf.float32]
    tfl = conv.convert()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".tflite") as tmp:
        tmp.write(tfl)
        tmp_path = tmp.name
    shutil.move(tmp_path, str(C.MODELS / "safescreen_f32.tflite"))

    xt, yt, _ = load_npz("test")
    interp = get_interpreter(model_content=tfl)
    interp.allocate_tensors()
    p_tfl = run_tflite(interp, xt)
    p_keras = model.predict(xt.astype("float32"), verbose=0)[:, 1]
    thr = final["threshold_for_recall"]
    rep = {
        "keras_size_mb": round(keras_path.stat().st_size / 1e6, 2),
        "tflite_size_mb": round(len(tfl) / 1e6, 2),
        "keras": metrics(yt, p_keras, thr),
        "tflite": metrics(yt, p_tfl, thr),
        "same_decision_pct": float(((p_keras >= thr) == (p_tfl >= thr)).mean() * 100),
        "max_prob_difference": float(np.abs(p_keras - p_tfl).max()),
    }
    (C.RESULTS / "tflite_report.json").write_text(json.dumps(rep, indent=2))
    print(f"Max diff: {rep['max_prob_difference']:.6f} | Same decision: {rep['same_decision_pct']:.1f}%")


if __name__ == "__main__":
    main()
