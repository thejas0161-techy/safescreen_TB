# Fixes for the submitted PPT (HACK_KESHETRA_PPT)

**Typos and leftover text to fix**
- Slide 1: "TECHNOLOY" should be "TECHNOLOGY".
- Slide 3: the words "Your solution" and "your dashboard" are template instructions. Rewrite as "SafeScreen" and "our dashboard". The bullets are run together; split them into 4 separate bullets (see below).
- Slide 4: words are glued together ("EfficientNet-LiteFederated", "machineDatasets", "predictionDeployment"). Retype it (text below).
- Slide 5: second bullet is missing its label; start it with "Impact:".
- Slide 2: add a short "Existing solutions and their limits" heading, because the criteria ask for it separately.

**Make the slides match what is actually built** (judges will check)
- Federated learning: built as **FedAvg implemented from scratch** (3 simulated clinics). Say "Flower-compatible design; Flower for multi-machine deployment is on the roadmap" or remove the Flower claim.
- Uncertainty: built as **class-conditional conformal prediction** (calibrated on a held-out set). You can keep the conformal claim. Remove "MC-Dropout".
- Backbone: **MobileNetV2** (ImageNet pretrained), not MobileNetV3 or EfficientNet-Lite.
- Slide 5 "free Colab" -> "runs on a laptop CPU or free Colab".

**Slide 3 text**
- Federated learning: three simulated clinics train one shared model; only model weights are exchanged, never X-rays.
- Conformal uncertainty: the model answers "Likely TB / Likely normal" only when reliable, otherwise "Not sure, refer to a doctor".
- Explainability: Grad-CAM heatmaps show the regions behind each prediction.
- Edge deployment: quantized TFLite model runs offline in a Streamlit app. Screening aid, not a diagnosis.

**Slide 4 text**
- ML: TensorFlow/Keras, MobileNetV2 (transfer learning)
- Federated learning: FedAvg (own implementation), 3 simulated clinics
- Uncertainty and explainability: conformal prediction, Grad-CAM
- Data: Montgomery and Shenzhen TB chest X-ray sets (NLM)
- Deployment: TFLite (quantized), Streamlit demo, triage queue

**Add after the run (use YOUR numbers):** one results slide with the comparison table from `results/summary.md`, `results/fed_curve.png`, one Grad-CAM image, and the TFLite size line.
