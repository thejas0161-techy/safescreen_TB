# SafeScreen: privacy-preserving, uncertainty-aware TB screening

Team 4-BIT BROS | Hack Kshetra 3.0 | AI for Healthcare

Three simulated clinics train one TB-screening model **without sharing a single X-ray** (federated learning).
The model says **"Likely TB / Likely normal / Not sure, refer to a doctor"** using conformal prediction,
shows **Grad-CAM** heatmaps, and runs **offline** as a quantized **TFLite** model in a Streamlit demo.

> Screening and referral aid, NOT a diagnosis tool. Not clinically validated.

## 0. One-time setup (VS Code)

1. Install **Python 3.10, 3.11 or 3.12** and **VS Code** (extensions: Python, Jupyter).
2. Open this folder in VS Code (File > Open Folder), then open a terminal (Ctrl+`):
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows      (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
3. `Ctrl+Shift+P` > "Python: Select Interpreter" > choose `.venv`.
4. **Check the pretrained weights download works** (needs internet once):
```bash
python -c "from src.model import build; build(); print('model OK')"
```
5. Pipeline smoke test with FAKE data (about 5 minutes; results are meaningless, it only proves everything runs):
```bash
python run_all.py --synthetic --fast
streamlit run app/app.py
```
The app shows a red "FAKE data" banner in this mode. Then **delete the fake outputs** before the real run:
```bash
rmdir /s /q data\raw\synthetic    (Mac/Linux: rm -rf data/raw/synthetic)
```

## 1. Get the real data

Montgomery + Shenzhen TB chest X-rays (labels are in the file name: `_0` normal, `_1` TB).

**Option A: Kaggle** (create `kaggle.json` at Kaggle > Settings > API > Create New Token; put it in `~/.kaggle/` or `C:\Users\<you>\.kaggle\`):
```bash
pip install kaggle
kaggle datasets download -d kmader/pulmonary-chest-xray-abnormalities -p data/raw
```
Unzip into `data/raw/kaggle_cxr/` (so PNGs live somewhere below that folder; the code searches recursively).

**Option B:** download the two sets from the NLM page (archive.nlm.nih.gov/repos/chestImages.php) and unzip into `data/raw/kaggle_cxr/`.

Do NOT mix in the Dhaka/Qatar "TB Chest X-ray Database": it contains NLM images, which would leak test images into training.

## 2. Run everything

```bash
python run_all.py --root data/raw/kaggle_cxr
```
Steps it runs (each can be run alone with `python -m src.<name>`):

| Step | Module | Output |
|---|---|---|
| 1 | `data_prep` | `data/processed/*.npz` (3 clinics, val, cal, test). Check the printed counts: about 138 and 662 |
| 2 | `train_local` | Clinic 1 alone (the "no collaboration" baseline) |
| 3 | `train_central` | All data pooled (upper bound, not private) |
| 4 | `federated` | FedAvg across 3 clinics, `models/federated.keras` |
| 5 | `evaluate` | metrics, ROC, confusion matrix, conformal band, Grad-CAM examples, `models/final.json` |
| 6 | `export_tflite` | `models/safescreen.tflite` + size/accuracy comparison |
| 7 | `make_samples` | demo X-rays from the TEST set in `app/sample_xrays/` |

**Time on a laptop CPU:** roughly 30 to 60 minutes in total (the federated step is the longest). Start it, then work on slides while it runs. If you have a GPU or use Colab, it is much faster.

## 3. Demo

```bash
streamlit run app/app.py
```
Tabs: **Screen a patient** (result + Grad-CAM + engine switch Keras/TFLite), **Triage queue** (batch, sorted by urgency, CSV),
**Federated learning** (round slider, "0 images shared"), **Results** (metrics, safety dial, Grad-CAM gallery), **About & limits**.

See `docs/DEMO_SCRIPT.md`, `docs/SLIDES_FIXES.md`, `docs/JUDGE_QA.md`.

## 4. Getting good results (honestly)

- Open `results/summary.md` and `results/metrics.json`. Use YOUR numbers only.
- If federated is clearly worse than central, raise `FED_ROUNDS` (try 20) or `FED_LOCAL_EPOCHS` (try 3) in `src/config.py` and rerun steps 4 to 7.
- If the single-clinic model is strong, that is fine: report honestly. The pitch is privacy + safety, not "federated always wins".
- Per-source results (Montgomery vs Shenzhen) are in `metrics.json`. A big gap means the model partly learns the hospital; say so.
- Safer model: set `CONFORMAL_ALPHA = 0.05` in `config.py` and rerun `evaluate`, `export_tflite`, `make_samples`.

## 5. Project structure
```
safescreen/
├── run_all.py            one-command pipeline
├── requirements.txt
├── src/                  config, preprocess, data_prep, model, train_utils, train_local, train_central,
│                         federated, uncertainty (conformal), gradcam, evaluate, export_tflite, make_samples
├── app/app.py            Streamlit demo (+ app/sample_xrays/)
├── tests/                pytest smoke tests (python -m pytest -q)
├── data/{raw,processed}  (not committed)
├── models/  results/  docs/  .vscode/ (tasks + debug configs)
```
In VS Code: `Ctrl+Shift+P` > "Tasks: Run Task" lists every step; Run and Debug has "Streamlit demo app".

## Credits and limits
Data: Jaeger et al., Quant Imaging Med Surg 2014 (U.S. National Library of Medicine).
Small public datasets, simulated clinics on one computer, no clinical validation. See the About tab.
