# Likely judge questions (answer with your own measured numbers)

1. **Why federated learning?** Hospitals cannot legally pool patient scans. Each clinic keeps its images and shares only weights. The app shows 0 images shared.
2. **Is it really federated? It runs on one laptop.** Yes, it is a simulation: each clinic's data is processed separately and only weights are averaged (FedAvg). A real deployment needs secure networking and governance; roadmap: Flower, secure aggregation, differential privacy.
3. **What does "Not sure" mean mathematically?** Class-conditional conformal prediction: calibrated on 10% held-out data so that, if new X-rays resemble the calibration data, at most alpha (10%) of true TB cases are called "Likely normal". We report the measured rate on the untouched test set.
4. **Accuracy?** We lead with recall and missed TB cases, not accuracy. Quote the table from `results/summary.md` and the confidence interval.
5. **Why not just use the biggest dataset?** The large Kaggle set overlaps with NLM images, so mixing would leak test data. We used two genuinely different hospitals as two clinics.
6. **Does it work on Indian patients?** Not tested. Public datasets are from the US and China. Needs clinical validation. That is the first roadmap item.
7. **Does the heatmap prove it is correct?** No. It shows where the model looked. We show failure cases too (results/gradcam/missed_tb.png).
8. **Why TFLite?** Clinics with poor connectivity: small model, runs offline in milliseconds. Report the measured size and that the decision matches on X% of test images.
9. **What is the model learning, the disease or the hospital?** A real risk with two sources; per-source results are in the Results data. Roadmap: more scanners and sites.
10. **Is the calibration set big enough?** It is small (about 80 images), so the guarantee is approximate. Say so.
