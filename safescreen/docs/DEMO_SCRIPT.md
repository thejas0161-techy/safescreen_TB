# 4-minute demo script

**0:00 Problem (30 s).** "TB screening in India depends on chest X-rays and scarce radiologists. AI can help, but hospitals cannot pool patient scans, and most AI always gives a confident answer even when it is wrong."

**0:30 Federated tab (60 s).** Show the three clinics. "Clinic 1 is small. Clinics 2 and 3 are from a different hospital. No X-ray ever leaves a clinic: 0 images shared, only model weights of X MB per round." Drag the round slider and show the curve rising. Show the chart: Clinic 1 alone vs Federated vs Central.

**1:30 Screen a patient (90 s).**
1. Pick a confident TB sample: red result, heatmap, "refer for confirmation".
2. Pick a confident normal sample: green.
3. Pick a hard sample: yellow "Not sure, refer to a doctor". "The model knows when it does not know. That is conformal prediction, calibrated so that at most alpha of TB cases are called normal."
4. Switch the engine to TFLite: "Same answer, X MB, runs offline in milliseconds, no internet needed."

**3:00 Triage queue (30 s).** Tick "use all demo samples": sorted queue, "Refer first / Doctor review / Routine". "This is what a health worker actually uses."

**3:30 Honesty (30 s).** Results tab: recall and missed cases, per-source results, the safety dial. "Small public datasets, simulated clinics, needs clinical validation. We built it as a screening aid, not a diagnosis."

**Backup:** record this whole run as a video before the deadline. Keep the 5-8 sample images and the trained models on the laptop so the demo works with no Wi-Fi.
