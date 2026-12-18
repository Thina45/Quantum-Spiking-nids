# Per-seed paired difference: QSNN-NIDS vs. matched classical SNN (R3#6)

Computed directly from already-committed per-seed results (no new training/data needed):
- QSNN-NIDS: artifacts/qsnn_{unsw,cicids2017}_v2|v1|seed{7,13,99,2024}/results.json
- Classical SNN ablation: results/revision/classical_snn/per_seed.csv

Paired means both models see the SAME seed -> same resample/split/init, so the difference
isolates the quantum-vs-classical firing function rather than seed-to-seed sampling noise.

## UNSW-NB15 (5 paired seeds)
QSNN-NIDS loses on every single seed, consistently: mean paired diff F1 = -0.0083 (std 0.0019,
i.e. QSNN-NIDS is behind by roughly the same amount regardless of seed). FPR is higher for
QSNN-NIDS on every seed too (mean +0.0393, std 0.0254). ROC-AUC lower on every seed (mean -0.0085).

## CIC-IDS2017 (5 paired seeds)
Less consistent: QSNN-NIDS behind on 3/5 seeds, ahead on 2/5 (seeds 99, 2024) for F1.
Mean paired diff F1 = -0.0047 (std 0.0113 - much higher seed-to-seed variance than UNSW).
FPR still higher for QSNN-NIDS on every seed (mean +0.0054, std 0.0037).

## Manuscript-ready sentence
"Because each seed resamples and re-splits the data identically for both networks, the paired
per-seed difference isolates the effect of the firing function itself. On UNSW-NB15 the matched
classical SNN outperforms QSNN-NIDS in F1 on all five seeds (mean paired difference -0.0083 +/-
0.0019) and has a lower false-positive rate on all five (mean +0.0393 +/- 0.0254 in QSNN-NIDS's
disfavor). On CIC-IDS2017 the F1 comparison is less consistent (QSNN-NIDS ahead on 2 of 5 seeds),
but its false-positive rate remains higher than the classical network's on every seed."

Full per-seed numbers: per_seed_paired_diff.csv
