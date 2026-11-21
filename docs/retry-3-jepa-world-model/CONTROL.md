# Retry 3 positive control: frozen-encoder world models do not pass (November 21, 2026)

Protocol: [BRIEF.md](BRIEF.md), with amendments 5–7 recorded before any real-data training or scoring. The real-data threshold was frozen first ([threshold_retry3.json](threshold_retry3.json)).

**On real data, geometry alone (G) predicts where new abnormality appears with patient-uniform AUROC 0.812.** That is 123 patients and 230,184 candidate blocks.
- **The 0.02 floor sets the threshold.** The noise-column proxy gave a negligible minimum detectable effect (0.0005), so the pre-declared 0.02 AUROC floor applies.
- **No world model was trained or scored on real data.**

## The control

**Setup.**
- **Pairs.** 311 synthetic pairs built from MU current scans, each with a faint (+0.5 SD) 6–10 mm hyperintensity planted in T2 and FLAIR, 8–16 mm outside the lesion.
- **The fake future.** The synthetic next scan turns that spot into lesion.
- **Training and scoring.** J and X trained on synthetic folds 1–4 and were scored on held-out fold 0: 26 patients, 52,749 candidate blocks, 129 planted positives.

| Run | G | C (current tokens, no dynamics) | J (JEPA) | X (pixel) | Rule | Result |
|---|---|---|---|---|---|---|
| 1: 16 mm stage-4 tokens, EMA target | 0.761 | — | 0.803 (J collapsed at step 4,500 and was rerun with a frozen target) | 0.808 | J, X ≥ 0.75 and G ≤ 0.60 | fail (G's bound was unattainable) |
| 2: 8 mm stage-3 tokens (amendments 6–7) | 0.761 | 0.804 | 0.806, +0.045 [+0.016, +0.073] | 0.806, +0.045 [+0.011, +0.077] | J, X ≥ G + 0.10 with CI > 0 | **fail** |
| Diagnostic, not part of the decision: run 2 read out with 64 PCA components | 0.761 | 0.814 | 0.819, +0.058 [+0.032, +0.083] | 0.802, +0.041 [−0.003, +0.085] | — | — |

**Engineering events, all before real-data training.**
- **Run 1's JEPA collapsed for real** under an EMA target (effective rank 74 → 8.7). Freezing the target fixed it.
- **The first 8 mm JEPA run's "collapse" was a guard artifact.** A mis-scaled variance term inflated one raw direction. Computed in the normalized space the loss uses, effective rank stays at about 232 throughout.

## Interpretation

- **The world models see the planted cue, but weakly.** Both gain about +0.045 AUROC over geometry, with intervals above zero, against a required +0.10.
- **The limit is the frozen encoder.** C, which uses the current scan's frozen tokens with no dynamics model, gains just as much. Doubling token resolution (16 → 8 mm) did not change the gain. A 4× larger readout adds only about +0.01.
- **So the frozen OpenMind ResEnc-L features barely register a faint focal hyperintensity of this size.** Any world model trained on top of them inherits that blindness.
- **Per the brief, Stage B stops.** A real-data null from this pipeline could not distinguish "no predictive information in images" from "the representation cannot see it".

**What this does not show.**
- It does not show that images carry no information about where glioma changes.
- It does not show that JEPA world models cannot learn it with a trainable encoder.
- Real infiltration may also be more or less conspicuous than this synthetic cue.
