# Retry 3 positive control: the world models do not pass, and the planted cue is barely visible to any method (November 21, 2026)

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

## Ceiling and floor diagnostics (added after an independent advice pass; diagnostic only, not part of the decision)

These reuse run 2's held-out synthetic fold ([control_diag_ceiling.json](control_diag_ceiling.json)).

| Arm | AUROC | vs G (95% CI) |
|---|---|---|
| G geometry | 0.761 | — |
| Pixel floor: raw T2/FLAIR block mean and max from the current scan | 0.788 | +0.027 [+0.017, +0.037] |
| C: frozen current tokens, PCA-16 | 0.804 | +0.043 [+0.017, +0.069] |
| J / X world models | 0.806 / 0.806 | +0.045 / +0.045 |
| Probe: all 256 frozen current-token channels, no PCA | 0.822 | +0.061 [+0.033, +0.091] |
| Oracle: true next-scan frozen tokens, PCA-16 | 0.938 | +0.178 [+0.145, +0.209] |

**Revised interpretation.** This supersedes the "frozen encoder is the limit" reading above.
- **The bar is reachable.** The +0.10 rule is attainable in principle: the oracle gains +0.18, so the frozen encoder clearly registers the spot once it is lesion-bright.
- **The cue is too faint for anything.** The +0.5 SD cue is nearly invisible at the 8 mm block scale to *any* method; raw intensities gain only +0.027.
- **The encoder is not the bottleneck.** It extracts more than raw pixels (+0.061 with all channels).
- **The world models neither lose nor amplify the cue.** They pass through roughly what current tokens carry; PCA-16 costs about 0.015.
- **What failed.** The control was too faint to discriminate a working pipeline from a blind one. This is a design flaw in the control, not evidence that the encoder is blind.

**Other issues found by the advice pass.**
- Spots sit at about 8 mm, not 8–16 mm, because placement takes the first point inside the band.
- On real data, current and next scans are cropped independently (`crop_lo` is unused), so 8 mm blocks may be misaligned between visits.
- Predicted tokens are in-sample for readout-training pairs but out-of-sample for held-out pairs.
- The "MDE 0.0005" measures how noise columns perturb the logistic fit, not a detectable effect.
- **Forking paths.** Amendments 5–8 followed control outcomes, and the same 26-patient synthetic fold judged every variant. That fold should be treated as a tuning set, and any pass confirmed on a fresh fold.

## Dose-series control (amendment 9): rule fails on X; J's predictor found defective

Held-out synthetic fold 1, never used before: 26 patients. Spots are placed uniformly 1–24 mm from the lesion, which makes geometry uninformative (G AUROC 0.465). Aggregates: `dose_*_result.json`.

| Dose | G | Pixels | C | Probe | J | X | Oracle |
|---|---|---|---|---|---|---|---|
| +0.5 SD | 0.465 | 0.694 | 0.721 | 0.722 | 0.721 | 0.652 | 0.978 |
| +1.0 SD | 0.465 | 0.846 | 0.844 | 0.880 | 0.841 | 0.776 | 0.978 |
| +2.0 SD | 0.465 | 0.962 | 0.959 | 0.984 | 0.960 | 0.934 | 0.978 |

**Rule outcome.**
- **The reference dose is +0.5 SD.** It is the lowest dose where pixels gain at least +0.10 over G: +0.229 [+0.157, +0.305].
- **The bar** is half the oracle's gain: 0.5 × 0.513 = 0.257.
- **J:** +0.257 [+0.166, +0.351], passing by 0.0005.
- **X:** +0.187 [+0.107, +0.277], failing.
- **The control therefore fails under the pre-declared rule.**

**Placement mattered.** With uniform placement, even the +0.5 SD cue is visible to raw pixels (+0.23), unlike the near-lesion placement of runs 1–2 (+0.027). Near the lesion, the cue blends into existing FLAIR hyperintensity.

**J's predictor is defective** (`scripts/experiments/retry3/diag_token_distance.py`). Layer-normalized distances to the true next-scan tokens, held-out fold 1:

| Dose | Planted blocks, J | Planted blocks, copy current | Other blocks, J | Other blocks, copy current |
|---|---|---|---|---|
| +0.5 SD | 14.6 | 14.3 | 7.3 | 0.41 |
| +1.0 SD | 11.3 | 10.8 | 7.2 | 0.33 |
| +2.0 SD | 4.8 | 3.4 | 7.2 | 0.13 |

- **J is worse than copying.** Its predictions are further from the true next scan than simply copying the current tokens: about 17× worse on unchanged blocks.
- **Cause.** The variance term (weight 1.0, amendments 5 and 7) pushes each normalized channel's spread across tokens toward 1. Real token channels have less spread, so the term distorts predictions. With a frozen target, collapse is impossible and the term has no purpose.
- **Why J still matched C.** Its readout AUROC matched C only because the distorted tokens still linearly encode the current scan. The "J ≈ C" pattern in every run is therefore uninformative about dynamics.

## Dose-series rerun without J's variance term (amendment 10): rule fails on X; J learns persistence

Held-out synthetic fold 2, never used before: 26 patients. G = 0.550. Aggregates: `dose_*_result_fold2.json`.

| Dose | G | Pixels | C | Probe | J | X | Oracle |
|---|---|---|---|---|---|---|---|
| +0.5 SD | 0.550 | 0.719 | 0.804 | 0.838 | 0.804 | 0.715 | 0.990 |
| +1.0 SD | 0.550 | 0.861 | 0.905 | 0.939 | 0.905 | 0.890 | 0.990 |
| +2.0 SD | 0.550 | 0.971 | 0.980 | 0.988 | 0.980 | 0.968 | 0.990 |

**Rule outcome.**
- **The reference dose is +0.5 SD**, where pixels gain +0.169 [+0.011, +0.320].
- **The bar** is 0.5 × 0.440 = 0.220.
- **J:** +0.254 [+0.154, +0.352], passing.
- **X:** +0.165 [+0.046, +0.284], failing.
- **The control fails under the pre-declared rule.**

**Reported token check: J copies the current tokens.** Layer-normalized distances to the true next-scan tokens:

| Dose | Planted blocks, J | Planted blocks, copy current | Other blocks, J | Other blocks, copy current |
|---|---|---|---|---|
| +0.5 SD | 14.07 | 14.12 | 0.60 | 0.43 |
| +1.0 SD | 10.21 | 10.25 | 0.52 | 0.34 |
| +2.0 SD | 3.19 | 3.20 | 0.36 | 0.13 |

- **J converges to persistence.** Its training loss is 0.0002–0.0016, its planted-block predictions are only 0.3–0.4% closer than copying, it is slightly worse elsewhere, and its readout equals C's to three decimals.
- **The reason is loss dilution.** The planted change covers about 2 of 9,600 tokens, so a loss averaged over all tokens gives the predictor almost no gradient toward the change.
- **J's rule "pass" is inherited from the current tokens,** not from learned dynamics.
- **X's pixel latent loses some of the visible signal**, about 0.09 below C at +0.5 SD.

## Overall conclusion of the positive-control program

Across four control rounds (two at a single dose, two in the dose series), neither world model learned to predict a change that is fully determined by the current image:
- **J (JEPA, frozen target)** either collapsed (EMA target), was distorted by its regularizer, or converged to copying the current scan.
- **X (pixel prediction)** passed through somewhat less of the visible information than the current-scan tokens themselves.

Readout skill tracked what the *current* scan's tokens already contain (C and Probe) at every dose. Under this design, a real-data run could not show dynamics beyond the current image, so Stage B stops. Fold 0 served as a tuning set, and folds 1 and 2 were each used once for a decision.

## Copy-contrastive objective (amendment 11): rule fails; the objective was degenerate

Held-out synthetic fold 3, never used before: 26 patients. G = 0.455. Aggregates: `dose_*_result_fold3.json`.

| Dose | G | Pixels | C | Probe | J | X | Oracle |
|---|---|---|---|---|---|---|---|
| +0.5 SD | 0.455 | 0.736 | 0.814 | 0.867 | 0.465 | 0.651 | 0.993 |
| +1.0 SD | 0.455 | 0.871 | 0.905 | 0.957 | 0.650 | 0.873 | 0.993 |
| +2.0 SD | 0.455 | 0.978 | 0.985 | 0.996 | 0.976 | 0.992 | 0.993 |

**Rule outcome.**
- **The reference dose is +0.5 SD**, where pixels gain +0.282 [+0.133, +0.422].
- **The bar** is 0.5 × 0.539 = 0.270.
- **J:** +0.010 [−0.172, +0.189], failing.
- **X:** +0.197 [+0.031, +0.357], failing.

**Token check.**
- **J's predictions moved far from every target.** Distance to the true next scan on unchanged blocks is about 19.6, against 0.5 for copying. On planted blocks, J and X are 51–568% further than copying.
- **J lost the current-scan information** at low dose: its readout is near G.

**Why.** With summed squared distances as logits, the copy-versus-positive logit gap is linear in the prediction, Σ P·(Tn − Tc).
- **Effect on training.** Minimizing the loss therefore pushes every (layer-normalized) predicted token toward the next-minus-current direction.
- **Why that direction is everywhere.** It is nonzero at every token, because the encoder's instance normalization spreads the planted change through the volume.
- **Result.** The contrast is won by abandoning token content.

This is a design error in the objective as specified, not evidence about contrastive learning in general. A sound formulation would use bounded, unit-normalized per-patch similarities, or a change-weighted regression.

## Control v2 and the change-weighted objective J2 (amendment 12): preflight fails; J2 memorizes, does not generalize (November 22)

**Setup.** Control v2 puts the lesion 16 mm outward from the cue (action variant: only when a synthetic action is on). The current-scan tokens at the target therefore cannot answer by themselves. J2 regresses the normalized change, with half the loss weight on changed tokens. Preflight ran on tuning folds 0–3 with fold 4 held out; fold 4 was never opened. Aggregates: `v2_preflight_*.json`.

| Variant | Training pairs, target: J2 / copy | Training pairs, other blocks | Validation patients (unseen), target | Validation, other blocks | Preflight (≤ 0.5) |
|---|---|---|---|---|---|
| Action, +2 SD (primary) | 13.1 / 18.8 = 0.70 | 1.87× | 0.99 | 1.75× | **fail** |
| Action, +1 SD | 8.5 / 18.5 = 0.46 | 1.71× | 0.99 | 1.95× | pass (secondary) |
| No-action, +2 SD | 12.8 / 18.5 = 0.69 | 1.61× | 0.98 | 1.74× | fail |

- **J2 does learn change in-sample.** This is the first objective that moves predictions toward the future at target blocks: 30–54% closer than copying on training pairs.
- **It does not generalize.** Validation loss is best at step 500 and flat afterwards. On unseen validation patients from the tuning folds, J2 is no closer than copying at targets (ratio 0.98–0.99) and drifts elsewhere (1.7–1.95×). This holds even for the deterministic no-action rule.
- **Interpretation.** With about 230 training pairs, the latent predictor memorizes pairs rather than learning the transport rule.
- **Decision.** Under amendment 12 the primary preflight failed, so fold 4 stays closed and objective work stops. Code: `scripts/experiments/retry3/diag_val_generalization.py`.

## Real-data current-image signal on aligned blocks (amendment 12 real-data track)

**Fixing the crops.** Per-visit crops had misaligned 290/312 MU pairs (median 2 mm, p90 4 mm, max 12 mm). A per-patient crop box now aligns all 312.

| Candidate blocks (124 MU patients) | G | C (frozen current tokens) | Probe | C − G (95% CI) | MDE (from C − G) |
|---|---|---|---|---|---|
| All within 24 mm | 0.810 | 0.823 | 0.822 | +0.014 [+0.008, +0.020] | 0.009 |
| Beyond 8 mm of the lesion | 0.733 | 0.770 | 0.761 | +0.037 [+0.018, +0.057] | 0.028 |

- **The current image adds a small but reliable amount** beyond geometry to predicting where new abnormality appears, mainly away from the lesion boundary.
- **This is current-state information, not dynamics.** No world-model arm was scored on real data. Aggregates: `real_GCP_aligned*.json`.

## LUMIERE block-endpoint label noise

DeepBraTumIA vs HD-GLIO-AUTO in atlas space, 599 visits, 469 pairs, 91 patients; see `lumiere_block_noise/`.
- **Block "abnormal" agreement:** kappa 0.76.
- **New-abnormality labels:** kappa 0.61.
- **An AUROC ceiling well below 1.** A perfect-information score from the second segmenter reaches only 0.909 [0.888, 0.928] patient-uniform AUROC against DeepBraTumIA labels (bottom decile about 0.79).
- **Scope.** This is segmenter disagreement, a proxy, not test–retest.

**What this does not show.**
- It does not show that images carry no information about where glioma changes.
- It does not show that JEPA world models cannot learn it with a trainable encoder.
- Real infiltration may also be more or less conspicuous than this synthetic cue.

## Probabilistic world model on real MU (amendment 13, exploratory): null

The question: does a world model that outputs a per-block probability of new abnormality (cross-entropy, so it can express uncertainty instead of collapsing to a copy) and sees the previous visit and delivered treatment beat the current-scan readout C? Same 311 aligned MU pairs, 124 scoring patients, folds, candidates and patient-uniform AUROC as the real-data track. Three seeds per fold, logits averaged. Aggregate: `real_prob_wm_a13.json`; code `scripts/experiments/retry3/prob_wm.py`.

| Arm | Inputs | Patient-uniform AUROC |
|---|---|---|
| C | linear: geometry + PCA-16 of current tokens | 0.823 |
| CH | C + previous-visit block fraction and distance | 0.825 |
| PC | network: current tokens + geometry | 0.822 |
| PW | PC + previous visit's tokens and mask + treatment + gap | 0.815 |
| PWs | PW with another patient's history and treatment | 0.805 |

| Contrast | Mean difference [95% CI] |
|---|---|
| **PW − C (primary)** | **−0.009 [−0.018, +0.001]** |
| PW − PWs | +0.010 [+0.002, +0.018] |
| PC − C | −0.001 [−0.011, +0.008] |
| PW − PC | −0.008 [−0.014, −0.001] |
| CH − C | +0.002 [−0.001, +0.004] |
| Pairs with a previous visit (87 patients): PW − C | −0.020 [−0.032, −0.007] |
| Pairs with a previous visit: CH − C | +0.007 [+0.003, +0.011] |

- **Verdict under the pre-declared rule: null.** The world model does not beat the linear current-scan readout; the interval excludes any gain above +0.001, well under the +0.02 useful-gain threshold (detection limit 0.009).
- **Real history and treatment are better than another patient's** (PW − PWs interval above zero), so the network uses them. But adding them makes it worse than the current-state network (PW − PC < 0), so the information they carry is smaller than the overfitting they add.
- **Overfitting is visible in training.** Inner-validation cross-entropy is best at steps 50–450 of 1,500 in all 45 runs, and rises several-fold by the end while training loss keeps falling.
- **A simple linear history feature helps slightly where history exists:** CH beats C by +0.007 [+0.003, +0.011] on the 87 patients with a previous visit. That is below the useful-gain threshold and secondary, but it is the only history signal detected.
- **Secondary not reported.** The "beyond 8 mm" subset was coded as distance ≥ 8 mm, which every candidate satisfies (block distances are multiples of 8), so it duplicated the main result. The earlier real-data track used > 8 mm. It was not rerun.
- **Interpretation.** Switching to a probabilistic output removed the copy failure mode but did not reveal learnable dynamics: at 311 pairs, more inputs mean more overfitting, and the current scan remains the best predictor of where new abnormality appears.
