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

Held-out synthetic fold 1, never used before: 28 scored patients (corrected 2026-12-01; earlier text said 26). Spots are placed uniformly 1–24 mm from the lesion, which makes geometry uninformative (G AUROC 0.465). Aggregates: `dose_*_result.json`.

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

Held-out synthetic fold 2, never used before: 21 scored patients (corrected 2026-12-01; earlier text said 26). G = 0.550. Aggregates: `dose_*_result_fold2.json`.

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

Held-out synthetic fold 3, never used before: 16 scored patients (corrected 2026-12-01; earlier text said 26). G = 0.455. Aggregates: `dose_*_result_fold3.json`.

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
| Beyond 8 mm of the lesion (113 patients; corrected 2026-12-01) | 0.733 | 0.770 | 0.761 | +0.037 [+0.018, +0.057] | 0.028 |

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

- **Verdict under the pre-declared rule: null.** The world model does not beat the linear current-scan readout; the interval excludes any gain above +0.001, well under the +0.02 useful-gain threshold. This contrast's own detection limit is about 0.014 (2.8 × its bootstrap standard error); an earlier draft quoted 0.009, which belongs to C − G (amendment 14f).
- **Real history and treatment beat another patient's overall** (PW − PWs interval above zero), but not clearly where history exists: on the 87 patients with a previous visit, PW − PWs is +0.008 [−0.001, +0.017]. PWs also mixed removed and foreign history, because donors were drawn from all pairs, so it is not a clean test of either. Adding the inputs made the network worse than the current-state network (PW − PC < 0): whatever they carry is smaller than the overfitting they add.
- **Overfitting is visible in training.** Inner-validation cross-entropy is best at steps 50–450 of 1,500 in all 45 runs, and rises several-fold by the end while training loss keeps falling.
- **A simple linear history feature helps slightly where history exists:** CH beats C by +0.007 [+0.003, +0.011] on the 87 patients with a previous visit. That is below the useful-gain threshold and secondary, but it is the only history signal detected.
- **Secondary not reported.** The "beyond 8 mm" subset was coded as distance ≥ 8 mm, which every candidate satisfies, so it duplicated the main result. (Corrected 2026-12-01: block distances are Euclidean on the 8 mm grid, e.g. 8, 11.3, 13.9, 16 mm, not multiples of 8; the duplication holds because no candidate is closer than 8 mm.) The earlier real-data track used > 8 mm. It was not rerun.
- **Conditional on timing.** The realized interval to the next scan is an input to every arm, so all real-data results are conditional on when the next scan happened.
- **Interpretation.** Switching to a probabilistic output removed the copy failure mode but did not reveal learnable dynamics: at 311 pairs, more inputs mean more overfitting, and the current scan remains the best predictor of where new abnormality appears.

## Amendment 14: positive control for the probabilistic network, MU block-noise ceiling, real Oracle and linear history

### (a) Positive control (control v2, action variant +2 SD, held-out synthetic fold 4, 19 patients): fail

Aggregate: `control_v2_prob_wm_a14a.json`.

| Arm | Patient-uniform AUROC |
|---|---|
| G (geometry) | 0.567 |
| C (linear, current tokens) | 0.582 |
| C+A (linear, current tokens + action) | 0.745 |
| Oracle (linear, true next tokens) | 0.991 |
| PC (network, no action) | 0.465 |
| PW (network, with action) | 0.593 |
| PWs (network, another pair's action) | 0.476 |

- **Rule:** PW − (C+A) = −0.153 [−0.214, −0.095] (needed ≥ +0.10); PW − G = +0.026, needed ≥ half of Oracle − G (+0.424). Only PW − PWs passed (+0.116 [+0.077, +0.160]). **Fail.**
- **The network uses the action but cannot locate the change.** It is worse than the linear readout given the same information, and without the action it is below geometry. Inner-validation loss was best at steps 50–150, so it overfits about 230 training pairs almost immediately.
- **C+A's gain is mostly pair-level gating.** Positives only occur in action-on pairs, and patients contribute several pairs, so a per-pair constant raises within-patient AUROC without locating anything (C alone is 0.582).
- **Consequence.** By the brief's own logic, amendment 13's real-data null for this network is uninformative: the architecture never showed it could learn a deterministic spatial rule at this sample size. The pre-declared synthetic learning curve (b) follows.

### (c) MU block-label noise ceiling (reviewed MU masks vs HD-GLIO-AUTO, 311 pairs, 124 patients)

Aggregate: `mu_block_noise_a14c.json`; code `scripts/experiments/retry3/mu_block_noise.py`.

| Quantity | Result |
|---|---|
| AUROC ceiling (HD-GLIO next-visit fraction scored on MU labels), all candidates | 0.896 [0.874, 0.917]; median 0.940; patient P10–P90 0.74–0.99 |
| Lesion-adjacent candidates (8 mm) | 0.896 [0.875, 0.916] |
| Farther candidates (> 8 mm; mislabeled 16–24 mm until 2026-12-01, and the JSON key `farther_16_24mm` keeps the old name) | 0.880 [0.852, 0.907]; P10 0.57 |
| Visit block kappa ("abnormal"), patient-uniform | 0.76 |
| New-abnormality kappa, pooled | 0.78 |
| MU positives also HD-GLIO positive / HD-GLIO positives also MU positive | 0.68 / 0.97 |

- **MU's labels cap this endpoint near 0.90 AUROC**, similar to LUMIERE's 0.91. HD-GLIO is systematically smaller, so many MU positives are HD-GLIO negative.
- **Scope.** Segmenter disagreement is a proxy for label noise, not test–retest; a real model has less information than a second segmenter's next-visit mask, so this is an optimistic ceiling.

### (d–e) Real-data Oracle and linear history (311 pairs, 124 patients)

Aggregate: `real_linear_oracle_history_a14de.json`. Detection limits are 2.8 × each contrast's bootstrap standard error.

| Arm | Patient-uniform AUROC |
|---|---|
| G | 0.810 |
| C | 0.823 |
| CH (C + previous-visit block fraction and distance) | 0.825 |
| CHT (CH + PCA-16 of previous tokens and of current − previous) | 0.826 |
| Oracle (G + PCA-16 of the true next scan's tokens) | 0.883 |

| Contrast | All pairs | 87 patients with a previous visit |
|---|---|---|
| CH − C | +0.002 [−0.001, +0.004] | +0.007 [+0.003, +0.011] (limit 0.006) |
| CHT − C | +0.002 [−0.000, +0.005] | +0.005 [+0.001, +0.009] (limit 0.006) |
| CHT − CH | +0.001 [−0.001, +0.003] | −0.002 [−0.006, +0.002] |
| Oracle − C | +0.060 [+0.048, +0.074] | +0.047 [+0.034, +0.059] |

- **The ladder for this endpoint:** geometry 0.810 → current scan 0.823 → true next scan's tokens 0.883 → label-noise ceiling about 0.90. A perfect dynamics model in this representation could add up to about 0.06 over the current scan; nothing tested recovers any of it.
- **Previous-visit tokens add nothing beyond the previous mask** (CHT − CH ≈ 0). The small history gain is the previous lesion outline, which may partly be the segmentation re-measuring a flickering boundary rather than dynamics.

### (b) Synthetic learning curve (pre-declared because (a) failed; descriptive)

Control v2 was regenerated with ten seeded cue placements per current visit (3,110 pairs). PW was trained on folds 0–3 at 1, 5 and 10 placements per visit (232, 1,160 and 2,320 pairs; same configuration, three seeds) and scored on the original held-out fold-4 pairs (19 patients). Linear arms as in (a). Aggregate: `control_v2_learning_curve_a14b.json`.

| Training pairs | PW AUROC | PW − (C+A) [95% CI] | PW − G [95% CI] | Meets the amendment 14a bars? | Best inner-validation step (of 1,500) |
|---|---|---|---|---|---|
| 232 | 0.674 | −0.072 [−0.173, +0.019] | +0.107 [−0.010, +0.222] | no | 100–150 |
| 1,160 | 0.855 | **+0.110 [+0.053, +0.171]** | +0.289 [+0.207, +0.377] | yes (≥ +0.10 over C+A; ≥ half of Oracle − G = 0.212) | 550–950 |
| 2,320 | 0.853 | **+0.107 [+0.054, +0.170]** | +0.286 [+0.221, +0.357] | yes | 950–1,500 |

- **With about 1,000 training pairs, the same network learns the rule it could not learn from 230.** It locates where the lesion will appear and gates it on the action, beating the linear readout with the same information by about +0.11. Overfitting moves from step ~150 to near the end of training.
- **It plateaus between 1,160 and 2,320 pairs,** at about 0.85, short of the Oracle's 0.99; at 2,320 pairs some runs were still improving at the 1,500-step cap, which was not changed.
- **Run-to-run variation is large at small n.** The 232-pair arm here (0.674) and amendment 14a's PW (0.593) differ by 0.08: same size and configuration, different cue placements.
- **Caveats.** The extra pairs reuse the same current scans with new cues, so this measures examples of the rule, not new anatomy. Fold 4 has 19 patients, so intervals are wide. The shuffled-action check was not part of (b). The rule is deterministic.
- **What this does and does not show (corrected November 22 after review).**
  - It shows this network is data-limited on this rule. It does not bound what the rule needs: a linear readout that encodes the rule learns it from about 170 pairs (`review_diagnostics/`).
  - It does not show that real data contain learnable dynamics.
  - Synthetic and real pairs are not comparable units: about 3 positive blocks per synthetic pair versus about 78 per real pair.
  - The expanded set shows each scan with ten different outcomes. That may be what stops scan memorization, and pooling real cohorts cannot provide it, since each real scan has one outcome. A test from the existing cache would be 232 pairs drawn as 10 placements of about 23 visits, versus 1 placement of 232 visits. Not run.

## Record corrections (November 22, after an independent review)

- **`threshold_retry3.json`'s detection limit (0.0005) is not valid.** It came from a G-versus-G-plus-noise proxy, which measures almost nothing. Per-contrast limits (2.8 × the bootstrap standard error) replace it, for example 0.009 for C − G and about 0.014 for PW − C. The file is a frozen record and is left unchanged.
- **`real_prob_wm_a13.json`** carries a hard-coded 0.0088 detection limit and a "beyond 8 mm" block that duplicates the main result (see the amendment 13 section). It is left as written; the corrected values are in this file and in the brief's amendment 14f.
- **The frozen encoder sees the control v2 cue.** See the correction in `info/EXPERIMENTS.md` and amendment 15.

## Amendment 15: learner fixes on control v2: fixes help, the confirmation fails

Aggregate: `control_v2_learner_fixes_a15.json`. Tuning is 4-fold patient CV inside synthetic folds 0–3 (69 scoring patients, about 175 training pairs per split). The confirmation is one run on fold 4 (19 patients, 232 training pairs).

| PW variant (tuning CV) | AUROC | − C+A (0.733) [95% CI] |
|---|---|---|
| V0 as amendment 13 | 0.604 | −0.129 [−0.169, −0.089] |
| V1 AUROC selection | 0.638 | −0.094 [−0.143, −0.048] |
| V2 V1 + 16-d tokens | 0.697 | −0.036 [−0.069, −0.003] |
| V3 V1 + flips/shifts | 0.671 | −0.062 [−0.099, −0.025] |
| **V4 all three (chosen)** | **0.699** | −0.033 [−0.073, +0.003] |

Tuning-CV references: G 0.590 and Oracle 0.978.

| Fold-4 confirmation | AUROC |
|---|---|
| G | 0.567 |
| C+A | 0.745 |
| Oracle | 0.991 |
| PW (V4) | 0.732 |
| PWs (V4, another pair's action) | 0.552 |

- **Rule:** PW − (C+A) = −0.014 [−0.061, +0.031] (needed ≥ +0.10); PW − G +0.165, short of half of Oracle − G (0.212); PW − PWs +0.180 [+0.114, +0.248]. **Fail; no real stage runs.**
- **Each fix helps, input compression most.** Together they lift the network from 0.593 (amendment 14a) to 0.732 on fold 4, which only matches the linear readout given the same information. The selection rule alone is worth about +0.03.
- **The learner now uses the action strongly** (PWs is near geometry) but does not locate the change better than C+A's pair-level gating. The rule-aware readout reached 0.903 on the same tuning folds (`review_diagnostics/`), so a large gap remains between a generic learner at this scale and a learner that encodes the rule.
- **This is the third look at fold 4,** after amendments 14a and 14b.

## Amendment 16: J2 with the amendment 15 fixes (matched latent world model): fail

Aggregate: `control_v2_j2_fixed_a16.json`. J2 has the same backbone, inputs and fixes as PW, and predicts the next scan's frozen tokens in the 16-d PCA space with the change-weighted delta loss. Checkpoints are selected by the AUROC of the predicted change magnitude; no labels are used in training.

| Arm | Tuning CV (folds 0–3, 69 patients) | Fold-4 confirmation (19 patients) |
|---|---|---|
| G | 0.590 | 0.567 |
| C+A (linear) | 0.733 | 0.745 |
| PW-V4 (supervised, amendment 15) | 0.699 | 0.732 |
| J2-V2, readout | 0.641 | — |
| **J2-V4, readout (primary; chosen)** | 0.675 | **0.687** |
| J2-V4, raw change magnitude ‖Δ̂‖ | 0.720 | 0.736 |
| J2A (readout, another pair's action) | — | 0.645 |
| Oracle | 0.978 | 0.991 |

- **Rule:** J2 − (C+A) = −0.059 [−0.101, −0.016] (needed ≥ +0.10); J2 − G +0.120, short of half of Oracle − G (0.212); J2 − J2A +0.042 [+0.017, +0.068]. **Fail; no real stage runs.**
- **J2 now generalizes, unlike before.** Selected checkpoints sit at steps 650–1,400 rather than the first check, and the raw predicted-change magnitude ranks future lesion blocks well above geometry (fold 4: +0.169 [+0.067, +0.269]).
- **Matched comparison with the supervised predictor (descriptive).** J2's label-free change magnitude roughly matches PW trained on the labels: 0.720 vs 0.699 on tuning CV, 0.736 vs 0.732 on fold 4. Both are at or below the linear readout. No paired interval exists, because the per-patient scores of the two runs were not saved together; the magnitude score was not the pre-declared primary.
- **The readout is lossy.** A linear readout of G plus the predicted 16-d tokens scores below the raw magnitude, by 0.05 on both splits.
- **This is the fourth look at fold 4.**
- **Overall.** Under the fixes, a latent (JEPA-style) world model and a supervised predictor reach similar skill on the control at about 230 pairs. Neither beats a linear readout of the current scan and the action, and both remain far from a readout that encodes the rule (0.903).

## Amendment 17: pooled MU + LUMIERE (469 LUMIERE pairs training-only, scored on 311 MU pairs, 124 patients): null by the rule, with the first learned gain over the current scan

Aggregate: `real_pool_mu_lumiere_a17.json`.

**LUMIERE preparation check.** HD-GLIO abnormal voxels inside the brain: median 1.00, 5th percentile 0.99. Block Dice of HD-GLIO versus DBT: median 0.82, P10 0.50. Orientation after the axis-1 flip: mean FLAIR and T1 intensity maps correlate with MU's at 0.78 and 0.83, against 0.37 and 0.38 without the flip.

| Arm | Patient-uniform AUROC |
|---|---|
| C_MU (linear, MU training) | 0.823 |
| C_pool (linear, MU + LUMIERE) | 0.827 |
| PW_MU (V4) | 0.826 |
| **PW_pool (V4)** | **0.835** |
| PWs_pool (other patient's history and actions) | 0.830 |
| J2_MU (readout) | 0.828 |
| J2_pool (readout) | 0.831 |
| J2A_pool (another pair's history *and* actions; see corrections 2026-12-01) | 0.830 |
| J2mag_MU / J2mag_pool (raw change magnitude) | 0.565 / 0.559 |

| Contrast | Mean [95% CI] (detection limit) |
|---|---|
| **PW_pool − C_pool** | **+0.007 [+0.002, +0.013]** (0.008) |
| PW_pool − PWs_pool | +0.005 [−0.000, +0.010] |
| PW_pool − PW_MU (pooling effect) | +0.009 [+0.003, +0.016] |
| C_pool − C_MU | +0.004 [−0.001, +0.009] |
| J2_pool − C_pool | +0.003 [+0.001, +0.005] (0.003) |
| J2_pool − J2A_pool | +0.001 [−0.001, +0.003] |
| J2_pool − PW_pool | −0.004 [−0.009, +0.001] |
| Pairs with a previous visit: PW_pool − PWs_pool | +0.011 [+0.004, +0.018] |
| Pairs with a previous visit: PW_pool − C_pool | +0.006 [−0.001, +0.014] |

- **Decision: null for both arms under the pre-declared rule.** PW_pool beats C_pool with an interval above zero, but by +0.007, below the +0.02 useful-gain threshold, and its shuffled-control interval touches zero. J2_pool's +0.003 is at its detection limit, and it does not beat J2A.
- **Pooling helps the supervised learner** (+0.009 [+0.003, +0.016] over MU-only training). This is the first learned model to beat the current-scan readout on real data with an interval above zero, though the gain is small and mostly not attributable to history or treatment overall.
- **Where a previous visit exists, PW uses it:** +0.011 [+0.004, +0.018] over another patient's history.
- **On real data, J2's predicted change magnitude carries no lesion signal** (0.56, against 0.72–0.74 on the synthetic control). Real scan-to-scan change in frozen-token space is dominated by acquisition and anatomy differences rather than lesion change, so the latent objective spends its capacity on nuisance. J2's readout stays at the current-scan level.
- **Also first available here:** amendment 15's PW with the fixes, trained on MU only, scores 0.826 against C's 0.823 (+0.003 [−0.005, +0.010]). Amendment 15's real stage never ran, because its control failed; this run supplies that number as a secondary.

## Amendments 18 and 18b: four-cohort pool (MU + LUMIERE + UCSF + SAILOR; 903 training-only pairs, scored on 311 MU pairs, 124 patients): detected below the useful gain, and not attributable to history or treatment

Aggregates: `real_pool_stage2_a18.json` (amendment 18) and `real_pool_attribution_a18b.json` (amendment 18b). Training pairs by cohort: MU 311, LUMIERE 464, UCSF 298, SAILOR 141.

**Preparation checks** (both cohorts entered the pool):

| Cohort | Pairs | Skipped sessions | Placement median | Orientation (as-is / front-back flip / top-bottom flip) | Second-segmenter block Dice |
|---|---|---|---|---|---|
| UCSF-ALPTDG | 298 | 0 | 1.00 | 0.98 / 0.80 / 0.81 | none released |
| SAILOR | 141 (24 patients) | 69 partial coverage, 1 empty | 1.00 | 0.90 / 0.79 / 0.81 | 0.82 (ONCOHabitats) |

The SAILOR download matched its published SHA-512. UCSF label meanings were confirmed from intensities before encoding (BRIEF amendment 18).

**Amendment 18 arms.**

| Arm | Four-cohort pool | Amendment 17 pool (MU + LUMIERE, same job) | MU only |
|---|---|---|---|
| C (linear current scan) | 0.823 | 0.827 | 0.823 |
| **PW (V4 supervised predictor)** | **0.832** | 0.835 | 0.826 |
| PWs (another patient's history and actions) | 0.823 | | |
| J2 readout | 0.825 | 0.831 | 0.828 |
| J2A (another pair's history and actions) | 0.824 | | |
| J2mag (raw change magnitude) | 0.578 | 0.559 | 0.565 |

| Contrast | Mean [95% CI] (detection limit) |
|---|---|
| **PW_pool − C_pool** | **+0.009 [+0.003, +0.015]** (0.009) |
| PW_pool − PWs_pool | +0.009 [+0.003, +0.015] |
| J2_pool − C_pool | +0.002 [−0.000, +0.004] (0.003) |
| J2_pool − J2A_pool | +0.001 [−0.000, +0.003] |
| PW_pool − PW_pool17 (adding UCSF and SAILOR) | −0.002 [−0.006, +0.001] (0.005) |
| J2_pool − J2_pool17 | −0.005 [−0.008, −0.003] |
| C_pool − C_pool17 | −0.004 [−0.006, −0.002] |
| PW_pool17 − C_pool17 (amendment 17 reproduced) | +0.007 [+0.002, +0.013] |
| PW_pool − PW_MU | +0.006 [−0.001, +0.015] |

**Amendment 18b attribution arms** (four-cohort pool, one job; PW_pool and C_pool reproduce amendment 18 exactly).

| Contrast | All 124 patients | 87 patients with a previous visit | Margin label (121 patients) |
|---|---|---|---|
| **PW_pool − PC_pool (history and actions)** | **+0.002 [−0.003, +0.007]** (0.007) | +0.005 [−0.001, +0.012] | +0.001 [−0.004, +0.007] |
| PC_pool − C_pool (network vs linear readout of the current scan) | +0.007 [+0.003, +0.012] | +0.001 [−0.004, +0.007] | +0.016 [+0.012, +0.021] |
| CH_pool − C_pool (linear history) | +0.001 [−0.003, +0.006] | +0.005 [+0.002, +0.009] | −0.001 [−0.006, +0.005] |
| PW_pool − CH_pool | +0.008 [+0.002, +0.013] | +0.001 [−0.005, +0.007] | +0.018 [+0.012, +0.025] |
| PW_pool − C_pool | +0.009 [+0.003, +0.015] | +0.006 [−0.002, +0.015] | +0.018 [+0.010, +0.025] |

Arm AUROCs (all patients / margin label): C_pool 0.823 / 0.822; CH_pool 0.825 / 0.821; PC_pool 0.831 / 0.838; PW_pool 0.832 / 0.840.

**Reading.**

- **Decision.** PW_pool is "detected, below the useful gain": both pre-declared intervals are above zero, but +0.009 is under +0.02. J2_pool is null.
- **Attribution (18b).** The gain is not attributable to history or treatment. The same network without history or actions (PC_pool) recovers most of it (+0.007 over C_pool), and PW − PC is +0.002 with a detection limit of 0.007. What the learned model adds is a better *nonlinear readout of the current scan*. It is clearest on the cleaner margin label (+0.016), where the history contrast stays at zero.
- **History, where it exists.**
  - In the 87 patients with a previous visit, linear history adds +0.005 [+0.002, +0.009] over C, and PW − PC is +0.005 [−0.001, +0.012].
  - A small history signal, of the order of the detection limit, is therefore plausible in that subset. It is not established.
  - Amendment 18's PW − PWs (+0.009) shows that shuffled history and actions hurt the network more than having none does, so it is not evidence that the true history helps.
- **More cohorts did not help.**
  - Adding UCSF and SAILOR left PW unchanged (−0.002 against the amendment-17 pool) and made C and J2 slightly worse.
  - The likeliest reasons are domain shift (different scanners, the MNI2009c template for SAILOR, all new pairs lacking actions, no previous visits in UCSF) and the fact that the target cohort's own signal is already learned.
  - Doubling the off-cohort data does not move the learners toward the +0.02 gain.
- **Correction to the amendment 17 record.** The statement that J2's real-data change magnitude is "dominated by acquisition and anatomy differences" was an inference, not a measurement. Nothing measured what the predicted change tracks, and a near-zero predicted change would give the same 0.56. It is now recorded as a hypothesis.
- **Multiplicity.** The same 124 MU patients have now scored well over a dozen arms with no correction. Everything here is exploratory, and the reserved cohort stays closed: nothing reached the useful gain.
- **Further caveats (second review, November 23).**
  - Bootstrap intervals resample patients with the fitted models held fixed. Seed-to-seed training variance is not included, so the learned-arm intervals are optimistic.
  - In the amendment 15–18 training logs, the field named `best_val_bce` holds the negative inner-validation AUROC under AUROC selection (V1–V4). It was renamed for later runs; the committed JSON aggregates keep the old name.
  - Amendment 18b's arms were added after amendment 17's result was seen. They were declared before any amendment 18 result was read.
  - Chat summaries of amendment 17 called it "the first learned model to beat the current scan". That is accurate as a statement about the contrast. It is not evidence of a world-model or dynamics gain, which amendment 18b now rules out at this detection limit.

## Amendment 19: isolating the treatment input on real MU (311 pairs, 124 patients): null; treatment inputs make the linear readout worse

Aggregate: `real_treatment_a19.json`. The script's C reproduces `score_retry3.run_arm` C exactly (0.823).

**Part A: amendment 18b scores by treatment phase** (subgroup rules fixed in the brief before scoring; detection limit in parentheses).

| Subgroup | Pairs / patients | CH − C (linear history) | PW − PC (network history and actions) | PC − C (network vs linear current scan) |
|---|---|---|---|---|
| Stable treatment | 280 / 117 | +0.002 [−0.002, +0.007] (0.006) | +0.004 [−0.001, +0.009] (0.007) | +0.006 [+0.002, +0.011] |
| Treatment changed in the interval | 31 / 28 | +0.002 [−0.002, +0.005] (0.005) | −0.003 [−0.010, +0.004] (0.010) | +0.012 [+0.003, +0.022] |
| Not early after radiotherapy | 207 / 100 | +0.002 [−0.002, +0.006] (0.005) | +0.005 [−0.001, +0.011] (0.009) | +0.006 [+0.001, +0.012] |
| Within 90 days of radiotherapy ending | 104 / 77 | −0.001 [−0.005, +0.002] (0.005) | −0.003 [−0.007, +0.002] (0.006) | +0.008 [+0.003, +0.013] |
| No bevacizumab | 256 / 114 | +0.001 [−0.003, +0.006] (0.006) | +0.004 [−0.001, +0.009] (0.007) | +0.007 [+0.002, +0.012] |
| Bevacizumab during the interval | 55 / 25 | +0.001 [−0.009, +0.012] (0.014) | −0.004 [−0.017, +0.011] (0.020) | +0.008 [−0.001, +0.016] |

**Part B: linear treatment arms, MU training only.**

| Arm | AUROC |
|---|---|
| C | 0.823 |
| CA (+ actions and log interval) | 0.816 |
| CAX (+ actions × distance) | 0.814 |
| CAXs (another pair's actions and interval) | 0.822 |

| Contrast | Mean [95% CI] (detection limit) |
|---|---|
| **CAX − C** | **−0.009 [−0.015, −0.004]** (0.008) |
| CAX − CAXs | −0.008 [−0.014, −0.002] (0.009) |
| CA − C | −0.008 [−0.013, −0.003] (0.007) |
| CAX − CA | −0.001 [−0.003, −0.000] (0.002) |

**Reading.**
- **Decision: null.** Treatment does not predict where new abnormality appears at this scale. Adding it to the linear readout makes things worse, and worse than adding another pair's treatment.
- **A likely mechanism (not measured).**
  - Patient-uniform AUROC pools a patient's pairs, so a pair-constant input shifts one pair's blocks against another's within the same patient.
  - Real actions differ between a patient's pairs in ways that are chosen by indication, for example a change of treatment after suspected progression. The fitted association does not transfer across patient folds.
  - Shuffled actions carry no such structure and cost almost nothing.
  - This is also why the metric cannot isolate a treatment effect on *where* change appears. A pair-level endpoint is the natural next test.
- **History where treatment is stable** (the review's hypothesis). Not above zero: CH − C +0.002 and PW − PC +0.004, against detection limits of 0.006–0.007. History is not helping even where treatment is unchanged, and the subgroup cannot detect gains under about 0.007.
- **Consistent across all six subgroups.** The network's current-scan readout beats the linear one (PC − C from +0.006 to +0.012).
- **Underpowered subgroups.** The treatment-changed and bevacizumab subgroups (28 and 25 patients) have detection limits of 0.010–0.020.

## Amendment 20: pair-level endpoint (new abnormality in previously clean tissue; 311 MU pairs, 125 patients): history detected below the useful gain, treatment null, block world models add nothing

Aggregate: `real_pair_endpoint_a20.json`. N_new counts a pair's candidate blocks that are under 2% abnormal now and at least 25% at the next scan. Its median is 13 blocks, and only 11% of pairs have none. All 125 patients enter (the block endpoint's 124 excludes one patient with a single label class).

**Measurement check (run before any model).** HD-GLIO next-visit masks on the same candidates, all 311 pairs: Spearman 0.91 against the reviewed count.

| k (N_new ≥ k) | Prevalence | Kappa | Ceiling AUROC (HD-GLIO count) |
|---|---|---|---|
| 1 | 0.89 | 0.53 | 0.92 |
| 2 | 0.83 | 0.55 | 0.91 |
| 3 | 0.76 | 0.64 | 0.93 |
| 5 | 0.70 | 0.61 | 0.92 |
| **10 (chosen)** | **0.58** | **0.65** | **0.94** |

Kappa 0.65 clears the 0.4 floor, so the endpoint is usable, with a noise ceiling of about 0.94.

**Arms** (AUROC across pairs [95% CI]; ρ = Spearman with the count):

| Arm | AUROC | ρ |
|---|---|---|
| I (interval) | 0.550 [0.482, 0.618] | 0.15 |
| S (current state; latest-scan control) | 0.620 [0.546, 0.688] | 0.27 |
| **SH (+ history: previous growth rate)** | **0.653 [0.583, 0.718]** | **0.31** |
| SHs (another patient's history) | 0.617 | 0.26 |
| ST (+ treatment) | 0.588 | 0.22 |
| STs (another patient's treatment) | 0.587 | 0.20 |
| SHT | 0.631 | 0.28 |
| ΣC_pool / ΣPC_pool / ΣPW_pool (summed block probabilities) | 0.613 / 0.616 / 0.592 | 0.19 / 0.22 / 0.18 |
| S + ΣPW | 0.616 | 0.26 |

| Contrast | All pairs (detection limit) | 186 pairs with a previous visit, 89 patients (detection limit) |
|---|---|---|
| S − I | +0.070 [−0.005, +0.143] (0.106) | |
| **SH − S** | **+0.034 [+0.004, +0.065]** (0.044) | **+0.047 [+0.008, +0.091]** (0.059) |
| **SH − SHs** | **+0.036 [+0.010, +0.063]** (0.038) | **+0.059 [+0.016, +0.106]** (0.064) |
| ST − S | −0.031 [−0.063, −0.001] (0.044) | |
| ST − STs | +0.002 [−0.045, +0.048] (0.066) | |
| SHT − S | +0.012 [−0.034, +0.058] (0.065) | |
| ΣPW − ΣPC | −0.024 [−0.061, +0.012] (0.052) | −0.007 [−0.054, +0.040] |
| S+ΣPW − S | −0.004 [−0.012, +0.004] (0.012) | |
| ΣPW − S | −0.028 [−0.091, +0.035] (0.091) | |

**Reading.**
- **History: "detected, below the useful gain".** Both pre-declared intervals are above zero, but +0.034 is under +0.05.
  - This is the first real-data result in the study where a patient's own history beats both the latest-scan control and a shuffled-history control.
  - The history input is simply the previous growth rate. Where it exists, the gain is +0.047, at the bar (detection limit 0.059).
  - Each contrast sits just under its own detection limit, and several arms were scored on the same patients, so this is suggestive, not established.
  - It is consistent with the view that history carries *pace*, which the block endpoint cancels by ranking within a patient.
- **Treatment: null.** It makes the current-state arm worse (−0.031) and is no better than shuffled treatment, as in amendment 19. Combined with history (SHT), it also erases most of history's gain. That is a sign of overfitting at 311 pairs with nine treatment inputs.
- **The block world models carry no pair-level information beyond current state.** Summed probabilities from PC_pool and PW_pool match or trail S, and adding ΣPW to S changes nothing. Their history input does not turn into a pair-level pace signal.
- **Large headroom.** The best arm (0.65) is far below the noise ceiling (0.94). Most of whether new abnormality appears is not predicted by anything tested.
- **Not a treatment effect.** Treatment is chosen by indication, so all treatment statements are predictive under treatment as given.

## Amendment 21: resection cavity as a block-level input (311 MU pairs, 124 patients): detected below the useful gain

Aggregate: `real_cavity_a21.json`. 250 of 311 pairs (111 patients) have a labelled cavity at the current visit; 2.8% of candidate blocks contain any cavity. The script's C and G reproduce `score_retry3.run_arm` exactly.

| Arm | AUROC |
|---|---|
| G | 0.810 |
| GK (geometry + cavity) | 0.811 |
| C | 0.823 |
| **CK (C + cavity)** | **0.828** |
| CKs (another patient's cavity maps) | 0.823 |

| Contrast | All patients (detection limit) | 109 patients with a cavity |
|---|---|---|
| **CK − C** | **+0.004 [+0.001, +0.008]** (0.005) | +0.006 [+0.002, +0.009] |
| **CK − CKs** | **+0.005 [+0.002, +0.008]** (0.005) | +0.006 [+0.003, +0.010] |
| GK − G | +0.002 [−0.001, +0.005] (0.004) | +0.003 [−0.000, +0.006] |
| CKs − C | −0.001 [−0.002, +0.000] | |

**Reading.**
- **Decision: detected, below the useful gain.** Both pre-declared intervals are above zero, and the patient's own cavity beats another patient's. But +0.004 is far under +0.02, and it is just under its own detection limit.
- **The first treatment input to help on real data.** Surgery's spatial footprint carries a little information about where new abnormality appears, unlike the nine pair-level treatment inputs (amendments 19–20).
- **The cavity complements the image readout rather than geometry.** Against geometry alone it adds +0.002 (interval touching zero).
- **The pre-declared follow-on (a cavity channel in the pooled network) is now allowed.** The effect is small enough that it is unlikely to reach the bar.

## Amendment 22: replication of amendment 20's pair-level history result on LUMIERE and SAILOR: does not replicate

Aggregate: `real_pair_replication_a22.json`. The MU rows reproduce amendment 20 exactly (cross-validated S 0.620, SH 0.653).

**Measurement check** (k = 10, frozen):

| Cohort | Pairs / patients (with a previous visit) | Prevalence | Kappa vs second segmenter | Spearman | Ceiling AUROC | Median N_new |
|---|---|---|---|---|---|---|
| MU (amendment 20) | 311 / 125 (186) | 0.58 | 0.65 (HD-GLIO) | 0.91 | 0.94 | 13 |
| LUMIERE | 464 / 81 (381) | 0.49 | 0.46 (DeepBraTumIA) | 0.76 | 0.88 | 9 |
| SAILOR | 141 / 24 (117) | 0.33 | 0.42 (ONCOHabitats) | 0.71 | 0.92 | 2 |

Both cohorts clear the 0.4 kappa floor, but their labels are noisier than MU's. SAILOR's smaller counts reflect its MNI2009c grid and smaller lesions; the threshold was not moved.

**Results** (AUROC across pairs; contrasts with the patient-clustered 95% CI and detection limit):

| Cohort, reading | S | SH | SH − S | SH − SHs | Verdict |
|---|---|---|---|---|---|
| LUMIERE, transfer from MU | 0.497 | 0.536 | +0.039 [−0.003, +0.081] (0.060) | +0.041 [−0.011, +0.093] (0.074) | does not replicate |
| LUMIERE, within-cohort | 0.600 | 0.608 | +0.009 [−0.016, +0.033] (0.035) | +0.002 [−0.012, +0.016] (0.020) | does not replicate |
| SAILOR, transfer from MU | 0.657 | 0.639 | −0.018 [−0.057, +0.033] (0.064) | −0.019 [−0.068, +0.029] (0.069) | does not replicate |
| SAILOR, within-cohort | 0.815 | 0.803 | −0.012 [−0.035, +0.010] (0.032) | −0.005 [−0.027, +0.015] (0.030) | does not replicate |

On pairs with a previous visit: LUMIERE transfer +0.045 [−0.004, +0.093], within +0.005 [−0.012, +0.023]; SAILOR transfer −0.008, within −0.017.

**Reading.**
- **Amendment 20's +0.034 is unreplicated.** No cohort or reading has both intervals above zero.
- **The within-cohort refits are informative nulls.**
  - Their detection limits (LUMIERE 0.035, SAILOR 0.032) are at or below MU's observed effect, so a gain of MU's size would probably have shown.
  - The point estimates are +0.009 and −0.012.
- **LUMIERE transfer matches MU in direction** (+0.039), but the interval touches zero. It comes from an MU model whose current-state part does not transfer: S scores 0.497, and the interval-only model 0.426. LUMIERE's week-binned intervals break the timing features, so this reading is weak evidence either way. *(Superseded 2026-12-01: SAILOR records exact days, yet MU's interval-only model scores 0.265 there against 0.684 refitted within SAILOR, and 0.426 against 0.570 on LUMIERE. The interval–outcome relation on MU runs opposite to both other cohorts, so week binning does not explain the transfer failure.)*
- **For the paper.** The pace signal from history is a single-cohort finding that failed to replicate in two development cohorts. It should be reported as such, alongside the noisier labels in those cohorts (kappa 0.42–0.46 against MU's 0.65).

## Amendment 23: frozen-token image features on the pair-level endpoint (311 MU pairs, 125 patients): null; results frozen

Aggregate: `real_pair_image_a23.json`. All arms use the inner-validated C, so S here (0.631) differs slightly from amendment 20's fixed-C S (0.620).

| Arm | AUROC [95% CI] |
|---|---|
| S (current state) | 0.631 [0.558, 0.699] |
| SI (S + PCA-8 pooled tokens) | 0.627 [0.553, 0.695] |
| IMG (image only) | 0.546 [0.472, 0.619] |
| SIs (another patient's image) | 0.620 |
| SIn (S + 8 noise features) | 0.645 |
| S_pool / SI_pool (LUMIERE and SAILOR added to training) | 0.569 / 0.568 |

| Contrast | Mean [95% CI] (detection limit) |
|---|---|
| **SI − S** | **−0.005 [−0.035, +0.029]** (0.046) |
| SI − SIs | +0.007 [−0.025, +0.042] (0.048) |
| SI − SIn | −0.018 [−0.057, +0.020] (0.055) |
| IMG − S | −0.085 [−0.167, −0.004] |
| SIP − SI (previous-scan token change, 89 patients) | +0.001 [−0.027, +0.025] (0.037) |
| SI_pool − S_pool | −0.001 [−0.048, +0.045] |
| S_pool − S | −0.063 [−0.134, +0.009] |

**Reading.**
- **Decision: null.** The frozen encoder's pooled tokens add nothing to current-state volumes and timing for predicting whether new abnormality appears (−0.005, detection limit 0.046). On their own they are weaker than current state, and the previous scan's token change adds nothing either.
- **Scale of chance variation.** The noise-feature control scores 0.645, +0.014 above S by chance. Pair-level differences of a few hundredths are within noise at this sample size, which is consistent with amendment 20's +0.034 failing to replicate.
- **Pooling hurts the pair-level readout** (−0.063). This is consistent with the noisier LUMIERE and SAILOR labels (kappa 0.46 and 0.42) and their different interval and grid scales.

**Results freeze (November 23).** As pre-declared, no further real-data arms are scored on the MU development patients before writing. The reserved cohort stays closed: no arm reached its useful gain.

## Amendment 24: why history adds little (post-freeze diagnostic, November 23)

Aggregate: `real_history_diagnostic_a24.json`. Triples (three consecutive visits a → b → c), each with a second segmenter on every visit:

| Cohort | Triples (patients) |
|---|---|
| MU | 186 (89) |
| LUMIERE | 381 (71) |
| SAILOR | 117 (23) |

g1 is the previous log-volume growth rate (a → b) and g2 the next one (b → c). "Same" uses the primary masks for both rates; "cross" takes g1 from the second segmenter, so an error in the current mask is not shared between the two rates. Spearman correlations with patient-bootstrap 95% intervals; detection limits are about 0.11 pooled and 0.19–0.30 per cohort.

| Quantity | MU | LUMIERE | SAILOR | Pooled |
|---|---|---|---|---|
| g1 → g2, same masks | −0.154 [−0.286, −0.019] | −0.064 [−0.177, +0.046] | −0.002 [−0.198, +0.155] | −0.078 [−0.156, −0.003] |
| g1 → g2, cross segmenter | −0.113 [−0.249, +0.031] | −0.066 [−0.185, +0.046] | −0.026 [−0.181, +0.127] | −0.072 [−0.152, +0.006] |
| g1 → N_new, cross segmenter | +0.044 [−0.102, +0.194] | −0.003 [−0.093, +0.082] | +0.035 [−0.174, +0.248] | +0.017 [−0.058, +0.090] |
| Cross − same (g2) | +0.041 [−0.034, +0.125] | −0.001 [−0.080, +0.073] | −0.024 [−0.211, +0.152] | +0.006 [−0.051, +0.063] |
| Reliability of g1 (primary vs second segmenter) | 0.893 | 0.730 | 0.680 | 0.766 [0.700, 0.820] |
| Disattenuated g1 → g2 | −0.126 | −0.088 | −0.037 | −0.090 [−0.199, +0.011] |
| CV R² of g1 from current state S | 0.002 | 0.049 | 0.003 | |
| Partial Spearman g1 → N_new, given S | −0.119 | −0.086 | +0.032 | |

**Phase on MU (E5).**
- **Radiotherapy window** (at most 180 days since radiotherapy ended, or radiotherapy during the interval). Inside the window the correlation is −0.167; outside it is −0.066. The difference is −0.10 [−0.40, +0.19] with a detection limit of 0.42, so this test is underpowered.
- **New treatment or procedure in the b → c interval.** Only 7 triples qualify, so this split cannot be tested.

**Diagnostic arm (MU pair endpoint).** History from HD-GLIO (SHx) instead of the reviewed masks (SH):

| Contrast | All pairs | Pairs with a previous visit |
|---|---|---|
| SHx − S | +0.025 [−0.002, +0.054] | +0.031 [−0.004, +0.068] |
| SHx − SH | −0.009 [−0.017, −0.001] | −0.016 [−0.032, −0.002] |

**Reading.**
- **E1, shared measurement error: segmenter-specific error not supported.** Removing the error the two segmenters do not share changes the autocorrelation by +0.006 pooled. On MU, history from the second segmenter is slightly worse, not better. Error common to the scan at visit b, or a real transient swing there, still enters g1 with a plus sign and g2 with a minus sign. It could produce the mild negative correlation and mask real persistence; correlating non-adjacent intervals (a → b with c → d) would separate the two (correction of November 24, after an independent review).
- **E2, no persistence of growth: supported.** Consecutive growth rates do not carry over. The pooled correlation is −0.07, slightly toward reversal rather than momentum. Previous growth is unrelated to the next interval's new abnormality (+0.017; the upper bound of +0.09 is below the pre-declared 0.15).
- **E3, an unreliable history feature: not the explanation.** The history feature is measured fairly reliably (0.77 pooled, 0.89 on MU). Correcting for measurement error moves the estimate to about −0.09, not toward a positive value.
- **E4, redundancy with the current state: not supported.** Current volumes and timing predict almost none of previous growth (R² at most 0.05). History carries information that S lacks; that information just does not predict the future.
- **E5, phase or treatment heterogeneity: untestable at this size.** The point estimates lean toward stronger reversal inside the radiotherapy window, which is the direction pseudoprogression would produce.
- **What this means for amendment 20.** The MU pair-level gain is best read as a weak negative (reversal) association after conditioning on S (partial −0.12), not as momentum. Its failure to replicate is consistent with a near-zero effect.

**Caveats.**
- Segmenter errors are only partly independent, because both segmenters see the same image. The cross test therefore removes only the independent part of the current-mask error.
- The MU reviewed masks and HD-GLIO agree unusually well (0.89).
- Volume growth is one history summary. Spatial history (where the lesion grew) was tested only through image tokens (amendment 23, SIP, null).

## Amendment 25: explicit change maps (post-freeze diagnostic, November 24)

Aggregate: `real_change_maps_a25.json`. The setup:
- **Training.** The four-cohort pool (903 training-only pairs plus MU), V4 learner, 5 folds × 3 seeds.
- **Scoring.** The 311 MU pairs; 186 of them have a previous visit.
- **Run.** 1 h 28 min on mosaic-gpu.
- **Reproduction.** The rerun C, PC and PW match amendment 18b (0.823 / 0.831 / 0.832 patient-uniform AUROC).

| Contrast | All pairs (detection limit) | Pairs with a previous visit (detection limit) |
|---|---|---|
| **PWD − PW (change maps added)** | **−0.003 [−0.006, −0.001]** (0.003) | −0.002 [−0.004, −0.000] (0.003) |
| PWD − PWDs (own vs another patient's change maps) | +0.005 [+0.000, +0.011] (0.008) | +0.011 [+0.003, +0.020] (0.012) |
| PWD − PC (no history) | −0.001 [−0.006, +0.003] (0.007) | +0.003 [−0.002, +0.009] (0.008) |
| PW − PC | +0.002 [−0.003, +0.007] (0.007) | +0.005 [−0.001, +0.012] (0.009) |
| CHD − CH (linear, change maps added) | +0.000 [−0.000, +0.001] (0.001) | +0.000 [−0.000, +0.001] (0.001) |
| CH − C (linear history) | +0.001 [−0.003, +0.006] (0.006) | +0.005 [+0.002, +0.009] (0.006) |

**Reading.**
- **Decision: null.** Giving the network explicit change and change-per-year maps does not help (−0.003; the interval holds fitted models fixed, so this is within seed noise and "worse" is not established). The linear readout gains nothing from them (+0.0003, detection limit 0.0009).
- **The patient's own change maps beat another patient's (+0.005; +0.011 where a previous visit exists).** But they do not beat having no change maps at all. PWDs − PC is −0.007, which fits either reading: mismatched change maps mislead, or the extra inputs cost about 0.007 and the patient's own history earns it back. In patients with a previous visit, three contrasts agree on a small real signal: CH − C +0.005, PW − PC +0.005 and PWD − PWDs +0.011. All are far below +0.02, so "history adds little" stands and "adds nothing" does not.
- **Untested path (correction of November 24, after an independent review).** Synthetic control pairs have no previous visit, so the networks' history inputs (previous tokens, previous maps, change maps) never passed a positive control. PW − PC and PWD − PW are nulls from an untested path; the linear CH and CHD arms and amendment 24 partly cover this.
- **Shuffled donors.** In pooled runs, donors come from all cohorts: 137 of 186 MU pairs with history get a LUMIERE or SAILOR donor. An unplanned aggregate split of the saved amendment-25 scores gives PWD − PWDs +0.011 [−0.000, +0.024] with MU donors and +0.010 [+0.003, +0.017] with non-MU donors, so cross-cohort donors do not drive the contrast.
- **This agrees with amendment 24.** Local change, like volume change, does not carry forward to the next interval at this scale. The architecture was not hiding a history signal behind an implicit difference.

## Amendment 26: skip-interval growth correlation (post-freeze diagnostic, November 24)

Aggregate: `real_skip_interval_a26.json`. Quadruples (four consecutive visits a → b → c → d): MU 97 (47 patients), LUMIERE 314 (62) and SAILOR 96 (21). Primary masks; Spearman correlations of log-volume growth rates.

| Quantity | MU | LUMIERE | SAILOR | Pooled (detection limit) |
|---|---|---|---|---|
| **Skip: g_ab → g_cd (no shared scan)** | −0.112 | −0.069 | −0.038 | **−0.071 [−0.158, +0.015]** (0.12) |
| Adjacent mean (g_ab → g_bc, g_bc → g_cd) | −0.184 | −0.102 | −0.005 | −0.099 [−0.179, −0.027] |
| Skip − adjacent mean | +0.072 | +0.033 | −0.033 | +0.028 [−0.090, +0.152] |
| g_ab → N_new on c → d | −0.013 | +0.022 | +0.012 | +0.013 [−0.075, +0.105] |

**Reading.**
- **Decision: no persistence at lag 2.** The skip interval includes zero and its upper bound (+0.015) is below the pre-declared 0.15.
- **Shared scan error is not hiding persistence.** Intervals that share no scan are as uncorrelated as adjacent ones: skip minus adjacent is +0.028, with an interval spanning zero. This closes the caveat the review raised for amendment 24's E1.
- **What this does not rule out.** A lag-1 persistence that decays fast. At lag 2, a lag-1 coefficient φ appears as φ², so φ up to about 0.3 would be hard to see here. The adjacent correlations (−0.10 pooled) bound it from the other side, apart from the shared-scan bias.

## Amendment 27: planted-history positive control (November 24)

Aggregate: `real_history_control_a27.json`. Setup:
- 684 real pooled pairs with a previous visit; the 186 MU pairs (89 patients) are scored.
- Three clean candidate blocks per pair are the only positives, and the cue sits only in the previous visit.
- Token cue: 2 SD (about 1.83 in projected units, in every fold).
- Run time: 52 min on mosaic-gpu.

| Arm | Patient-uniform AUROC |
|---|---|
| PC (no history) | 0.529 |
| PW_tok / PWs_tok (shuffled) | 0.999 / 0.532 |
| PW_mask | 0.991 |
| PWD_mask / PWDs_mask (shuffled) | 0.990 / 0.541 |

| Contrast | Mean [95% CI] (detection limit) |
|---|---|
| PW_tok − PC | +0.471 [+0.443, +0.499] (0.041) |
| PW_tok − PWs_tok | +0.467 [+0.439, +0.495] |
| PWD_mask − PC | +0.461 [+0.432, +0.491] (0.042) |
| PWD_mask − PWDs_mask | +0.449 [+0.420, +0.477] |
| PWD_mask − PW_mask | −0.001 [−0.002, −0.000] |

**Reading.**
- **Both history paths pass.** The previous-visit tokens, previous maps and change maps can carry a location signal present only in the previous visit, learned from about 680 pairs, and shuffling it away removes it.
- **This removes the review's "untested path" caveat for strong signals.** The real-data history nulls (PW − PC, PWD − PW) are therefore informative about a large, local history effect.
- **It says less about weak effects.** A 2 SD cue is easy (0.99), and no dose-response was run, so the cue size at which the path stops detecting a signal is unknown.
- **PWD_mask − PW_mask ≈ 0.** PW already reads the planted previous mask, so explicit change maps add nothing even when the signal is a change. This matches amendment 25.

## Corrections from the code review of December 1, 2026

A review of the Retry 3 code found the issues below. Each was checked against the code or the saved aggregates before
it was recorded. None reverses a verdict: every affected arm was already null or below its useful gain. Earlier text
is kept; inline fixes above carry a dated marker.

- **Patient crop box uses future visits** (`scripts/experiments/retry3/prep_retry3.py`, `--patient-box`). The shared
  box is centred on the union of the brain bounding boxes of all of a patient's visits, future visits included. Only
  brain masks enter, never lesion masks, so what leaks is the brain's future extent, which sets the crop origin. This
  is a small breach of the prediction-time cutoff.
- **Amendment 20's S + ΣPW is not nested** (`pair_a20.py`). ΣPW sums amendment 18b's out-of-fold PW_pool
  probabilities. For outer test fold f, the pair model trains on rows from folds g ≠ f, whose PW_pool scores came
  from block models that were trained on fold f. The outer test fold therefore influenced the training features. The
  arm was null (−0.004), so the leak did not create a result.
- **Shuffled-control donors in pooled runs** (`prob_wm.py`, `grouped_derangement`). Donors are drawn across cohorts.
  An MU pair given a LUMIERE, UCSF or SAILOR donor receives zero actions and `actions_known = 0`, so its shuffled
  control also removes treatment, not only history. The paper discloses that donors may come from another cohort.
- **J2A and J2A_pool were misdescribed.** They were described as "another pair's action", but the donor supplies the
  previous tokens, previous maps, actions and interval together. J2A_pool is a history-and-treatment shuffle, like
  PWs. On the synthetic control (amendment 16) there are no previous visits, so the only donated input that differs
  is the action, and that description stands there.
- **Asymmetric cross-fitting of the pooled J2 readout** (`prob_wm.py`, `j2_fold`). The pooled fold list includes
  −1, the training-only cohorts. Their cross-fitted predictions, which are most of the readout's training pairs, come
  from a model trained with fold −1 held out: an MU-only model on much less data. Training-only cohorts in the pooled
  J2 readout are therefore predicted by a weaker model than MU rows. J2_pool was null.
- **Treatment cutoff includes the target-scan day** (inherited from Retry 1's `actions()`). Treatments starting on
  day b, the target scan's day, enter the inputs. A treatment decided after that scan would leak its outcome. Arms
  using treatment were null or worse than the current state.
