# Retry 2: does the current image predict future change beyond volume?

**Status: approved by the operator on November 21, 2026; completed the same day. Results: [RESULTS.md](RESULTS.md).** One defect was found after scoring: the growth-AUROC rule below did not require beating L, so it is not counted as support (see RESULTS.md). Follows `info/research_guardrails.md`.

**Motivation.**
- **What earlier work ruled out.** [Retry 1](../retry-1-history-actions/RESULTS.md) found that current volumes, timing, previous change and delivered treatment do not predict next-scan MU volumes beyond current state.
- **The change to explain is real.** The [MU noise ceiling](../retry-1-history-actions/MU_NOISE.md) showed that most of that change is real: two segmenters agree on its direction 91–93% of the time.
- **The remaining candidate.** What the current image shows beyond volume: enhancement pattern, edema/infiltration texture, shape and location. This is the information an image-based JEPA world model could add.

This retry is **Stage A**, a cheap gate on whether any such information is detectable. **Stage B**, training the JEPA world model, gets its own brief only if Stage A passes.

```text
Question & capability tested:
  Does information in the current scan's images (beyond compartment volumes) improve prediction
  of the next scan's compartment volumes and of whether the tumor will grow?

Hypothesis & method:
  H3: image features of the current scan reduce next-scan volume error, and/or rank growth,
  beyond current volumes + timing. Two feature families, both from the current scan only:
    F1 handcrafted lesion descriptors (computed from the current reviewed mask and images):
       per compartment and sequence, intensity statistics normalized to the patient's own brain
       (mean, SD, 10th/90th percentile); shape (surface-to-volume, sphericity, extent, number of
       components); location (centroid in the common SRI24-type grid, hemisphere, distance from
       the cavity when present).
    F2 frozen pretrained encoder: OpenMind ResEnc-L (MRI-pretrained masked autoencoder), deepest
       features pooled inside a dilated lesion region and over the whole brain, reduced by PCA
       fitted inside each training fold (k = 16).
  Readout: the same two-part median models as Retry 1 (presence, then amount), nested CV.
  Not a JEPA claim. It establishes whether image information beyond volume exists at this scale.

Baselines:
  P persistence, M shrink-toward-mean, L current volumes + timing (reference),
  LA L + delivered treatment (Retry 1 feature set).
  Image arms: L+F1, L+F2, L+F1+F2, and LA+F1+F2.
  Specificity control: L+F1+F2 with image features taken from a different patient (cross-patient
  donor, fit-time only; real features at scoring), to show any gain is patient-specific.
  Volume-leak control: F2 alone (without L) is reported, to see whether the encoder just
  re-estimates volume.

Information cutoff & split:
  Inputs come only from the current scan (images, reviewed mask), timing and treatment as in
  Retry 1. Nothing from the target scan. Cohort: all consecutive MU development pairs with
  increasing dates (312 pairs, 125 patients; reserved 40 stay unopened). Patient-level 5-fold
  nested CV (same fold hash as Retry 1). Also reported on Retry 1's 187-pair subset.

Primary metric & nuisance check:
  Primary: patient-uniform absolute error of log1p(mL), mean over core / FLAIR / cavity, image
  arm vs L. Key secondary: growth AUROC (change > 0.1) per compartment with patient-bootstrap
  CI. Strata: target-empty, nonempty, changed. Nuisance: F1 intensity features are normalized
  within the patient's brain; F2 is reported with and without per-sequence z-scoring of inputs
  to check sensitivity to intensity scaling.

Pipeline/target version & measurement-validity status:
  MU released images and reviewed masks share the provider's space (no affine join; HD-GLIO
  outputs matched MU grids on all 481 visits). Noise ceiling measured (MU_NOISE.md).
  Encoder weights: verify the OpenMind checkpoint hash against its recorded Hugging Face revision
  before use.

Smallest detectable effect vs useful-gain threshold:
  Recomputed on the 312-pair cohort from P and M only, frozen before any image arm is fit. The
  threshold is max(MDE, 5%). Growth AUROC counts as supported only if its 95% CI excludes 0.5
  for at least one compartment and the specificity control does not match it.

Compute target & approximate runtime:
  mosaic-gpu for F2 feature extraction (481 visits, minutes). F1 and all readouts on CPU.

Stop rule / what falsifies the hypothesis:
  H3 supported if an image arm beats L by at least the threshold (CI of the paired difference
  excluding zero) and beats its donor control, or if growth AUROC meets its rule.
  If neither holds, image information beyond volume is not detected at this scale with
  handcrafted or frozen-pretrained features. Then Stage B (JEPA training) needs a separate
  justification, and the paper should pivot to the evaluation framing. No rescue tuning after
  scoring.
```

## Stage B (only if Stage A passes; separate brief)

The plan for Stage B:
- **Pretraining.** Pretrain an encoder self-supervised on all MU development plus LUMIERE atlas-space scans, with JEPA vs a matched masked-autoencoder objective at equal compute.
- **Dynamics.** Fit an action-conditioned latent predictor, current latent + treatment + Δt → next latent, on the pairs.
- **Evaluation.** Decode volumes and growth from the predicted latent, with the Stage A readout and controls.
- **The paper claim** would be that a JEPA world model predicts treatment-conditioned tumor change beyond volume and beyond a matched non-JEPA objective.
