# Retry 1: does history or treatment predict future tumor burden beyond the current state?

**Status: approved by the operator on November 21, 2026; completed the same day. Results: [RESULTS.md](RESULTS.md).** Two clarifications were fixed before any history or action model was scored: the primary number is the mean over the three compartments, and the detectable-effect method is the one recorded in `run_retry1.py`. Follows `info/research_guardrails.md`. It retries R61, R62 and R47 with the defects found in the [retry audit](../retry-audit-2026-11-21/RETRY_AUDIT.md) fixed. No images and no neural networks are involved: the inputs are measured volumes, so encoder quality cannot confound the answer. That makes this experiment an upper bound for any image-based JEPA history or action claim.

```text
Question & capability tested:
  Given a patient's measured tumor state at a scan, does knowing (a) the previous measured
  change and/or (b) the treatment delivered between this scan and the next improve prediction
  of the next scan's tumor burden beyond the current state alone?

Hypothesis & method:
  H1 (history): previous change adds information beyond current state.
  H2 (actions): the delivered treatment between scans adds information beyond current state.
  Closed-form / small models on measured volumes. No JEPA arm. This bounds what a JEPA
  can gain from history or actions; it is not itself a JEPA claim.

Baselines:
  P   persistence (copy current)
  M   persistence shrunk toward the fitted population mean change (regression-to-mean null)
  L   current state + time since previous scan + query horizon
  H   L + previous change
  A   L + treatment actions in the interval
  HA  L + previous change + actions
  S   H with cross-patient shuffled history (and AS with shuffled actions) as specificity controls

Information cutoff & split:
  Inputs: measurements at or before the current scan; treatments that started at or before
  the target scan date; the target scan's interval (query horizon). This is conditional
  prediction at a known follow-up time, not a prospective forecast. Treatment starts after the
  target scan never enter. Confounding by indication is stated, not removed.
  Cohort: MU-Glioma-Post development patients (163; the 40 reserved patients stay unopened).
  Patient-level 5-fold cross-validation with nested selection, so every eligible patient is
  scored once out-of-fold (expected ~90 patients with triples, vs 8-18 before).

Primary metric & nuisance check:
  Per compartment (tumor core = enhancing + non-enhancing, FLAIR abnormality, cavity):
  log1p(volume in mL) at the target scan, patient-uniform absolute error, reported separately
  for target-empty, nonempty and changed (|Δ| > 0.1) cases, plus AUROC for growth vs not.
  Models are fit to match the metric: median (L1) regression for amount, logistic for presence
  (two-part), with a penalty grid widened until the selected value is interior.
  Nuisance: none needed for measured inputs; MU repeatability is not yet measured (planned:
  second segmenter on MU on the GPU host) and is stated as a limitation.

Pipeline/target version & measurement-validity status:
  MU released reviewed masks on their native released grid (SRI24-type, 240x240x155): masks
  and images share the provider's space, so there is no affine join. Volumes are counted from
  the masks directly. Label-placement check: not needed for volumes. Noise ceiling: unmeasured
  for MU (limitation).

Smallest detectable effect vs useful-gain threshold:
  Computed from the MU change distribution before any model is scored, at the actual number
  of eligible patients. Rough expectation from the audit: ~10% relative error reduction at ~90
  patients. The useful-gain threshold is set at or above the computed MDE; if the MDE exceeds
  15%, the result is reported as underpowered regardless of sign.

Compute target & approximate runtime:
  Laptop CPU (volume counting and small regressions; minutes). No GPU.

Stop rule / what falsifies the hypothesis:
  H1/H2 supported if H (or A, HA) beats L by at least the threshold with the patient-bootstrap
  95% interval of the paired difference excluding zero, and beats its shuffled control.
  Falsified (for this endpoint and cohort) if the paired interval excludes the threshold in
  L's favour with adequate power. No rescue tuning after scoring.
```

## Secondary (pre-declared, not used for the decision)

- **LUMIERE replication of H1** (history only, no treatment data). Uses DeepBraTumIA atlas-space volumes on the same contract. Week-bin timing.
- **Octant-cell endpoint** (R61-style) on MU, to connect with the old results.
- **R47 check:** the shrinkage null M against R47's L, which tests whether R47's win over persistence was regression to the mean.
