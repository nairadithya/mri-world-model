# Retry 2 (Stage A) results: no image information beyond volume detected (MU, November 21, 2026)

Protocol: [BRIEF.md](BRIEF.md), approved before any image arm was fit. Code: `scripts/experiments/retry2/` (`visit_features.py` on the GPU host, `run_retry2.py` locally). Patient-free aggregate: [results_aggregate.json](results_aggregate.json).

## Setup

- **Cohort.** 312 consecutive MU development pairs from 125 patients; 4 were excluded for missing or nonincreasing dates. Retry 1's 187 pairs are a subset. The 40 reserved patients were never opened.
- **Features, from the current scan only.**
  - F1: 81 handcrafted lesion descriptors.
  - F2: frozen OpenMind ResEnc-L encoder features, 2,560 per visit (checkpoint SHA256 `7a847af7…`, matching earlier runs), reduced by PCA to 16 inside each training fold.
- **Threshold.** Frozen at 5% from persistence (P) and the shrinkage null (M) before any image arm was fit (computed detectable effect 3.5%).
- **One fix before results were seen.** The first scoring run crashed because 8 current scans are dated before diagnosis (day −1 to −4), making `log1p(day)` undefined. The day feature became a signed log; no outcomes had been produced.
- **Penalty selection.** Interior: no arm selected the strongest penalty.

## Primary result (patient-uniform |error| of log1p mL, mean over core, FLAIR, cavity)

| Arm | Error | vs L (relative, 95% CI) |
|---|---|---|
| P persistence | 0.7143 | — |
| M shrink toward mean | 0.6931 | — |
| **L current volumes + timing** | **0.6819** | reference; beats P by 4.5% [0.1%, 8.4%] |
| LA + treatment | 0.7043 | 3.3% worse [0.3%, 6.5%] |
| L + F1 handcrafted | 0.7027 | 3.1% worse [−0.9%, 7.2%] |
| L + F2 encoder | 0.6862 | 0.6% worse [−2.5%, 3.7%] |
| L + F1 + F2 | 0.6919 | 1.5% worse [−2.4%, 5.5%] |
| LA + F1 + F2 | 0.6810 | 0.1% better [−3.4%, 3.0%] |
| Donor control (another patient's image features) | 0.6951 | L+F1+F2 vs donor −0.5% [−2.8%, 2.3%] |
| L + F2 without intensity z-scoring | 0.6913 | 1.4% worse [−1.2%, 3.9%] |
| F2 only, no volume input | 0.9831 | 38% worse than P: 16 PCA components of the encoder's pooled features do not predict next-scan volume (corrected 2026-12-01: this does not show the encoder cannot encode current volume) |

No image arm improves on L, and none beats its donor control.

## Growth AUROC (change > 0.1), 95% CI from a patient bootstrap

| Arm | Core | FLAIR | Cavity |
|---|---|---|---|
| L | 0.62 [0.56, 0.68] | 0.64 [0.58, 0.70] | 0.60 [0.52, 0.68] |
| L + F1 | 0.60 [0.53, 0.67] | 0.57 [0.51, 0.64] | 0.62 [0.54, 0.69] |
| L + F2 | 0.63 [0.56, 0.69] | 0.59 [0.54, 0.65] | 0.53 [0.45, 0.61] |
| L + F1 + F2 | 0.60 [0.53, 0.66] | 0.57 [0.50, 0.63] | 0.61 [0.53, 0.69] |
| Donor control | 0.53 [0.46, 0.60] | 0.57 [0.52, 0.63] | 0.55 [0.48, 0.63] |

**Decision: H3 not supported.**
- **A defect in the brief's AUROC rule.** The brief's growth rule asked only that an image arm's AUROC interval exclude 0.5 and beat the donor control. The script applied it literally and reported "supported" for core and cavity. But the reference model L, with no image features, already meets that rule in all three compartments, and no image arm beats L's AUROC by more than its interval width. *(Corrected 2026-12-01: earlier text said no image arm exceeds L's AUROC. Point estimates do exceed it in places: core L+F2 0.63 against 0.62, and cavity L+F1 0.62 and L+F1+F2 0.61 against 0.60, all with heavily overlapping intervals. On FLAIR every image arm is below L.)* The rule therefore did not test the stated hypothesis ("beyond current volumes + timing"), and it is not counted as support.
- **The MAE rule fails for every image arm.**

## Where the reference model's skill comes from (exploratory)

On the full pair cohort, L beats persistence by 4.5% and ranks growth modestly. Single-feature checks point to:
- **Regression to the mean.** Smaller current FLAIR and cavity volumes are more likely to grow: AUROC 0.65 and 0.59 from current volume alone.
- **Scan scheduling.** Longer intervals go with *less* core growth (AUROC 0.38), consistent with stable patients being scanned less often.

Neither is tumor dynamics. On Retry 1's 187-pair subset, L does not beat persistence (0.5789 vs 0.5628), as Retry 1 found. Treatment actions made predictions worse on the larger cohort, likely overfitting given confounding by indication.

## What this does and does not show

- **Not detected.** Neither 81 handcrafted descriptors nor a frozen MRI-pretrained encoder yields a detectable improvement in next-scan compartment volume or growth ranking beyond current volumes and timing, with 125 patients and a detectable effect of about 3.5–5%.
- **Not shown.**
  - A trained or fine-tuned encoder, a JEPA objective or other image representations might extract more.
  - Information may exist at scales below this cohort's power.
- **Under the brief's stop rule, Stage B (JEPA training) needs a separate justification.** The evidence so far supports the evaluation framing: on properly measured, fairly scored longitudinal glioma data, simple current-state models are hard to beat, and apparent skill comes from regression to the mean and scheduling.

## Corrections from the code review of December 1, 2026

- **The growth-AUROC wording overstated L's lead.** See the dated correction under "Decision" above.
- **The F2-only growth score is contaminated** (`scripts/experiments/retry2/run_retry2.py`). F2-only predicts next-scan
  volume with no current-volume input, but its growth score is still computed as prediction minus the true current
  volume x. Any F2-only growth AUROC therefore includes −x, the regression-to-the-mean signal, rather than measuring
  the image features alone. The F2-only row is used only for the volume claim, which is qualified in the table.

