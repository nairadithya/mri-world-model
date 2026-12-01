# MU segmentation noise ceiling (November 21, 2026)

**Question.** Is Retry 1's negative result explained by measurement noise in the MU reviewed masks, as the LUMIERE audit found for whole-volume targets?

**Method.**
- **Second segmenter.** HD-GLIO-AUTO (Heidelberg post-treatment model, published 2019, so no MU training overlap) was run on all 481 MU development visits on `mosaic-gpu` (479 enter the aggregate, per `mu_noise_aggregate.json`), in a separate venv (`torch` 2.7.1+cu128, `nnunet` 1.7.1, `hd_glio` 2.0, weights from DKFZ's Zenodo record). The released skull-stripped, co-registered `brain_*` images were the inputs. Outputs share MU's grid and affine on every visit.
- **Compartments compared.** Only those both tools define:
  - enhancing tumor: MU label 3 vs HD-GLIO label 2;
  - whole abnormality: MU labels 1–3 vs any HD-GLIO label.
- **Pairs compared.** Change is measured on exactly Retry 1's 187 current→target scan pairs (90 patients).
- **Code.** `scripts/experiments/retry1/mu_noise_volumes.py` (host) and `mu_noise_analysis.py` (local). Aggregate: [mu_noise_aggregate.json](mu_noise_aggregate.json).

## Results (log1p mL)

| | Enhancing | Whole abnormality |
|---|---|---|
| Dice, MU vs HD-GLIO, median | 0.74 | 0.77 |
| Systematic offset (MU − HD-GLIO) | +0.32 | +0.41 |
| SD of per-scan disagreement (robust SD) | 0.39 (0.26) | 0.31 (0.21) |
| MU persistence \|Δ\| on Retry 1 pairs, patient-uniform mean (median) | 0.64 (0.46) | 0.51 (0.33) |
| Share of MU change variance attributable to noise (equal split / all MU) | 16% / 32% | 21% / 42% |
| Disagreement between the tools' changes ÷ MU change | 0.33 | 0.50 |
| **Direction agreement for MU changes > 0.1** | **93%** | **91%** |
| Visits where only one tool is empty | 9.6% | 1.9% |

HD-GLIO puts almost nothing inside MU's resection cavity: a median of 0.8% of cavity volume. Cavity really is a separate, non-lesion region to HD-GLIO.

## Interpretation

- **Most of MU's visit-to-visit change is real, not segmentation noise.** Two independent segmenters agree on the direction of 91–93% of the changes Retry 1 tried to predict. By variance, noise accounts for at most about 16–42% of the change. That bound is generous, because disagreement between two tools includes their different label definitions.
- **This differs from LUMIERE.** There, whole-volume change was about the size of the noise.
- *(Qualified 2026-12-01: Retry 1 scored tumor core, FLAIR abnormality and cavity. This check covers enhancing tumor and whole abnormality, and the label mapping between the two tools (MU label 3 ↔ HD-GLIO label 2) was assumed, not tested. The conclusion below therefore holds for those two compartments. It does not cover Retry 1's core and cavity targets, where core↔cavity relabeling is the suspected noise source.)*
- **Retry 1's negative result is therefore not mainly a measurement artifact.** There is substantial real change, and persistence error (about 0.5–0.64) sits well above the disagreement floor (about 0.2–0.3). Yet current volumes, timing, previous change and the delivered-treatment timeline, in linear two-part models, did not predict it.
- **Not covered.** HD-GLIO has no core/cavity split, so this does not test the core↔cavity relabeling suggested by the Retry 1 exploratory analysis. It also does not measure test–retest (rescan) variability.

## What this implies for the next retry

Volume history and treatment timing don't explain the real changes, so the remaining candidate source of predictive information is **what the current image shows beyond volume**: enhancement pattern, infiltration and edema texture, location. That is precisely what an image-based (JEPA) world model could add. The next informative test is current image → future change, against the current-volume model, on correctly aligned MU data.
