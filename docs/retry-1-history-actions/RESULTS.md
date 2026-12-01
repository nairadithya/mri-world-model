# Retry 1 results: history and treatment did not improve on current state (MU, November 21, 2026)

Protocol: [BRIEF.md](BRIEF.md), approved by the operator before any model was fit. Code: `scripts/experiments/retry1/` (`mu_inputs.py`, `run_retry1.py`). Patient-free aggregate: [results_aggregate.json](results_aggregate.json). Per-row inputs and predictions stay private, outside git.

## Cohort and order of operations

- **Cohort.** 163 MU-Glioma-Post development patients, 479 visits with reviewed masks. The 40 reserved patients were absent from the local data and never decoded.
  - The rows are 187 consecutive scan triples from 90 patients, the same counts R62 recorded.
  - Two triples were excluded for missing or nonincreasing dates. No triple bridged a released visit that lacked a mask.
- **Threshold frozen first.** The decision threshold was fixed from persistence (P) and the shrinkage null (M) only, before any history or action model was fit. The minimum detectable effect was 4.6%, so the useful-gain threshold is 5%.
  - Caveat: the effect estimate uses the M-vs-P difference as a proxy for between-model variability, so it may be optimistic.
- **Grid widened, as the brief required.** In the first scoring pass the median-regression penalty often sat at the top of its grid, so the grid was widened and the scoring rerun. Regression penalties are now interior.
  - The presence classifier still selects edge values. With only 13, 1 and 26 empty targets per compartment, strong regularization saturates at "always present", a plateau rather than a truncated grid.
  - The decision was the same in both passes. The first-pass aggregate is kept privately.

## Primary result

Primary metric: patient-uniform absolute error of log1p(mL), averaged over tumor core, FLAIR abnormality and cavity. Out-of-fold scoring uses 5-fold patient cross-validation with nested selection. Relative differences have patient-bootstrap 95% intervals (10,000 draws).

| Arm | Primary error | vs L (relative, 95% CI) |
|---|---|---|
| P persistence | 0.5628 | — |
| M shrink toward mean | 0.5626 | — |
| L current state + timing | 0.5617 | reference |
| H + previous change | 0.5657 | +0.7% worse [+0.03%, +1.4%] |
| A + delivered treatment | 0.5544 | −1.3% [−3.8%, +0.9%] |
| HA + both | 0.5601 | −0.3% [−1.9%, +1.4%] |
| S_H shuffled history | 0.5627 | — |
| S_A shuffled treatment | 0.5613 | — |

**Decision (pre-declared rule): H1 (history) not supported, H2 (actions) not supported.**
- **History.** History was slightly *worse* than current state, with an interval just excluding zero in the current-only model's favor.
- **Treatment.** Treatment pointed toward a 1.3% gain, but its interval crosses zero, and the gain is far below the 5% threshold. Against shuffled treatment, the gain is −1.2% [−3.3%, +0.3%].
- **Persistence.** No arm beat persistence by a meaningful margin. L vs P is −0.2% [−3.5%, +3.5%].

## By compartment (absolute error, all / nonempty target / changed; growth AUROC)

| Compartment | P | L | H | A |
|---|---|---|---|---|
| Core | 0.674 / 0.752 / 0.842; 0.50 | 0.687 / 0.764 / 0.855; 0.48 | 0.689 / 0.764 / 0.854; 0.48 | 0.676 / 0.751 / 0.840; 0.48 |
| FLAIR | 0.537 / 0.543 / 0.642; 0.50 | 0.524 / 0.522 / 0.566; 0.55 | 0.534 / 0.531 / 0.575; 0.52 | 0.514 / 0.517 / 0.576; 0.49 |
| Cavity | 0.478 / 0.553 / 0.656; 0.50 | 0.474 / 0.549 / 0.651; 0.43 | 0.474 / 0.549 / 0.651; 0.50 | 0.474 / 0.549 / 0.651; 0.45 |

- **Change is large and common.** 155 of 187 core targets changed by more than 0.1 log units. Persistence error averages 0.67 log units, roughly a doubling or halving of volume.
- **No arm can rank which tumors will grow.** Growth AUROC is about 0.5 throughout. The FLAIR models reduce error on changed cases (0.566 vs 0.642) mainly by shrinking toward the mean, which M does equally well.

## Behavioral checks

- **History and actions were used.** H and A predictions differ from L in every compartment.
- **Persistence error does not grow with the interval.** By horizon tercile it is 0.58, 0.65 and 0.45, with the longest intervals the most stable. This likely reflects clinical scheduling: patients doing well are scanned less often. It is a known confound, not a pipeline error.

## Exploratory (not pre-declared)

Merging core and cavity sharply reduces persistence error. Patient-uniform persistence error is 0.674 for core and 0.478 for cavity, but 0.442 for core plus cavity and 0.428 for all lesion labels combined. Much of the per-compartment "change" may therefore be core↔cavity relabeling between visits, which could be annotation exchange or genuine conversion.

## What this does and does not show

- **This bounds simple models of the volume endpoint.** With 90 patients and an endpoint that was measured correctly and scored fairly, a linear two-part model given the previous change or the delivered treatment timeline did not predict next-scan MU compartment volumes better than current state, at a detectable effect of about 5%.
- **It does not establish that history or treatment carries no information.** Three things are untested:
  - **Nonlinear models and other features.** Only linear two-part models on these features were tried.
  - **Measurement noise on MU.** The reviewed masks have unmeasured repeatability, and the core↔cavity result suggests label exchange is a large share of apparent change.
  - **Confounding.** Treatment assignment is confounded by indication, for example bevacizumab given because of progression.
- **Follow-up (same day): the [MU noise ceiling](MU_NOISE.md) was measured.** HD-GLIO-AUTO agrees with MU on the direction of 91–93% of these changes, and noise accounts for at most 16–42% of the change variance. The negative result above is therefore not mainly a measurement artifact.

## Corrections from the code review of December 1, 2026

Checked against `scripts/experiments/retry1/run_retry1.py` and `results_aggregate.json`. None changes the verdict.

- **The treatment encoding is incomplete** (`actions()`).
  - Immunotherapy and other agents are counted only if they are bevacizumab. Non-temozolomide drugs in the primary
    `chemo` column (for example lomustine) are dropped. A missing end date is treated as ongoing up to the target
    scan.
  - Treatments starting on the target scan's own day (`<= b`) are included, and they may have been decided after that
    scan.
  - `log_days_since_rt_end` is 0 both with no radiotherapy and when radiotherapy ended on the current scan's day;
    `rt_recent` separates the two.
  - So "delivered treatment adds nothing" applies to this encoding, not to treatment in general.
- **M changed after the threshold was frozen.** `threshold.json`, frozen first, records M's primary error as
  0.5607. The results report 0.5626 under the same git head, so the out-of-fold M fit is not reproducible run to run.
  The frozen MDE (4.6%) is a proxy built from M minus P, a model-vs-persistence difference rather than a
  between-arm one. The decision threshold was the 5% floor, not the MDE, so the verdict is unaffected.

