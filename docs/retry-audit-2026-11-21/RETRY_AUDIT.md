# Retry audit: what must be redone before any reopening

**Prepared November 21, 2026.** This is a skeptical read-only audit of every experiment in `info/EXPERIMENTS.md`, done before any decision to reopen. It is not part of the canonical `info/` record. No data was loaded except the LUMIERE segmentation noise check (§1). The 40 reserved MU patients stay unopened.

**How it was done.** Four independent auditors each covered one slice of the record against a shared defect checklist. I then checked their highest-impact claims against the code and aggregates (§2). Each claim is marked as one of three kinds:

- **Measured:** we computed it.
- **Verified:** checked in code or a saved aggregate.
- **Record:** stated in the study's own documents.

The remaining items are auditor **inferences**, and they are flagged as such.

## Bottom line

- **No longitudinal claim survives.** Neither a positive nor a negative longitudinal result stands as a valid test of the question it asked. Four failures hit the history and forecasting studies together:
  1. **Noisy targets.** Whole-lesion volume targets are mostly segmentation noise, especially in log1p mm³ where tiny specks dominate. On per-region (octant) cells the noise is smaller, about 0.3–0.4 of the change (§1c). So noise alone does not explain R61/R62; low statistical power does more of the work (D1, D7).
  2. **A biased endpoint.** The endpoint mechanically favors persistence (D6).
  3. **Too few patients.** The scoring cohorts were too small to detect a realistic gain (D7).
  4. **Weak observation models.** The image-based studies sat on models that could not see lesions well (D10).
- **The positives are also suspect.** They rest on the same targets and controls. Several are probably artifacts: R57 context, R47's gain over persistence, MU cavity and structured gains, the frozen FLAIR candidate, and the early latent wins.
- **Some engineering facts hold.** These include the withdrawals, the R34 hemisphere fix, the R60 target tool, R48's fitting-budget lesson, and the R69/R70 architecture facts.
- **The study's conclusion is unsupported in both directions.** The record's own wording is "limited anatomical promise without demonstrated useful longitudinal world modeling." The evidence shows neither that a longitudinal world model works nor that it can't.

## 1. Measured: LUMIERE segmentation noise ceiling

DeepBraTumIA (the study's target) vs HD-GLIO-AUTO on the same scans: 599 visits, 508 consecutive pairs, 91 patients, log1p mL.

| | Enhancing | Whole abnormality |
|---|---|---|
| Disagreement between segmenters on the same scan, median | 0.16 | 0.39 |
| Estimated noise ÷ persistence change, median (SD-based / outlier-resistant MAD-based) | 0.57 / 0.23 | 0.99 / 0.66 |
| Same ratio, gap of 12 weeks or less | 0.49 | **1.14** |
| Appear/disappear events the other segmenter contradicts | 43–83% | 80% (n = 10) |

**Correction (2026-12-01).** The SD-based ratios use one noise SD pooled over all 599 scans, speck visits included,
for every subset. The gap ≤ 12 row therefore divides a pooled, outlier-inflated noise estimate by the smaller
persistence change of short gaps, which inflates its 1.14. The MAD-based column is the less biased reading. The
"empirical" segmenter-delta disagreement in `noise_ceiling.py` compared |Δ_DBT| with |Δ_HDG|, which ignores pairs
where the tools disagree on the direction of change. A signed version is added to the script, but it has not been
rerun: the per-visit tables were not kept.

**Caveats on the method.** Disagreement between two segmenters also includes the tools' different label definitions, so it is a proxy, not test–retest noise. The study's early endpoints used log1p(**mm³**), not mL, where single-voxel specks dominate. The noise on those endpoints is likely worse than this table shows.

**Files.** Scripts and summary: `docs/retry-audit-2026-11-21/noise-ceiling/`. Per-visit tables: session scratchpad only.

**Geometry finding (corrected November 21).** The first check reported that DeepBraTumIA "native" masks had reordered axes relative to HD-GLIO-AUTO on 364 of 599 visits, with Dice 0 when overlaid as stored. Follow-up showed that DeepBraTumIA's array axes are reordered, but its header affines account for this.
- **DeepBraTumIA native masks are correctly placed.** Affine placement matched the best of 48 orientations on 12/12 visits.
- **The misplaced file is HD-GLIO-AUTO's `segmentation_CT1_origspace`.** On a random sample of 24 visits, its world-space centroid was a median of 85 mm (max 144) from DeepBraTumIA's, and over 20 mm away on 22/24.
- **HD-GLIO-AUTO's `segmentation_FLAIR_origspace` agrees with DeepBraTumIA:** median 4 mm, max 22 mm.
- **The noise-ceiling numbers above are unaffected.** The two HD-GLIO-AUTO files give matching volumes (median |log ratio| 0.002), and volume does not depend on placement.
- **The study's own masks are not affected.** The study's loaders use DeepBraTumIA atlas masks via affine mapping.

## 1b. Measured: study mask-to-image misalignment (LUMIERE, R35–R61 era)

Method: 25 visits, one per patient, seed 0, all with nonempty masks. The study mapped DeepBraTumIA atlas masks onto its own pipeline's pre-resize CT1 grid by header affine only (`align_masks`, `src/preprocessing/geometry.py`). We reproduced that mapping exactly, then rigidly registered DeepBraTumIA's own atlas CT1 to the pipeline CT1 to estimate the residual. Files: `docs/retry-audit-2026-11-21/misalignment/`.

| Quantity | Median | p90 |
|---|---|---|
| Mask centroid shift (mm) | 9.7 | 16.8 |
| Mean surface displacement (mm) | 10.1 | 17.3 |
| Rotation (deg) | 6.8 | 16.2 |
| Dice, study-mapped vs corrected mask | 0.62 | 0.79 (min 0.20) |
| Mask foreground outside brain, study-mapped / corrected | 6.1% / 0.9% | 14.3% / 8.0% |

- **Pattern.** The offset is partly systematic, about 6 mm inferior on average, consistent with a template mismatch. On top of that is large per-visit scatter. 76% of visits are shifted more than 5 mm, and 20% have Dice below 0.5.
- **Overlays.** The corrected contours sit on the visible lesion. In one case the study-mapped mask lies in the ventricles, about 22 mm from the lesion.
- **Uncertainty.** The residual is a registration estimate, and only 7 of 25 overlays were inspected. Only CT1 was used, while the pipeline registered each sequence separately.
- **What it affects.** Native-grid volumes are unaffected. Dense-mask supervision and Dice (R35, R36, R49, R52) and anything spatial (R56–R61 regional pooling, ROI and lesion-local work) trained or scored against masks that were about 1 cm off the image.

## 1c. Measured: noise on the exact study endpoints, and minimum detectable effects

Method: same 599 visits as §1. Spatial analyses use HD-GLIO-AUTO FLAIR-space masks, warped to the DeepBraTumIA atlas grid with DeepBraTumIA's FLAIR transform. Median whole-abnormality Dice between the two tools is 0.73 (enhancing 0.48); resampling alone costs little (Dice floor 0.945). We assumed the atlas grid matches R60's reference grid but did not check. Files: `docs/retry-audit-2026-11-21/noise-ceiling/endpoints/`.

| Endpoint (patient-uniform; estimated noise ÷ persistence change) | Enhancing | Whole |
|---|---|---|
| A: compartment volume, log1p(mm³) (early P1 endpoint) | 0.84 | 1.21 |
| A in log1p(mL) | 0.35 | 0.66 |
| B: octant cells, log1p(mL) (R60/R61 endpoint), all cells | 0.28 | 0.42 |
| B, nonempty cells / changed cells | 0.27 / 0.27 | 0.38 / 0.34 |

*Estimator note (added 2026-12-01).* The A rows use the scan-level SD estimator (SD of the DBT−HDG disagreement,
converted to an expected pair change). The B rows use the pair-change proxy (mean |pair change of the disagreement|).
These are not comparable, and the mix exaggerated how much cleaner octants are than whole-compartment mL. Matched
values from `endpoints_aggregate.json`:

| Endpoint, estimator | Enhancing | Whole |
|---|---|---|
| A in log1p(mL), pair-change proxy | 0.31 | 0.51 |
| B, all cells, scan-level SD | 0.78 | 0.92 |

On either single estimator, octant cells are about as noisy relative to persistence as compartment mL (proxy: 0.28
against 0.31 enhancing, 0.42 against 0.51 whole), not several times cleaner. The SD estimator pools scans, so it is
inflated by the speck visits described below.

- **mm³ endpoints are dominated by specks.** For enhancing, visits where either tool has fewer than 100 voxels hold 94% of the squared disagreement.
- **Persistence is not at the ceiling on octant cells.** A perfect-information model could in principle beat it by up to about 74%, or 49% if all disagreement is target noise. *(Correction 2026-12-01: the 74% case used w = 0.5. Under equal independent tool noise the matching weight is w = 1/√2, which lowers this ceiling. `analyze.py` is fixed, but the per-visit tables needed to rerun it were not kept, so the corrected ceiling and the w = 0.5 MDE rows below are pending a rerun. The w = 1 figures are unaffected.)*
- **Minimum detectable effect, octant endpoint, 80% power, family-adjusted intervals.** These are rough bounds that depend mostly on how much the gain varies across pairs and patients.

| Cohort | Gain varies only by pair | Gain varies by patient |
|---|---|---|
| 8 patients / 30 pairs (R61) | 17% | 46% |
| 18 patients / 33 triples (R62) | 15% | 26% |
| 26 patients / 117 pairs (R35 era) | 6% | 18% |

With noise weighted fully onto the DeepBraTumIA target, R61's cohort cannot reach 80% power even for a perfect model. The 5% useful-gain gate was below the detectable effect for every forecasting cohort.

## 2. Spot-checks of auditor claims

| Claim | Status | Evidence |
|---|---|---|
| Early image, history and JEPA ridges predicted the absolute target level from frozen features. They never received the current volume, while persistence did. | **Verified** | `src/harness/analysis/anatomy_baselines.py:73-123` |
| The acquisition selector is additive in state × action. State terms cancel in the argmax, so the direct policy is a fixed order by construction. | **Verified** | `src/patient_state/acquisition_policy.py:99-127` |
| Information-program MRI and history projections are randomly initialized and added into the warm-started scalar hidden state. The arms do not start at the matched baseline. | **Verified** | `src/patient_state/information_quantity.py:20-37` |
| R57's "shuffled" correspondence control swaps only octants 3↔4, so 6 of 12 cube edges are preserved. | **Verified** (permutation in record; edge count by enumeration) | `info/METHODS.md:699` |
| R62's loss to persistence comes from empty cells (P 0.012 vs ridges ≈0.047). The ridges beat P on nonempty and changed cells by about 6–7%, but L did so too. | **Verified** | `info/EXPERIMENTS.md:1168-1179` |
| R67's registered-persistence lesion MAE is flat across gaps: 1.023 / 1.024 / 1.046 at 0 / 1–8 / >8 weeks. Zero-week persistence gradient error (0.260) is worse than the fitting-mean image (0.239). | **Verified** (0-week stratum is only 5 patients) | `info/r67_history_metrics.json` gap_strata |
| The mixture-likelihood floor zeroed true-tissue gradients for 6,879 of 8,144 core cells on one pair. Only the cavity-state recipe was rerun. | **Record**. That the Nov 6 structured-transition and FLAIR-candidate runs used the floored code is **inferred** from dates, not verified. | `info/EXPERIMENTS.md:2715-2721` |
| Masks are order-0 resampled to the image grid, then nearest-resized to 96³ or 24³ (point sampling, no area preservation). | Auditor-cited, not re-read by me | `src/preprocessing/geometry.py:207-215` |
| R47's gain over persistence is regression to the mean from noisy current measurements. | **Inferred**. It needs R47's private coefficients, which should show a negative slope on current volume. | `run.py` (R47) |

## 3. Cross-cutting defects (consolidated codes)

| Code | Defect | What it does to results |
|---|---|---|
| **D1** | **Target noise.** A single automated segmenter is the target, and no noise ceiling exists. On MU, reviewed masks were never adjudicated longitudinally. | Visit-to-visit change is ≈ measurement noise. Persistence sits near the ceiling, and any gain is capped. Appear/disappear "events" are often artifacts. |
| **D2** | **Segmenter off-distribution.** A pre-op segmenter was applied to post-op LUMIERE scans, folding cavity into necrotic/non-enhancing tissue. A suspect extracranial label was kept. LUMIERE (no cavity label) was mixed with MU (cavity label). | Cavity remodeling scored as tumor change. Joint-training labels contradict each other. |
| **D3** | **Mask–image correspondence.** Images (own rigid MNI2009c pipeline) and masks (DeepBraTumIA atlas outputs) were joined by affines only, and template equivalence was never shown. Only ~21 overlays were reviewed. DeepBraTumIA native axes are reordered but correctly described by their affines; HD-GLIO-AUTO CT1-space masks are misplaced in world space (§1). **Measured: study masks were a median 10 mm off the images (§1b).** Masks were point-sampled to 96³/24³. | Dense supervision, Dice and change maps may be systematically offset. Thin rims are lost. |
| **D4** | **Preprocessing.** Each sequence and each visit was registered independently, with no intra-patient registration. HD-BET can silently fall back. A 96³ resize gives ≈2.0×2.4×2.0 mm voxels without anti-aliasing. Z-scoring runs over each volume's own nonzero voxels, which couples intensities to lesion load and gives the target its own scale for free. The upstream atlas pipeline may have used the "withheld" FLAIR. LUMIERE and SAILOR pipelines differ (PLHM). | False change from registration jitter. Persistence of images is degraded (R67 flat persistence). Cross-cohort shift. |
| **D5** | **Coarse and arbitrary regional targets.** Pre-R60 log-counts erased burden and flipped change directions. Octants are bisections of the image box, not anatomy. | All pre-R60 regional results are invalid. Octant boundaries split lesions arbitrarily. |
| **D6** | **Endpoints that favor persistence.** Zero-inflated per-cell MAE; squared-error fitting vs absolute-error selection; unpenalized intercepts on empty cells; penalty at grid edge (100); Gaussian predictives on bounded, zero-inflated targets; mean-volume gates on log-normal outputs; "presence" = 1 voxel; log1p(mm³) specks. | Persistence or empty predictions win by construction. CRPS rewards width. |
| **D7** | **Power and inference.** Scoring cohorts of 5–26 patients; bootstraps conditional on the fitted models (no refit of selection); zero-tolerance gates and multi-condition conjunctions; no minimum detectable effect (MDE). | "Failed" often means "tiny and underpowered". |
| **D8** | **No actions or timing.** No treatment timeline; same-week and surgery-spanning pairs; LUMIERE week bins; MU date conflicts (21 scans after recorded death, 2 undated). | Forecasting is ill-posed and the dominant driver of change is unobserved. |
| **D9** | **Leakage and reuse.** A40-type leakage (withdrawn). Adaptive reuse: the same 18 R65A scoring patients scored R65A, R66, R69, R70, R71 and R67; the unseen26 cohort was reused through R35–R38. R57's endpoint was switched after R56 outcomes. Pretraining-corpus overlap (BrainIAC, OpenMind) is unverified. | The "scoring" sets are development sets, and positives are inflated. |
| **D10** | **Weak observation model.** Encoders reach Dice ≈0.07–0.31. Several forecast models failed readiness. | History can't show through a model that can't see the lesion. |
| **D11** | **Broken comparisons or controls.** Level-target readouts vs persistence (verified). Weak R57 shuffle (verified). Mismatched R67 donor (alignment coverage 75–84% vs 97–99%). Random-feature-only control in R71. Strawman ridge in R65A. Latent persistence without a shrinkage null. No "persistence shrunk toward the mean" null anywhere. R36 objective equals its metric for C/D but not B. R36 D nuisance scored on its own training perturbation family. | Wins and losses reflect the control, not the hypothesis. |
| **D12** | **Implementation.** Degenerate acquisition selector (verified). Randomly initialized MRI projections perturb the warm start (verified). Floored mixture loss not rerun on affected studies. Unexplained SAILOR cache nondeterminism (A21/A23). Verification only replays its own calculation. Projector untrained in early JEPA. | Some results are bugs, not science. |
| **D13** | **Cross-cohort label mismatch.** LUMIERE uses exclusive DeepBraTumIA labels; SAILOR uses separate ONCO files. Empty-core rate is 7/149 vs 58/269. | Every SAILOR transfer result is confounded. |

## 4. Experiment-by-experiment verdicts

Verdicts:

- **MUST RETRY:** a current claim rests on it and it is invalid.
- **RETRY AFTER FIX:** retry only once the listed prerequisite (§5) is in place.
- **KEEP:** the result holds as stated.
- **MOOT:** superseded and should not be cited.

### Forecasting and history (the core question)

| ID | Recorded result | Main defects | Verdict | Prerequisites |
|---|---|---|---|---|
| R62 MU measured history | H ≈ L; H 10% worse than P | D6 (empty cells), D5, D7 (18 pts), D1 (MU noise unmeasured), D8 | **MUST RETRY** | P0, P3, P5 |
| R61 LUMIERE measured history | H ≈ L; H 2.7% worse than P | D6, D1, D7 (8 pts), D9, D2/D3 | **MUST RETRY** | P0, P1, P3 |
| R59 | History null | D5 targets superseded | MOOT (keep its target diagnostic) | — |
| R58 spatial latent forecast | Null | D5, D10 (2/10 ready), D6 Gaussian CRPS | RETRY AFTER FIX | P1, P3, P4 |
| R56 regional assimilation | Null | D5, D10 | MOOT; fold into the R57 retry | — |
| R53 missing-FLAIR forecast | Null forecast; completion +2.8% | D4 (mean image beats persistence by 12%), D10 (8/8 failed readiness) | RETRY AFTER FIX | P2, P4 |
| R47 forecasting | **+** Lq beats P by 10% CRPS; history null | D1/D11 (regression-to-mean null missing; inferred), D7 (conditional bootstrap), D8 (realized interval), stress test omits appear/disappear | **MUST RETRY** | P0, P3 |
| R43 continuous vs discrete | Discrete better; neither beats P | D8, D1 | RETRY AFTER FIX | P0, P5 |
| R44 postoperative context | Null | D8 (no treatment dates) | RETRY AFTER FIX | P5 |
| R41 crops / past-only | Null; ridge beats P by 12.5% | D11 (regression to mean), D3/D2 | MOOT (absorbed by R47) | — |
| R40 trainable horizon | Null | D10, D8, D1 | MOOT | — |
| R39 treatment status | Null | D10 (state error ≫ effect), D13, D8 | RETRY AFTER FIX | P4, P5 |
| R38 joint state + dynamics | Null; harms state | D10 (P and E beat every arm), D1, D3/D4, D7, D9 | RETRY AFTER FIX | P0, P1, P2, P4 |
| R37 frozen spatial dynamics | Null | Same as R38; pooled volume head | RETRY AFTER FIX | Same as R38 |
| R37 E noise ablation | "+" tiny | Smoothing an empirical predictive always lowers CRPS | KEEP as trivial; never cite as a gain | — |
| R67 current-FLAIR history | Null | D4/D11 (persistence flat across gaps, verified), D11 donor mismatch, D8 same-week pairs, D7, no history-usage probe | **MUST RETRY** | P1, P2, P5 |
| Structured transition (Nov 6) | LU null; MU history +0.009 | D12 (likely floored loss), D6 (empty-dominated), D7 (13 pts), D3, D8 | **MUST RETRY** | P3, loss fix, P5 |
| Integrated forecasting first config | Worse than P | D1/D3, D8, D10 | MOOT | — |
| MU cavity-state forecasting | + Dice/CRPS vs P | D6 (gain from deleting core; nonempty core Dice ≈0.01), D12 | MOOT; **do not cite its positives** | — |
| Mixture-likelihood repair | Core still fails | Selection protocol changed with the loss; other recipes not rerun | RETRY AFTER FIX | Rerun all affected recipes, same selection |
| Amount-first | Gate fails | D6 (presence = 1 voxel), D7, D10; presence never learned (loss imbalance) | RETRY AFTER FIX | P3, P4 |
| Gaussian count | Gate fails | D6, D7 | MOOT | — |
| Frozen-state information program | "MRI hurts NLL" | D12 (random-init perturbation, verified), overfitting a 1542→32 layer on ≤156 pairs, seed lottery | **MUST RETRY** (the "MRI hurts" reading is invalid) | Zero-init gated residual |
| Scalar vs PCA-MRI quantity | Both fail | D6 (mean gate on log-normal fails by construction), D7 | RETRY AFTER FIX | P3 |
| R68 preparation | Blocked | Chosen endpoint is the noisiest regime (D1); D8 | RETRY AFTER FIX | P0, P5 |
| P1 anatomy baselines (A38/A39, current-volume ridge 0.973) | All ≈ or worse than P | D11 level-target readouts (verified), D1, D6, D7 | **MUST RETRY** (image/JEPA "worse than P" is invalid as a forecasting test) | Residual readouts, P0 |
| A40 history-only rerun | Tied with P | D1, D6, D7 | Withdrawal KEEP; forecast RETRY AFTER FIX | P0, P3 |
| A14/A15 treatment conditioning | Null | D8, old cache | RETRY AFTER FIX | P5 |
| Multi-horizon head, A24, A41 latent wins | + in latent space | D11 (no shrinkage null), retrospective gap, D9 | MOOT; positives likely artifacts | — |

### Current-state, change and representation

| ID | Recorded result | Main defects | Verdict | Prerequisites |
|---|---|---|---|---|
| R35 state | **+** MAE 1.11 vs 1.50 | D1/D2 (learns DeepBraTumIA incl. errors), D3, supervision confound, empty-target MAE 5.7–9.6 | RETRY AFTER FIX | P0, P1 |
| R35 paired change | + vs zero change; ≈ independent subtraction | D1 (reproduces noise), D4, weak zero-change control | RETRY AFTER FIX | P1, P2 |
| R35 nuisance | Resolution harm; intensity "invariance" | Invariance is trivial because z-scoring cancels it | KEEP the harm; intensity claim MOOT | Real rescans (R64) |
| R36 C vs B | Inconclusive | Change target = XOR of independently registered masks; D1, D4, D7 | **MUST RETRY** | P1, P2 |
| R36 C retention "VERIFIED" | + | Margin arbitrary vs unknown noise floor | RETRY AFTER FIX | P0 |
| R36 nonlinear head gain | + | D11 (objective = metric for C/D only) | MOOT | — |
| R36 D nuisance | Null/− | Scored on its own training perturbations | RETRY with held-out real nuisance | R64 |
| R49 pretraining | **+** Dice +0.040 | D3 (point-sampled, affine-joined masks), D9 (overlap, reuse), D10 (absolute Dice 0.16–0.20) | RETRY AFTER FIX. Relative gain plausible: no empty-target gaming found. | P1, P4 |
| R48 | Fitting-budget lesson | — | KEEP | — |
| R52 token interface | Null; Dice 0.067 | D10 (foreground on 99–100% of empty targets), D3 | MUST RETRY only if encoders matter | P1, P4 |
| R54 / R55 fitting diagnostics | Null | Instruments; D4 targets | KEEP | — |
| R57 regional context | **+** −11.35% nonempty MAE | D5 (never retested on R60 targets), D11 (weak shuffle, verified), D9 (endpoint switched after R56), D7 | **MUST RETRY**; treat as unconfirmed | P3, fresh patients |
| R60 target tool | Fix verified | Consistent with the same masks, not correct; octants kept | KEEP as a tool | Rederive on verified masks / parcels |
| R65A sequence additions | **+** T2 −30.9%; T1 −5.3% | D4 (target self-normalized; FLAIR may be used upstream), D2, D9 (reused 18), D11 strawman ridge | T2: KEEP (large, expected). T1: RETRY on fresh patients. | P2, P4 |
| R66 (all stages) | Mixed / procedural | n = 2 diagnostics; D4 | KEEP / MOOT | — |
| R69 spatial access | + | Skip U-Net vs bottleneck: true by construction | KEEP as an engineering fact; uninformative for world models | — |
| R70 compact readouts | − | Expected given R69 | KEEP / MOOT | — |
| R71 complete-state reuse | + vs random; − vs direct | D1/D2 (Dice vs noisy labels; margin uninterpretable), D11 (random-only control), D6, D9 | RETRY AFTER FIX | P0, P4, add a trained-on-other-task control |
| Cavity supervision | + MU anatomy; − LU native | D6 (empty-core/FP gains; nonempty +0.030 CI crosses 0), D2, baseline never trained on cavity, D9 (selection = evaluation patients) | RETRY AFTER FIX | P4, LU cavity labels |
| Frozen MU24 FLAIR candidate | + 0.0126 | Post hoc, likely floored loss, exclusive-label coupling, 13 pts | **MUST RETRY** (candidate status invalid) | Loss fix, prespecified endpoint, P4 |
| Integrated observation baseline | + matched-input gain | D2, D4, D9 | MOOT | — |
| Acquisition JEPA | No adaptive gain; completion + | D12 (degenerate selector, verified); oracle headroom 0.0018 < 0.02 gate; completion gain = training-subset mismatch | **MUST RETRY (redesign)**. "Acquisition doesn't matter" is unsupported. | State × action selector; achievable gate |
| R63 synthetic world | Null | Generator has no label noise and implausible scale; no competence check | MOOT, or retry with a calibrated generator | P0 numbers for calibration |
| R64 repeat-scan access | Blocked | — | **MUST RETRY**: the only true test–retest source | dbGaP access |

### Clinical and RANO, early pilots

| ID | Recorded result | Main defects | Verdict |
|---|---|---|---|
| P0 RANO (+0.0623, lower bound 0.0003) | Marginal + | D7, D9, label ambiguity | MOOT unless RANO returns, then MUST RETRY |
| R50/R51 v1–v3 clinical / JEPA | Null | D7 (every arm lost to prevalence), D9. v2 text still claims "resolved confounds" in EXPERIMENTS.md:1637–1642 (stale). | KEEP as power-limited null; fix the stale text |
| A25–A35 RANO, comparators, ROI probes | Null | D3 (pre-R34 geometry), D10, unfaithful comparators | MOOT; A26/P2.3 retry after P1 if lesion-local returns |
| A16–A23 SAILOR reprocessing | Persistence wins | D4, D12 (unexplained cache nondeterminism), D13 | RETRY AFTER FIX (harmonized pipeline; explain the cache bug first) |
| A1–A7 pilots, corrupt weights, A8 correction, withdrawals (A9–A13, A40, P2.4) | — | — | KEEP |

## 5. Prerequisites, in dependency order

None of these needs the reserved MU patients. P0–P3 need no training.

- **P0. Noise ceiling and MDE for each endpoint.**
  - Extend §1 to the exact endpoints used: per-compartment, per-region, log1p mm³ and mL.
  - Measure MU reader or segmenter variability, e.g. run HD-GLIO or another BraTS-post-op model on MU development scans and compare against the reviewed masks.
  - Compute the minimum detectable effect for each planned contrast at the available patient counts.
  - Pursue R64 (RIDER/QIN dbGaP) for true test–retest.
- **P1. Geometry.**
  - Guard mask placement in the loader (added: `src/preprocessing/mask_guard.py`, opt-in in `align_masks`), with unit tests. Never use HD-GLIO-AUTO `segmentation_CT1_origspace` spatially.
  - Quantify the residual mask→image misalignment of the old pipeline on a random sample.
  - Use the released atlas images and masks, or one shared registration chain.
  - Replace point-sampled mask downsizing with area-preserving fractions.
- **P2. Longitudinal registration and normalization.**
  - Register each patient's visits to each other, with a single resampling.
  - Normalize against a reference region, not the target volume itself.
  - Confirm that same-session or same-week persistence approaches the noise from P0. This is the check R67 failed.
- **P3. Endpoint redesign.**
  - Use a two-part (hurdle) model or quantile/median fitting.
  - Report nonempty, changed and empty cells separately, with direction-of-change AUROC.
  - Use bounded-support predictive distributions.
  - Use anatomical parcels instead of octants.
  - Use a presence threshold of a meaningful size, e.g. ≥0.5 mL.
  - Add a null of persistence shrunk toward the mean.
  - Use nested bootstraps that refit the selection.
  - Search penalty grids wide enough that the selected value is not at the edge.
- **P4. A competent current-state reference.**
  - Before any history test, the observation model must reach a Dice and volume error clearly below visit-to-visit change.
  - Benchmark it against a standard post-op glioma segmenter (e.g. nnU-Net or BraTS-post-op).
  - Treat the 18 R65A patients and the unseen26 cohort as development data.
- **P5. Actions and timing.**
  - Build a treatment timeline (RT start and end, TMZ, bevacizumab, re-resection) from the MU workbook.
  - Exclude or flag surgery-spanning and same-week pairs.
  - Frame forecasting as action-conditioned, with the confounding-by-indication caveat.
  - Resolve MU date conflicts.
- **Loss and control fixes before rerunning neural recipes:**
  - fixed mixture likelihood everywhere;
  - zero-initialized gated additions;
  - an acquisition selector with state × action interactions and an achievable gate;
  - a trained-on-other-task control for R71;
  - a properly randomized graph control for R57.

## 6. What still holds

- **Withdrawals and corrections:** A40, P2.4, A8/A24 correction, corrupt-weight pilot, A21 withdrawal.
- **Fixes and tools:** the R34 hemisphere fix (but it did not catch the axis reordering); R60 as a volume-conservation tool.
- **Engineering and fitting facts:** R48's fitting-budget lesson; R54/R55 as instruments; R69/R70 as architecture facts.
- **Other results that hold:** R35's resolution-harm finding; R65A's T2 benefit (large, consistent with physics); the saved amount-first distribution analysis.

## 7. Limits of this audit

- **Reviewers.** The auditors were language models reading the record and code. Their mechanisms, e.g. regression to the mean in R47 or octant splitting in R57, are hypotheses until tested. I checked only the eight claims in §2.
- **Inaccessible material.** Private artifacts on the retired GPU host were not accessible: checkpoints, coefficients, per-patient predictions, `scratch/` code for R65A–R71 on that host.
- **Unverified items.**
  - Whether specific Nov 6 runs used the floored loss.
  - BrainIAC/OpenMind corpus overlap.
  - SAILOR ONCO mask exclusivity.
  - Whether DeepBraTumIA preprocessing used FLAIR.
  - MU label semantics.
- **Possible double-counting.** Auditors may have counted the same flaw under different labels. The D-codes above consolidate them.
