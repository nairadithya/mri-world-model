# Research guardrails

## Objective

The research question is whether a **JEPA world model for longitudinal MRI** can maintain a patient-state representation from available scans and predict meaningful aspects of later scans, with uncertainty, conditioned on known interventions where available, while separating acquisition nuisance. JEPA is the method under test, so every claim about it needs a matched non-JEPA comparison. Per-scan state and temporal dynamics are distinct questions; evaluate both.

**Publication target: [ICWM 2027](https://icwm.cc/call-for-papers/)** (International Conference on World Models). The submission deadline is December 22, 2026 (AoE). It is archival, single-blind, at most 9 pages excluding references and appendices, and submissions are public on OpenReview immediately. Implications:

- **Scope.** World modeling must be the paper's central contribution. The venue defines world models as including action-conditioned prediction of responses to interventions, so treatment-conditioned dynamics fit, and "Dynamics, prediction, simulation" or "Applications" is the natural area. Medicine is not named in scope, so the paper must argue its world-model contribution directly.
- **Self-contained evidence.** Essential evidence must appear in the main paper; reviewers need not read appendices.
- **Privacy.** Because submissions are public, only aggregate results and public-data figures can appear. No SAILOR images or participant-level data.

## Scientific standards

1. **Patient-clean splits and information cutoff.** Never leak future scans, masks, volumes, embeddings, inter-visit gaps ending at future visits, or future treatment decisions into prediction-time inputs. Teacher observations are training targets only. An action-conditioned forecast may take the intervention delivered between visits as an explicit input. Label it a conditional prediction, not a prospective forecast, and note confounding by indication.
2. **Meaningful, fair baselines.** For a longitudinal claim, compare against matched latest-scan-only and persistence controls on the same cohort and horizon. Every learned arm gets the same information as persistence: it receives the current measurement and predicts change from it. Include a "persistence shrunk toward the population mean" null so that regression to the mean is not mistaken for learning.
3. **Evaluate anatomical or clinical outputs, not just latent loss.** A falling latent or training loss does not establish representation quality or learned dynamics.
4. **Check acquisition nuisance.** Test sensitivity to resolution or intensity perturbations so scanner differences are not mistaken for disease progression.
5. **Keep evidence labels honest.** Automated segmentation masks are proxy targets, not expert-adjudicated biological truth. Reused LUMIERE splits and SAILOR transfer cohorts are development evidence, not untouched final validation. Do not reopen completed negative or inconclusive sweeps to manufacture a positive result.
6. **Skepticism applies to nulls too.** A result reported as a claim, positive or negative, states the smallest effect its cohort could detect. If the useful-gain threshold is below that, report the result as underpowered, not as evidence against the hypothesis. The detectable-effect calculation is cheap: run it from saved noise and change estimates before scoring.
7. **Endpoints must not favor persistence by construction.**
   - Do not use log1p of mm³ volumes, where single-voxel specks dominate.
   - Report empty, nonempty and changed cells separately.
   - Fit zero-inflated targets with two-part (presence, then amount) or median/quantile models, not squared error scored by absolute error.
   - Widen any hyperparameter grid whose selected value lands on its edge.
   - Prefer anatomical regions over bisections of the image box.
8. **JEPA claims.**
   - Compare JEPA against a matched non-JEPA arm (direct supervision, or volume/pixel prediction) with the same encoder, data and compute.
   - Latent-space wins do not count. A predicted future latent must decode to anatomy that beats persistence and current-only controls.
   - Monitor representation collapse, such as the effective rank of latents, during training.

## Measurement validity (triggered, not per experiment)

Measurement checks belong to a **data pipeline and target version**, not to each experiment. Run them once and reuse the recorded result. They are required only when one of these happens:

- A new data source, label source or segmenter is introduced.
- A new registration or resampling path joins masks to images.
- A new endpoint or unit is defined.
- A claim is about to go into the paper.

The checks:

- **Label placement.** Overlay a random sample of about 10 visits and measure the registration residual. Never join two independently registered spaces by affine alone. Use the label provider's space, or carry masks through the same transform as the images.
- **Noise ceiling.** Compare against a second segmenter or reader, or repeat scans, in the exact units being scored.

Exploratory experiments on an already-checked pipeline cite the existing result and proceed. Current results for the original LUMIERE pipeline are in [`docs/retry-audit-2026-11-21/`](../docs/retry-audit-2026-11-21/RETRY_AUDIT.md). That pipeline failed label placement: masks were a median 10 mm off the images. Its noise ceilings are measured for whole-compartment and octant endpoints.

## Execution discipline (keep it lean)

- **One branch, direct execution.** Implement an experiment directly on one branch in the main checkout. Do not fan out across multiple worktrees, run competing architecture bakeoffs for routine plumbing, or block on multi-round subagent review ceremonies.
- **Run a fast real-data smoke test early.** Before launching a full multi-seed GPU run on the authorized compute host, run 1–2 real batches end-to-end (data load → forward/backward → checkpoint save/load → evaluation scorer) to catch shape, normalization, or path mismatches immediately.
- **Verify behavior, not only replay.** Replaying saved predictions proves consistency, not correctness. Add a cheap behavioral check for the property the experiment depends on, for example:
  - a warm-started arm equals its baseline at step 0;
  - a policy's choices vary with patient state;
  - shuffling the history input changes predictions;
  - persistence error grows with the gap between visits.
- **Caveats expire.** If the same "X is not established" caveat appears in a second experiment, resolve it or open a blocking item in `info/TODO.md`. Do not copy it forward again.
- **Foundation review after repeated nulls.** After three consecutive null or inconclusive results on the same data and targets, the next step is a review of data, targets and controls, not a new architecture.
- **Budget scoring cohorts.** A scoring cohort is used for a fixed, declared number of comparisons, after which it is development data. Keep one untouched cohort for the paper's final claim.
- **No custom budget-policing wrappers.** Compute and time budgets are planning bounds for scoping experiments. Never build custom process-tree supervisors, wall-clock kill-switches, or hash-bound ledger authorities that can crash a GPU training run mid-flight.
- **Dialogue stays dialogue.** Discussing ideas, literature, or next steps does not require writing a formal decision brief or modifying canonical docs until an experiment is selected.

## Experiment decision brief

Before starting a new training experiment, agree on this short brief with the operator:

```text
Question & capability tested:
Hypothesis & method (JEPA arm and matched non-JEPA arm, if a JEPA claim):
Baselines (latest-scan-only, persistence, shrinkage-to-mean, simpler comparator):
Information cutoff & split (actions used as inputs, if any):
Primary metric & nuisance check:
Pipeline/target version & its measurement-validity status (checked / needs check):
Smallest detectable effect at this cohort size vs. useful-gain threshold (for claims):
Compute target & approximate runtime:
Stop rule / what falsifies the hypothesis:
```
