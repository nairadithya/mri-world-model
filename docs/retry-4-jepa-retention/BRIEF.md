# Retry 4: what a latent world model keeps — JEPA versus reconstruction on synthetic longitudinal MRI

**Status: agreed by the operator and pre-declared, 2026-11-24.** Committed before any code. Changes after this point
are dated amendments; the text above them is never edited. Amendments follow the retry-3 convention: declared
here, committed, then implemented.

## Why this experiment

Retry 3 found no learnable history or dynamics signal on four real cohorts, and every arm failed alike: the JEPA-style
latent model, the supervised probabilistic predictor, the block networks and the linear readouts (amendments 13–27).
That result is about the data. It cannot say anything about JEPA, for two reasons. The JEPA arm predicted in a
*frozen* BRAINIAC token space, so it never learned a representation. And the real data appear to contain no
predictable change to find (amendments 24 and 26).

This study asks the JEPA question where the ground truth is known and the encoder is trained.

## Decision brief (guardrails template)

**Question & capability tested.** Which content of a scan does a learned patient state keep, as a function of how
useful that content is for predicting the next scan, how strong it is, and how much training data there is? We
compare a temporal JEPA with a matched reconstruction world model and a supervised arm. Capability: per-scan
state (what is kept) and temporal dynamics (whether predictable change is learned), evaluated separately.

**Hypotheses.** Each is two-sided, and stated so that the data can contradict it.

- **H1 (persistence, not variance).** JEPA's retention of a feature rises with its temporal persistence τ, the
  probability it is still present at the next scan, and depends little on its amplitude. Reconstruction's retention
  rises with amplitude (variance) and depends little on τ. *Falsified* if JEPA's retention of transient features
  (τ = 0) matches reconstruction's within the detection limit at every N, or if JEPA's retention does not increase
  with τ.
- **H2 (nuisance).** JEPA's state is more invariant to per-scan acquisition nuisance than reconstruction's.
  *Falsified* if nuisance decodability from JEPA's state is not lower than from reconstruction's.
- **H3 (dynamics sample efficiency).** For predictable change, we compare N\*, the number of training sequences an
  arm needs to reach a fixed decoded-anatomy threshold, between JEPA and reconstruction. This is two-sided: either
  arm may be more efficient. Reported as the ratio N\*_JEPA / N\*_recon with a CI.
- **H4 (scaling form).** N\* follows a power law in change amplitude (SNR) and in predictable fraction, with
  arm-specific exponents. *Falsified* if a power law fits worse than a saturating or a piecewise alternative on
  held-out grid points.
- **H5 (real-data bridge).** The fitted law, evaluated at the change SNR and predictable fraction measured on the
  retry-3 cohorts, predicts the real null at N ≈ 1,214 pairs. *Falsified* if the law predicts a detectable gain at
  that N and the real data show none (or the reverse).

**Method.**

- *Generator (procedural, 64³ voxels, 2 mm isotropic, 2 channels standing in for T2 and FLAIR).*
  - Anatomy: a skull-stripped, brain-shaped ellipsoid with smooth random-field tissue classes and texture. It is
    fixed per patient across visits.
  - *Feature families* coexist in every scan, so one training run probes all of them:
    - Persistent detail (τ = 1): small static spots with random position and intensity, unchanged across visits.
    - Partially persistent detail (τ = 0.5 and τ = 0.9): spots that survive to the next scan with probability τ.
    - Transient detail (τ = 0): spots that appear in one scan only.
    - Each family is drawn at amplitudes of 0.5, 1 and 2 SD of tissue intensity.
  - *Lesion dynamics:* a lesion grows between visits along a direction and at a rate r that are fixed per patient.
    r is recoverable only from history (at least two earlier scans). An action bit (treatment) halves the rate
    when on. Stochastic new foci appear with a probability chosen so that predictable change makes up a fraction
    ρ of the total change; ρ is a grid knob.
  - *Nuisance per scan, drawn independently for every scan:* a smooth bias field, intensity scale and gamma, noise
    level, blur (resolution) and a ±2 mm rigid shift.
  - Sequences have four visits with variable gaps; the gap and the action are given as inputs.
  - A realism variant (below) plants the same families on real development scans.
- *Shared backbone.* Every arm uses the same 3D CNN encoder trained from scratch, a state dimension d of 256, the
  same temporal module over visits (gap and action through FiLM), the same parameter count within 5%, and the same
  optimizer steps, batch and augmentations. The learning rate is tuned per arm on a 3-point grid, widened if the
  pick lands on an edge.
- *Arms.*
  - **J (temporal JEPA).** The context encoder and predictor take scans up to t, plus the gap and action, and predict
    the EMA target encoder's state of scan t+1. Effective rank and distance-to-copy are logged.
    - J-reg variant: VICReg/SIGReg-style variance regularization in place of EMA. It tests whether the result is
      about the predictive objective or the anti-collapse device.
  - **R (reconstruction world model).** The same encoder and predictor, plus a decoder that predicts scan t+1 voxels
    with MSE.
    - R-mae variant: masked reconstruction of the current scan only. This is the static-state reference.
  - **S (supervised).** The same encoder and predictor, with a head that predicts the t+1 lesion and spot masks. It
    is the ceiling for labels being available.
  - **Floors.** A random-init frozen encoder and a copy/persistence predictor.

**Baselines.** Copy (persistence) for every future endpoint. The latest-scan-only state, without history, for the
dynamics endpoints. A persistence shrunk toward the mean for continuous targets. The random-init encoder as the
probe floor.

**Information cutoff & split.** The state at t sees only scans ≤ t plus the gap and the action to t+1. Teacher
targets are used only in training. The split is by procedural seed, and three sets never mix:
- training sequences (N on the grid);
- a fixed probe-training set (1,024 sequences);
- a fixed test set (2,048 sequences).

The probe set is the same size at every N, so probe sample size does not confound the scaling curves. The realism
variant uses only non-reserved development scans. **The forty reserved MU patients stay unopened.**

**Primary metrics.** All are read from the frozen state with linear probes; a 1-hidden-layer MLP probe is
secondary.

- *Retention per feature family:* probe AUROC for spot presence per 8 mm block, and R² for spot intensity at scan t.
- *Nuisance decodability:* R² for the bias-field coefficients, noise level and shift. Lower is better.
- *Dynamics:* R² for the rate r from the state at t, against the no-history state.
- *Decoded anatomy (guardrail 8):* the predicted t+1 state is decoded by a probe to where new lesion appears. It is
  scored with the retry-3 block endpoint and scorer (patient-uniform AUROC) and compared with copy and with the
  current-only arm. Latent loss counts for nothing.
- *Training dynamics:* every metric is also read at 8 checkpoints during training. Theory predicts *learning order*
  (Littwin et al. 2024), so feature families may be learned and then dropped, or never learned.

**Nuisance check.** Built in: nuisance is one of the feature axes (H2). In addition, test-time intensity and
resolution perturbations measure how much each arm's probe outputs shift.

**Grid.**
- Arms: J, R and S, plus J-reg and R-mae at three N values only.
- N: 128, 512, 2,048, 8,192 and 32,768 training sequences, spanning 2.4 decades.
- ρ ∈ {0.25, 0.75}, nuisance ∈ {low, high}, and 3 seeds.
- Core: 3 arms × 5 N × 2 ρ × 2 nuisance × 3 seeds = 180 runs. The variants add 2 × 3 × 2 × 2 × 3 = 72 runs.
- Capacity side sweep: d ∈ {64, 1,024} for J and R at the middle ρ and nuisance setting. Whether J drops
  low-persistence features may depend on a capacity bottleneck.
- Training budget: a fixed number of optimizer steps scaled with N (a declared schedule, the same for every arm),
  so that large-N runs are not under-trained.

**Realism variant.** The same feature families and lesion rule, planted on real development scans from MU
(non-reserved), LUMIERE, SAILOR and UCSF at native 2 mm 64³ crops, at the largest N the scans allow. The test is that
the synthetic curves pass through the realism points within CI at matched N. If they do not, the law is reported as
procedural-only.

**Pipeline/target version & validity status.** This is a new generator, so label placement is exact by
construction. Before the main run we check that every family's ground-truth mask overlays its intensity change
(10 random volumes, rendered and inspected). The noise ceiling is known exactly, because we control the label noise.
The realism variant reuses the retry-3 checked pipelines (cited, not rerun).

**Smallest detectable effect.** With a 2,048-sequence test set and 3 seeds, the detection limit is 2.8 × SE from
seed variance and test bootstrap. It is computed from the smoke run before the main grid. Declared useful gaps:
- 0.05 in retention AUROC or R² between arms;
- a factor of 2 in N\* (H3).

If a measured limit exceeds a useful gap, that comparison is labelled underpowered, and seeds are added before
any claim.

**Compute & runtime.** On `mosaic-gpu` (RTX 5090). The procedural generator runs on the fly on the CPU, so nothing
is stored at scale; the disk has about 49 GB free. Estimated runtime, to be recalibrated from the smoke run:
- small-N runs: about 5 min;
- 32k runs: about 60 min;
- core grid: about 60 GPU-hours;
- variants and capacity sweep: about 25 GPU-hours.

The first steps are a smoke run (2 batches end to end per arm, then save, reload and probe), then a single-cell
pilot (one setting of every arm at N = 2,048).

**Behavioral checks before trusting any result.**
- Shuffling the history changes J's rate probe at large N.
- The copy predictor scores zero on transient families.
- The random-init floor sits near chance on low-amplitude families.
- S beats copy on the decoded-anatomy endpoint at the largest N. If S cannot, the dynamics are too hard and the
  generator is retuned *before* J and R are compared.

**Stop rules.**
- If the S-arm check fails after one retune, stop and redesign the lesion rule.
- If J collapses (effective rank < 5% of d) in every cell, report that as the finding for that objective and run
  J-reg on the full grid instead of continuing to tune J.
- No new architectures are added to rescue a hypothesis after the grid is scored.

## Prior work to check before any novelty claim

- Littwin et al. 2024, the implicit bias of JEPA (deep linear self-distillation) toward predictive, low-noise
  features.
- Balestriero & LeCun 2024, on reconstruction learning high-variance features that are uninformative for
  perception.
- LeJEPA / SIGReg (Balestriero & LeCun 2025).
- Studies comparing what MAE and contrastive ViTs encode.
- Temporal and video JEPA (V-JEPA).

The candidate novelty is the *temporal*, sparse-change world-model setting, retention as a function of persistence
rather than variance, the N\* scaling law, and the real-data bridge. The literature check must confirm this before
the claim is written.
