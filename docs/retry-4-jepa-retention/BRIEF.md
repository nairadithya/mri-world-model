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

## Amendment 1 (2026-11-24): implementation specification, declared before code

This fixes the choices the brief left open. It changes no hypothesis, arm, grid or threshold.

**Generator constants.**
- Volume: 64³ voxels at 2 mm; blocks are 4³ voxels (8 mm), so there are 16³ blocks.
- Sequences: four visits. Gaps ~ U(0.5, 1.5), and an action bit ~ Bernoulli(0.5) for each interval.
- Spot families: τ ∈ {1, 0.9, 0.5, 0} × amplitude ∈ {0.5, 1, 2} SD = 12 families.
  - Each family has 3 spots per scan, Gaussian σ = 1.2 voxels, with per-spot amplitude ×U(0.75, 1.25).
  - At each visit a spot survives with probability τ; otherwise it is redrawn somewhere else.
- Lesion: a capsule of radius 4 voxels from the start point to a front that moves along a fixed per-patient direction.
  - The front moves by r · gap · (0.5 if the action bit is on, else 1), with r ~ U(1.5, 4.5) voxels.
  - Random foci of radius 3 voxels appear 3–12 voxels from the lesion. Their count per interval is
    Poisson(λ) with λ = (1 − ρ)/ρ. With these sizes this makes the expected predictable and random new volumes
    split in the ratio ρ : (1 − ρ). The realised split is logged.
  - The lesion adds +2.5 SD in both channels.
- Nuisance per scan, applied in this order:
  1. a rigid shift: ±0.5 voxels for low nuisance, ±1 voxel for high;
  2. blur: σ ~ U(0, 0.3) for low, U(0, 1.0) for high;
  3. a multiplicative bias field: linear coefficients ~ N(0, 0.05) for low, N(0, 0.2) for high, plus a smooth term;
  4. gamma: log γ ~ N(0, 0.03) for low, N(0, 0.15) for high;
  5. additive noise: σ ~ U(0.01, 0.03) for low, U(0.02, 0.10) for high;
  6. skull-stripping;
  7. a z-score within the brain for each channel.

  Labels move with the shift.
- Random streams. Content (anatomy, spots, rate, lesion path), foci and nuisance use separate random streams
  derived from the sequence index. The ρ and nuisance settings therefore share anatomy, spots and rates
  (a paired design).
- Training sets are nested: the N = 128 set is the first 128 sequences of the N = 512 set, and so on. Seeds change
  initialization and sample order, not the data.
- Sequences are generated on CPU workers as they are needed and are never stored.

**Representations probed.**
- z_t: the encoder's token map of scan t, 16³ × d. Retention and nuisance probes read z_t: the brief's per-scan
  state, meaning what the encoder keeps.
- s_t: the temporal module's state after scans 0..t. It is used for the rate and history probes, and for retention
  as a secondary measure.
- ẑ_{t+1}: the predictor's output from s_t, the gap and the action. It is used for the decoded-anatomy and
  future-spot probes.

All probes use t = 2.

**Arm details.**
- Shared modules:
  - The encoder has two stride-2 stages to 16³ and then d channels.
  - The temporal module and predictor each use two depthwise-separable residual blocks with FiLM: the temporal
    module on the gap, the predictor on the gap and the action.
- Arm-specific modules are kept small, so all arms stay within 5% of each other in parameters (checked and
  logged):
  - the R decoder (two transposed-conv stages);
  - the S head (a 1×1 convolution with 13 outputs).
- J:
  - Loss: MSE to channel-layer-normed EMA target tokens.
  - EMA momentum runs from 0.996 to 1 on a cosine schedule.
- J-reg: the target is the online encoder's layer-normed tokens, with gradients. Loss: 25 · MSE + 25 · VICReg
  variance + 1 · VICReg covariance.
- R: voxel MSE of the decoded ẑ_{t+1} against scan t+1.
- R-mae: 50% of the 8 mm blocks of each scan are masked, and the loss is voxel MSE on the masked voxels inside the
  brain. It trains no temporal module, so only its retention and nuisance probes are reported.
- S: BCE at block level on ẑ_{t+1}, predicting the next scan's lesion fraction and the presence of each of the
  12 spot families inside the brain.
- Every arm predicts all three transitions (0→1, 1→2 and 2→3) in each step.

**Optimization.**
- AdamW with weight decay 0.05, batch 8 sequences, bf16 autocast, 5% warmup and then cosine decay.
- Steps(N) = round(2000 · √(N/128)): 2,000 steps at N = 128 up to 32,000 at N = 32,768. The schedule is the same for
  every arm.
- Learning rate:
  - The grid is {3e-4, 1e-3, 3e-3}, chosen per arm by that arm's own objective on 256 validation sequences.
  - Tuning uses one cell: N = 2,048, ρ = 0.75, low nuisance, seed 0. The chosen rate is then fixed for that arm.
  - If the pick lands on an edge, the grid is widened.

**Probes.** Probes are fitted on the 1,024 probe-train sequences and scored on the 2,048 test sequences.
- Logistic probes:
  - Features are standardized, the positive weighting is balanced, and they are fitted with full-batch Adam.
  - L2 is chosen from {1e-4, 1e-3, 1e-2} on a 20% holdout of the probe-train sequences.
  - Training blocks are all positive blocks, all candidate blocks and 256 random brain blocks per sequence. Test
    blocks are all brain blocks.
- Ridge probes: α ∈ {1e-2, 1, 1e2}, chosen the same way.
- Block metrics use the patient-uniform AUROC: the per-sequence AUROC, averaged over sequences.
- Decoded-anatomy endpoint:
  - Candidates are brain blocks with lesion fraction < 0.02 at t = 2 that lie within 12 voxels (24 mm) of the
    lesion.
  - A block is positive if its lesion fraction at t = 3 is ≥ 0.25.
  - Comparators: geometry (minus the distance to the lesion), the current-only representation (z_2), the history
    state (s_2) and the prediction (ẑ_3).
- Future-spot probe: ẑ_3 predicts each family's presence at t = 3. Its copy comparator uses the t = 2 presence
  as the score.
- Rate probe: ridge on pooled s_2, using the mean over brain tokens joined with the mean over tokens within
  8 voxels of the lesion. It is compared with the same pooling of z_2, and with s_2 recomputed after donating
  scans 0–1 from another test sequence (the behavioural shuffle check).
- Nuisance probe: ridge on z_2 pooled over the 8 octants, one probe for each of the 9 nuisance parameters at
  t = 2.
- During training, 8 checkpoints are probed on 256 probe-train and 512 test sequences. The final checkpoint uses
  the full sets.
- Per-sequence metric arrays are saved on the host, for the bootstrap.

**Diagnostics logged.**
- The effective rank of z, as the entropy rank of 4,096 sampled brain tokens.
- Loss against copying, for each arm in its own target space: the prediction error divided by the error of
  copying scan t.

**Order of work.**
1. Overlay check of the generator: 10 volumes rendered with their masks.
2. Smoke run: 2 steps per arm, then save, reload (outputs must be identical) and probe.
3. LR tuning on the pilot cell.
4. Main grid.

The realism variant is specified as a later amendment once the pilot works.

## Amendment 2 (2026-11-24): generator correction from the declared overlay check, before any training

The overlay check (10 rendered sequences) showed lesions and spots being placed inside the ventricles. There, CSF's
low FLAIR signal cancels the added intensity: the FLAIR block contrast of lesions was about 0 in 2 of 4 checked
sequences. The amplitude unit was also computed over all brain voxels, CSF included, while the brief defines it as
the SD of tissue intensity.

Corrections:
- Spots, lesion starts and random foci are placed in tissue only: inside the brain, at least 3 voxels from its
  edge, and outside the ventricles dilated by 2 voxels.
- Lesion masks exclude the ventricles.
- The amplitude unit is the SD of non-CSF tissue.
- Random fields with σ ≥ 3 voxels are drawn at quarter resolution and upsampled. This is for speed and changes no
  constant.

After the fix, the lesion block contrast is +0.4 to +1.6 z-units in both channels across 8 checked sequences. The
realised predictable share of new lesion volume is 0.24 for the 0.25 target and 0.76 for the 0.75 target
(20 sequences each). The smoke run passed for all five arms: 2 steps; save and reload, with probe representations
identical (max |difference| 0.0); and the full probe suite on 16/16 sequences.

## Amendment 3 (2026-11-25): GPU generator, declared before code

**Why.** The pilot showed the runs are bound by data generation, not by the GPU.
- Generating a batch of 8 sequences on 28 CPU cores takes 0.29 s. A training step on a ready batch takes
  0.09–0.15 s on the RTX 5090.
- The pilot trained at 0.30 s per step for both J and R.
- At that rate the declared grid would take about 15 days on `mosaic-gpu`.
- Storing the sequences is not an option: they need about 550 GB, and the host has 48 GB free.

The operator chose to port the generator to the GPU and run the grid on `mosaic-gpu`.

**What changes.**
- `gen4gpu.py` renders sequences in batches on the GPU:
  - random fields, rendering, the lesion masks, the shift (trilinear for the image, nearest for the labels), the
    blur, the bias field, the noise, the z-score and the block labels;
  - the block-minimum lesion distance is computed exactly, as a box distance from the lesion voxels.
- The small random draws stay per sequence in numpy, with the same three-stream design (content, foci and
  nuisance):
  - anatomy axes, spot positions and amplitudes, the rate, direction, gaps, actions, foci counts and nuisance
    parameters;
  - each sequence still depends only on (split, index, ρ, nuisance), never on which batch it falls in.
- Voxel noise fields come from a counter-based hash (splitmix64) keyed by a per-sequence seed.
- Foci are placed by rejection sampling from tissue voxels, using the analytic distance to the previous lesion
  (capsule ∪ balls) within 3–12 voxels. The CPU version used the voxel distance transform; the two differ by under
  1 voxel except where the ventricles cut the lesion.

All constants from amendments 1 and 2 are unchanged.

**Consequence.** The GPU generator draws different sample realisations from the same distributions. The pilot run
already made with the CPU generator (J at lr 1e-3) is therefore set aside, and all 15 tuning runs are rerun with
the GPU generator. The CPU generator stays in the repository as the reference.

**Validation before use.** The generator is used only if every check below passes:
1. **Same distributions.** On 64 validation sequences per generator, at each ρ and nuisance level, these
   statistics agree within 10% of the CPU value or within 2 SE, whichever is wider:
   - lesion blocks per visit;
   - FLAIR and T2 lesion block contrast;
   - the realised predictable share of new volume;
   - the number of candidate and positive blocks for the new-lesion endpoint;
   - the geometry baseline's AUROC;
   - spot-block counts per family;
   - the 1st, 50th and 99th intensity percentiles inside the brain.
2. **Overlay check.** The 10-volume overlay is repeated and inspected.
3. **Determinism.** A sequence comes out identical when generated alone and inside a batch (max |difference| ≤ 1e-4).
4. **Speed.** A batch of 8 is generated in under 0.05 s.
5. **Smoke run** for all five arms, as before.

## Amendment 4 (2026-11-25): outcome of the amendment-3 validation, before any training with the GPU generator

**Distributions (declared check 1).** 86 of 88 comparisons passed (`gen4gpu_validation_a3.json`). The two failures
were the median brain intensity at low nuisance:
- ρ 0.25: GPU +0.034 against CPU −0.000, tolerance 0.024;
- ρ 0.75: GPU +0.036 against CPU +0.002, tolerance 0.025.

Every lesion, endpoint, spot and tail statistic passed in all four settings.

**Diagnosis.**
- By design, the four settings share the same 64 anatomies, so the repeated shift is a single sample, not four.
- The two pipelines were compared stage by stage on identical inputs. The shift, the label mask and the blur agreed
  to 1e-5.
- On 64 independent anatomies, the anatomy-stage medians agreed.
- With every nuisance component switched off, the difference was already present in the same 64 sequences
  (−0.015 against +0.019, about 1.5 SE).
- On 256 fresh validation sequences (indices 1000–1255) it vanished:

  | Condition | Median, CPU | Median, GPU | 1st percentile, CPU | 1st percentile, GPU |
  |---|---|---|---|---|
  | Low nuisance | 0.0240 | 0.0242 | −2.97 | −2.94 |
  | No nuisance | 0.0076 | 0.0120 | −1.93 | −1.89 |

**Decision.** The failure is attributed to sampling in the shared-anatomy validation set, and the generator is
accepted. The declared 64-sequence check is not re-run.

**Other declared checks.**
- **Overlay (check 2):** 10 sequences rendered and inspected. The labels sit on the intensity changes, and the
  lesions grow along their paths.
- **Determinism (check 3):** a sequence generated alone and inside a batch differs by at most 1e-5, and its labels
  are identical.
- **Speed (check 4):** 22–27 ms per batch of 8 on the RTX 5090, against the 50 ms limit. GPU kernel time is 17 ms.
- **Smoke run (check 5):** follows the trainer integration.

**Implementation changes made during profiling,** all before the distribution validation:
- Noise uses torch's Philox generator, reseeded per sequence and field, instead of a splitmix64 hash.
- Spots are rendered as separable Gaussians.
- Foci are evaluated in one broadcast.
- Per-sequence draws are vectorized, so spot slots are redrawn every visit and kept with probability τ.
- The block-minimum lesion distance is an exact separable distance transform on the GPU, matching scipy's to
  1e-3 on random masks.

## Amendment 5 (2026-11-25): performance work at every layer, before LR tuning

The operator asked for the pipeline to be profiled and optimized at every layer before launch. Every change below
leaves the declared science unchanged: the same arms, losses, schedule, probes and grid. Each was checked for
equivalence.

**Generator (`gen4gpu.py`): sync-free.**
- *Problem.* The amendment-3 version copied masks to the host to place spots and foci. Inside the training loop,
  that copy waited for all queued training work, so generation cost about 96 ms per step there, against 25 ms
  standalone.
- *Fix.* Every random number is now drawn in numpy up front, without reference to the masks:
  - voxel-choice uniforms, jitter and amplitudes;
  - the per-visit spot keep draws;
  - focus counts and NCAND = 2,048 candidate uniforms per focus;
  - nuisance parameters.

  Each uniform picks a voxel on the GPU, as a cumsum of the mask plus `searchsorted`. Focus rejection, the lesion
  path, the direction flip and the spot labels (a scatter) all run on the GPU. Host arrays go through pinned memory
  with non-blocking copies.
- *Checks:*
  - `torch.cuda.set_sync_debug_mode("error")` raises nothing inside `make_batch`.
  - Determinism: a sequence generated alone and in a batch differs by at most 1e-5, with identical labels.
  - Speed: 19–22 ms per batch of 8.
  - Overlay re-inspected.
- *Re-validation (amendment-3 check 1).*
  - The declared n = 64 check passed 85 of 88 comparisons (`gen4gpu_validation_a5.json`):
    - the two low-nuisance median failures are the same shared-anatomy sample diagnosed in amendment 4 (the
      anatomy draws are unchanged);
    - the geometry AUROC at ρ 0.75 / high nuisance failed: GPU 0.925 against CPU 0.830, tolerance 0.083. The
      amendment-4 GPU version, with the same anatomies, gave 0.877.
  - A fresh diagnostic of n = 256 per setting (indices 1000–1255, `gen4gpu_validation_a5_diag256.json`) passed all
    88. Small consistent leans remain, all within tolerance:
    - the GPU predictable share is 0.233 against 0.220 at target 0.25, and 0.750 against 0.718 at target 0.75;
    - positive blocks are 3–14% fewer;
    - the geometry AUROC is about 0.04 lower at ρ 0.25 and 0.01–0.04 higher at ρ 0.75.

    These match the focus-placement difference noted in amendment 3. Every arm sees the same generator, so arm
    comparisons are unaffected. The generator is accepted, and its realised ρ is reported with the results.

**Training step (`train4.py`, `model4.py`):**
- The shared modules are compiled in place with `nn.Module.compile()`, so state_dict keys are unchanged; dynamic
  shapes are off.
- AdamW is fused, and the EMA update is a foreach update.
- Loss logs stay on the GPU. Scalars are averaged over 100 steps and read back once, and the non-finite check runs
  every 100 steps (previously every step).
- Generation runs on a side CUDA stream in a prefetch thread.
- Rejected after measurement:
  - channels-last 3D (1.7× slower);
  - max-autotune (no faster, and 7 minutes to compile);
  - CUDA graphs (no gain);
  - two concurrent runs (98 ms per step effective against 96 solo: the GPU is saturated).
- *Equivalence.* Compiled bf16 representations differ from float32 by a relative 0.0074, against 0.0084 for eager
  bf16, so the difference is bf16 rounding. The smoke reload criterion is now exact state_dict equality (passed for
  all five arms). The compiled-versus-eager representation difference is logged, not required to be 0.
- *Throughput per step with data on the RTX 5090:*

  | Arm | Pilot (CPU generator) | Now |
  |---|---|---|
  | J | 0.30 s | 0.101 s |
  | R | 0.30 s | 0.091 s |
  | S | — | 0.079 s |
  | J-reg | — | 0.084 s |
  | R-mae | — | 0.074 s |
  | J, d = 64 | — | 0.069 s |
  | J, d = 1024 | — | 0.253 s |
  | R, d = 64 | — | 0.065 s |
  | R, d = 1024 | — | 0.222 s |

**Probes (`probe4.py`):**
- The 36 spot-family logistic probes are fitted jointly, as one weight tensor per feature matrix covering
  targets × L2 values. The loss separates per (L2, target) and Adam is element-wise, so this equals separate fits.
- Block selection is batched (`topk` over random scores).
- The per-sequence AUROC is tie-corrected through midranks (`searchsorted`). It replaces both earlier AUROC
  functions.
- Features stay on the GPU, and probe batches hold 16 sequences.
- *Equivalence.* On the pilot J checkpoint the old and new suites agreed on all 77 metrics within 0.0055. The
  geometry baseline was identical, and the differences come from the random background-block draw.
- Time: about 6 s per intermediate checkpoint (pilot: 62 s) and about 23 s per final probe (pilot: 145 s).

**Runtime estimate for the declared grid** (RTX 5090, one run at a time): about 119 GPU-hours, about 5 days.

| Part | GPU-hours |
|---|---|
| LR tuning | 3.5 |
| Core | 63.5 |
| Variants | 18 |
| Capacity sweep | 34.5 |

## Amendment 6 (2026-11-25): grid execution order and open details, declared before the grid starts

**Learning rate per arm.** Each arm's rate is the one with the lowest validation loss (its own objective, 256
validation sequences) on the tuning cell (N = 2,048, ρ 0.75, low nuisance, seed 0). The grid is {3e-4, 1e-3, 3e-3}.

If the pick lands on an edge, the grid is widened by one half-decade on that side (1e-4 or 1e-2) and the pick is
redone. This repeats until the pick is interior, with at most two widenings per side. A pick still on an edge after
that is used and flagged.

The tuning run at the chosen rate is itself the core-grid cell (N 2,048, ρ 0.75, low, seed 0) and is reused, not
rerun.

**Details the brief left open:**
- Variants (J-reg, R-mae): N ∈ {512, 2,048, 8,192}, both ρ, both nuisance levels, 3 seeds (72 runs). Each variant
  uses its own tuned rate.
- Capacity sweep:
  - d ∈ {64, 1,024} for J and R;
  - all five N, 3 seeds, at ρ 0.75 / low nuisance (the tuning cell's setting);
  - each arm's d = 256 rate, which is not re-tuned per d (60 runs).

**Execution order (operator request; it changes no comparison):**
1. Core grid: seed 0 for all ρ × nuisance × N × {J, R, S}, then seed 1, then seed 2. Within a seed: ρ, then
   nuisance, then N ascending, then arm.
2. Variants, in the same seed-major order.
3. Capacity sweep, last.

**Execution mechanics.**
- One run at a time.
- A finished run (its result JSON exists) is skipped, so the queue can resume after a stop.
- A `STOP` file in the grid directory makes the driver finish the current run and exit, so the operator can take
  the GPU.
- A failed run is logged and the queue continues. Failures are listed with the results, never silently dropped.

## Amendment 7 (2026-12-01): corrections from the pre-grid code review, before the grid starts

A code review of the Retry 4 scripts (2026-12-01) found defects that would have invalidated parts of the grid. Each was
checked against the code, and where possible against the tuning checkpoints, before it was fixed. No grid run had
started. The LR-tuning runs made before this amendment (`tune_gpu/`) are void: the J-reg loss, the temporal module,
the generator and the probes all change. Tuning is redone in `tune_a7/` and the grid writes to `grid_a7/`.
Hypotheses, arms, grid and thresholds are unchanged.

**1. J-reg could satisfy its loss without signal (`model4.py`).**
- *Defect.* The invariance term compared channel-layer-normed tokens, cln(z), while the VICReg variance and covariance
  terms were computed on raw z. An encoder output z = C + u with a large per-channel constant C keeps the variance
  term satisfied through u, while cln(z) ≈ C/|C| becomes nearly the same for every token, which makes the
  invariance term trivial. The variance and covariance terms also sampled all tokens, and 78% of tokens are
  background.
- *Measured on the J-reg tuning checkpoint (lr 1e-3).* 85% of the energy of cln(z) on brain tokens was one constant
  direction. The invariance loss was 0.0005, and prediction error was 22× the error of copying the current scan's
  tokens.
- *Fix.* Variance and covariance are computed on cln(z), the tensor the invariance term uses, over brain tokens only.
  Tokens are sampled by `torch.multinomial` on the brain mask, so there is no host sync. Weights (25, 25, 1) are
  unchanged.
- *Check.* An 800-step run at lr 1e-3 (N 2,048) reaches an invariance loss of 0.22 and prediction error 0.18× copy.
  The brain-token effective rank of z is 61 of 256.

**2. The LR pick could reward collapse (`run_grid4.py`).** For J and J-reg, a rate is eligible only if the final
checkpoint's brain-token effective rank of z is at least 5% of d. That is the brief's collapse threshold. Among
eligible rates the rule is unchanged: lowest validation loss, with edge widening as in amendment 6. If every rate
fails or collapses, the driver stops and reports it rather than picking one. R, S and R-mae are not filtered: their
z rank is not what their loss shapes, and R's z rank was 3–5 on all tokens in the old tuning runs.

**3. Ridge probes were under-regularized (`probe4.py`).** With octant-pooled z (p = 2,048, or 8,192 at d = 1,024)
and about 820 training sequences, α ≤ 100 overfits: on pure-noise features the declared grid gives a holdout R² of
−0.76 (laptop reproduction). The grid is widened to α ∈ {1e-2, 1, 1e2, 1e3, 1e4, 1e5, 1e6}, still chosen on the 20%
holdout. When p > n the probe is solved in dual form, which gives the same solution. On pure noise the fitted probe
now picks α = 1e5 and scores a test R² of 0.002.

**4. Random-number race between the training prefetch and the probes (`gen4gpu.py`).** At checkpoints 1–7 the
prefetch thread and the probe loaders drew voxel noise from one shared CUDA generator, reseeding it concurrently.
The generator is now per thread. Two threads generating at once now give output identical (max |Δx| = 0) to serial
generation.

**5. Focus placement chained within an interval (`gen4gpu.py`).** A focus was kept 3–12 voxels from every earlier
focus slot, including slots of the same interval. The CPU reference measures distance only to the previous visit's
lesion, so only foci from earlier intervals count. Fixed to match. The generator is re-validated below.

**6. The temporal module did not see actions.** The front moves by r · gap · (0.5 if the action is on), but the
state s_k was conditioned on gaps only. So the growth rate was not identifiable from s_2 whenever the actions were
unknown to it. The temporal FiLM now takes (gap, action) of each interval, as the predictor already did. The
history-shuffle check donates the actions along with scans 0–1 and their gap.

**7. A rigid shift between visits counted as new lesion.** The t = 3 label was the lesion in visit 3's own shifted
frame, while candidates and the representation are in visit 2's frame. One voxel of shift moves a face of 16 voxels
across a 4³ block, which is exactly the 0.25 positive threshold. The generator now also emits `lesion_next`: visit
k+1's patient-space lesion placed with visit k's shift. The new-lesion positive is `lesion_next[t=2] ≥ 0.25`.
At high nuisance (64 test sequences, ρ 0.75), positives fall from 150 to 92. The CPU reference and the validation
script use the same definition.

**8. Smaller fixes.**
- `eff_rank_z` uses brain tokens only, as amendment 1 specified.
- Probe features are cached in bfloat16, not float16. The activations are bf16, so this is lossless, and values
  above 65,504 can no longer overflow to inf.
- `run_grid4.py`:
  - A run that stopped on a non-finite loss, or that has a non-finite validation loss, is a failure. It is logged in
    `failures.txt` and never counted as a result. Previously its JSON made it look finished.
  - `lr_picks.json` is written once and reused on every relaunch.
  - The declared tuning runs are run by the driver itself.

**Generator re-validation (the amendment-3 check, with the new positive definition).**
- *Declared check, n = 64 (`gen4gpu_validation_a7.json`).* 85 of 88 comparisons pass, the same pattern as
  amendment 5:
  - the two low-nuisance intensity-median failures are the shared-anatomy sample diagnosed in amendment 4;
  - the geometry AUROC at ρ 0.75 / high nuisance fails: GPU 0.891 against CPU 0.791, tolerance 0.084.
- *Diagnostic, n = 256 on fresh indices 1000–1255 (`gen4gpu_validation_a7_diag256.json`).* All 88 pass.
  - At ρ 0.25 / low nuisance, the GPU-minus-CPU geometry AUROC gap narrows from −0.039 (amendment 5) to −0.024. The
    chaining fix accounts for part of the earlier gap, not all of it.
  - With shift-free positives, the high-nuisance CPU geometry AUROC falls from 0.665 to 0.598 at ρ 0.25 and from
    0.824 to 0.752 at ρ 0.75. Positives per sequence fall from 9.5 to 8.2 and from 2.4 to 1.7: shift had been
    creating easy positives next to the lesion.
  - The realised predictable share is 0.233 and 0.750.
- The generator is accepted on the same grounds as in amendment 5.

**Smoke after the fixes.** All five arms ran 2 steps, saved and reloaded with identical state_dicts, and completed the
probe suite.

## Closure (2026-12-01): closed without a grid run

**Operator decision, December 1, 2026.** Retry 4 is closed before its grid started. The study and the ICWM 2027 paper
are bounded to the work before this synthetic experiment: the retry audit, Retries 1–3, and Retry 3's synthetic
positive controls (amendments 9–16), which the paper's protocol uses.

**What exists.**
- The design (this brief), amendments 1–7 and the code in `scripts/experiments/retry4/`, including the amendment-7
  fixes.
- Generator validation files (`gen4gpu_validation_*.json`) and smoke runs.
- No result.
  - The only training runs were the LR-tuning runs in `tune_gpu/`. Amendment 7 voided them, and none was replaced.
  - No hypothesis (H1–H3) was tested, so this brief supports no claim, positive or negative, about JEPA versus
    reconstruction.

**One unverified observation, kept for the record.** In the void tuning runs, J's prediction error was 12–16× the
error of copying the current scan's target tokens. That suggests the predictor had not learned even to copy. The
runs predate the amendment-7 fixes, and the observation was never checked.

**Host artifacts.** On December 1 the operator had these deleted from `~/experiments/world-model-icwm/retry4/` on
`mosaic-gpu`, to free disk:
- the void tuning runs (`tune_gpu/`, `tune/`);
- the smoke and throughput outputs (`smoke/`, `smoke_gpu/`, `thru/`);
- the amendment-7 checks (`a7_checks/`; their validation JSONs are kept in this directory);
- `grid/`, including its `STOP` file.

Only the launch scripts, job lists, queue logs and the amendment-3/5 validation JSONs (64 KB) remain. No unit or
process is running.
