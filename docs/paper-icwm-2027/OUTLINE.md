# ICWM 2027 paper outline (draft, November 22, 2026)

Venue facts (icwm.cc, read November 22): deadline December 22, 2026 AoE; 9 pages main text including figures and tables, with references and appendices extra; no required template; single-blind, open OpenReview; submission area 7, "benchmarks, datasets and evaluation". World modeling must be the central contribution. Reviewers need not read the appendices, so the main text must be self-contained. Public reviewing means only aggregate results appear (no per-patient values).

## Working title

When does a world model of the brain beat the current scan? Positive controls, noise ceilings and failure modes for longitudinal glioma MRI

## One-sentence claim

On longitudinal glioma MRI at public-cohort scale, the world models we built never learned dynamics that generalize.
- **JEPA and pixel arms:** they failed their positive controls through identifiable failure modes and were never run on real pairs.
- **A supervised probabilistic predictor:** it learns a planted spatial rule only with about 5× more pairs than the cohort has, although a readout that encodes the rule learns it from about 170.
- **On real data:** nothing beats a readout of the current scan. An endpoint "ladder" bounds what any model could gain.

## Contributions

1. **An evaluation protocol for medical world models:**
   - an endpoint defined by information cutoff;
   - patient-level folds;
   - matched persistence and current-state baselines;
   - detection limits stated for each contrast;
   - label-noise ceilings from two-segmenter disagreement;
   - synthetic positive controls that gate any real-data claim.
2. **An audit of the failures that make earlier negative and positive results unreliable:** masks misplaced by a median 10 mm, crops misaligned between visits, cohorts too small to detect their target effects, and broken baselines.
3. **A catalogue of world-model failure modes on sparse-change data, each found by a positive control:**
   - EMA target collapse;
   - variance-regularizer distortion;
   - all-token copy equilibrium;
   - a degenerate copy-contrastive loss;
   - memorization without generalization;
   - probabilistic heads failing to locate a deterministic synthetic rule at n ≈ 230.
4. **Real-data results on MU-Glioma-Post:**
   - The ladder is geometry 0.810, current scan 0.823, true next-scan tokens 0.883 and label ceiling about 0.90.
   - The current scan adds a small, reliable signal beyond geometry.
   - History adds at most +0.007, and only where a previous visit exists.
   - The supervised probabilistic predictor adds nothing. Its positive control failed at this scale, so that null is not evidence against dynamics in the images.
   - The JEPA and pixel arms were never scored on real data.
   - **Four-cohort pooling (amendments 17–18b).**
     - Training on MU + LUMIERE + UCSF + SAILOR (903 extra pairs) gives the first learned gain over the linear current-scan readout: +0.009 [+0.003, +0.015], below the +0.02 useful gain.
     - An attribution arm shows the gain comes from a nonlinear readout of the *current* scan. The same network without history or treatment recovers it (PW − PC +0.002 [−0.003, +0.007]).
     - Adding UCSF and SAILOR to MU + LUMIERE changed nothing (−0.002).
     - At public-cohort scale, then, more off-cohort data does not buy dynamics.
   - **Treatment and pace (amendments 19–20).**
     - Treatment inputs never help: on the block endpoint, the linear readout gets worse (−0.009); on the pair endpoint, current state gets worse (−0.031).
     - On a pair-level endpoint (does new abnormality appear in clean tissue?), the patient's previous growth rate beats both current state and shuffled history: +0.034 [+0.004, +0.065], below the +0.05 bar.
     - History carries pace on MU. The block endpoint cancels pace by design, and the block world models do not transfer it to the pair level.
     - **It does not replicate (amendment 22).** Refitted within LUMIERE (+0.009, detection limit 0.035) and SAILOR (−0.012, 0.032), and transferred from MU (LUMIERE +0.039 with an interval touching zero; SAILOR −0.018), it fails. So it is a single-cohort finding.
     - **Cavity (amendment 21).** The resection-cavity footprint adds +0.004 [+0.001, +0.008] to the block readout and beats shuffled cavities. It is the only treatment-derived input that helped, far below the bar.
     - The best pair-level arm (0.65) sits far below the noise ceiling (0.94).
5. **Sample complexity versus inductive bias (amendments 14b and 15).**
   - A generic network fails the control at 232 training pairs and passes at 1,160 and 2,320 (+0.11 over the linear readout).
   - A readout that encodes the rule learns it from about 170 pairs.
   - The bottleneck is therefore the learner's inductive bias as much as the data. This is a property of the learners, not a bound on real dynamics.
   - **Not comparable to real data:** synthetic pairs carry about 3 positive blocks each and real pairs about 78. The expanded set also shows each scan with ten different outcomes, which a pooled real cohort cannot.

## Sections (page budget)

1. **Introduction (1 p).** Medical world models promise patient-state simulation under treatment. Longitudinal MRI is the natural test bed. The claim and contributions.
2. **Setting and protocol (1.5 p).** Data: LUMIERE for the audit and its noise ceiling; MU-Glioma-Post for development, with the reserved cohort untouched. Then the endpoint, the baselines (G, C, persistence), the metric, detection limits, noise ceilings and positive controls.
3. **Audit: what made earlier results unreliable (1 p).** A table of defects, each with its measured size.
4. **Does history or treatment predict how much the tumor changes? (0.75 p).** Retries 1–2 nulls, with detection limits and the regression-to-the-mean explanation.
5. **World models on a positive control (2 p).** Control design (cue, transport, action gating, dose). Failure-mode table with diagnostics. A figure of target-block distance relative to copying, on training versus unseen pairs. The learning curve.
6. **Real data: the endpoint ladder (1.5 p).** The ladder figure, history and treatment contrasts, and the probabilistic world-model null.
7. **Discussion and limitations (1 p).**
   - Why point prediction collapses to copying.
   - What sample size would be needed.
   - Proxies: automated or reviewed masks, segmenter disagreement.
   - Single-cohort scope; the reserved cohort was not opened because nothing passed.
   - What a positive result would require.
8. **Appendix.** Amendments log, cohort counts, hyperparameters, all contrasts with intervals.

## Figures and tables (all generated from committed JSON aggregates)

- Fig. 1: endpoint ladder, with AUROC and 95% CIs for G, C, CH, CHT, PW, Oracle and the label ceiling (MU), plus LUMIERE's ceiling.
- Fig. 2: positive-control results, arm minus G with CIs, across control rounds.
- Fig. 3: J2 target-block distance ratio, training versus unseen pairs; synthetic learning curve.
- Table 1: audit defects and measured sizes.
- Table 2: failure modes, with the symptom, the diagnostic and the fix attempted.
- Table 3: Retries 1–2 contrasts with detection limits.

## Open framing questions for the operator

- Title and framing: evaluation and negative-results paper (area 7), as above. Is that the right fit?
- Author list and affiliations (single-blind).
- Whether to include LUMIERE audit numbers from the closed study (yes, as the motivation).
