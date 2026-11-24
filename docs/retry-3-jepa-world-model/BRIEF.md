# Retry 3 (Stage B): a treatment-conditioned JEPA world model for where glioma changes

**Status: approved by the operator on November 21, 2026.** Follows `info/research_guardrails.md`. The approach was agreed with the operator after Retry 2.

**Implementation amendments, recorded before any training or scoring.** These change engineering, not the question, endpoint, arms or decision rule:
1. **Token stage.** The predicted latent is the encoder's stage-4 tokens (stride 16, 16 mm), not stage-5 tokens (stride 32, 32 mm). At 32 mm a token is four times the 8 mm endpoint block; stage 4 is the coarsest scale that can resolve it. Stages 0–3 stay frozen, and their outputs are cached once per visit. Stage 4 is trainable; stage 5 is unused.
2. **Fixed input box.** Inputs are cropped to a 160×192×160 mm box centred on the brain, at 1 mm, in each cohort's own space.
3. **No skip connections in X.** X's decoder predicts the next scan at 4 mm with no skip connections from the current scan, so X sees the same information path as J.
4. **LUMIERE exclusions.** Same-week pairs (zero nominal interval, often surgery-spanning) and visits missing any of the four sequences are excluded.
5. **Frozen JEPA target (after the positive control's first run, before any real-data training or scoring).**
   - **What happened.** In the positive control, the JEPA arm with an EMA target (momentum 0.996, variance weight 0.1) collapsed: effective rank fell from 74 at step 500 to 8.7 at step 4,500, and the guard stopped the run.
   - **The fix.** The JEPA target is now the frozen pretrained stage-4 encoder (momentum 1.0), and the variance-term weight is 1.0. The online stage 4 and the predictor still train, so J remains a latent-prediction world model with a stationary target space.
   - **Threshold unaffected.** The real-data threshold (AUROC +0.02) had been frozen earlier from G alone. The noise proxy's MDE was negligible (0.0005), so the pre-declared 0.02 floor applies.
6. **8 mm tokens and a corrected control rule (operator decision after the first control failed; before any real-data training or scoring).**
   - **What failed.** The first positive control (16 mm stage-4 tokens) failed: G 0.761, J 0.803, X 0.808 AUROC on 26 held-out patients. G's pre-declared bound (≤ 0.6) was unattainable, because spots placed 8–16 mm out inside a 0–24 mm candidate band let distance alone locate them. J and X gained only about 0.04–0.05 over G, so the 16 mm tokens were nearly blind to the 6–10 mm cue.
   - **New design.** Both arms now predict the next scan's frozen stage-3 tokens (256 channels, 20×24×20, 8 mm), which align one-to-one with the endpoint blocks. No encoder stage is trained.
   - **Predictor.** U-shaped: full-resolution 3D convolutions plus a transformer on a 2× downsampled grid, FiLM-conditioned throughout.
   - **X's decoder** maps the predicted 8 mm tokens to the next scan at 4 mm with no skip connections.
   - **C** uses the frozen current-scan stage-3 tokens at the block.
   - **Corrected control rule.** J and X must each exceed G by at least 0.10 patient-uniform AUROC on the held-out synthetic fold, with the patient-bootstrap 95% interval of the difference above zero. If this fails, Stage B stops.
7. **Normalized-space variance term, collapse check and readout (after the first 8 mm control run; before any real-data training or scoring).**
   - **What happened.** The 8 mm J run stopped at step 500 with effective rank 1.6 on raw predictions, while its loss against the frozen target was already low (0.003).
   - **Cause.** Raw stage-3 features are tiny, but the variance hinge pushes each channel's SD toward 1. The model satisfied it by inflating one shared direction, which layer normalization in the loss removes but which dominates a raw SVD.
   - **The fix.**
     - The variance term and the collapse check now operate on layer-normalized predictions, the space the JEPA loss compares.
     - Both arms' readouts use layer-normalized predicted tokens, and C uses layer-normalized current tokens.
   - **Unchanged:** the control rule, endpoint, threshold and arms.
8. **Trainable encoder (operator decision after the 8 mm control failed; before any real-data training or scoring).**
   - **Why.** The control showed that frozen OpenMind features barely register the planted cue: C gained as much as J and X.
   - **Online encoder.** The stem and stages 0–3 are now fine-tuned end to end from the cached full-resolution input (4 × 160 × 192 × 160 at 1 mm), at learning rate 2e-5 (predictor 3e-4), with gradient checkpointing and an effective batch of 8.
   - **J's target stays frozen:** the original encoder's next-scan stage-3 tokens. The online encoder can learn to see the cue while the target space cannot drift.
   - **X's target is unchanged:** the next scan's 4 mm image.
   - **Baselines.** C stays the frozen original encoder, as declared. The fine-tuned encoder's current-scan tokens (C_ft) are reported as a secondary, to separate "sees the cue" from "predicts change".
   - **Unchanged:** the control rule (J and X each ≥ G + 0.10, CI > 0), endpoint, threshold and arms.
9. **Dose-series positive control (operator decision after the ceiling/floor diagnostics; before any real-data training or scoring).**
   - **Why.** The diagnostics ([CONTROL.md](CONTROL.md)) showed the +0.5 SD cue is nearly invisible to any method (raw pixels +0.027), while the bar is reachable (oracle +0.18). The single-dose control could not tell a working pipeline from a blind one.
   - **Amendment 8 is on hold.** Encoder fine-tuning is not run unless the pipeline fails at doses where the cue is clearly visible.
   - **Doses.** Cues of +0.5, +1.0 and +2.0 SD in T2 and FLAIR of the current scan, Gaussian profile, 6–10 mm diameter. The synthetic next scan always shows the spot at +2.5 SD and labels it lesion.
   - **Placement.** The spot centre is drawn uniformly from all brain voxels outside the lesion, 1–24 mm from it, rather than at the first point of a ray.
   - **Model.** The amendment 7 configuration: frozen encoder, 8 mm stage-3 tokens.
   - **Fresh fold.** Synthetic fold 0 judged every earlier variant and is now a tuning set. The decision is scored on held-out synthetic fold 1, never used in a control evaluation. J and X train on the other folds, separately per dose.
   - **Arms reported at every dose.** G, the pixel floor (raw T2/FLAIR block mean and max), C (PCA-16), Probe (all 256 channels), J, X and the oracle (true next-scan tokens).
   - **Pass rule.** The reference dose is the lowest dose where the pixel floor beats G by at least +0.10 with its 95% interval above zero, or +2.0 SD if none does. At that dose, J and X must each recover at least half the oracle's gain over G, (arm − G) ≥ 0.5 × (oracle − G), with the arm − G interval above zero. If this fails, Stage B stops.
   - **Before any real-data run,** two fixes from the advice pass are applied:
     - align current and next blocks using each visit's crop offset;
     - cross-fit predicted tokens so readout features are out-of-sample for both training and held-out pairs.
10. **No variance term for J (operator decision after the dose series; before any real-data training or scoring).**
   - **Why.** The dose-series diagnostic showed that J's variance term distorted its predictions: on unchanged blocks they were about 17× further from the true next-scan tokens than copying the current scan. With a frozen target the term has no purpose, so J's variance weight is set to 0. X is unchanged.
   - **Rerun.** J and X are retrained at all three doses on fresh held-out synthetic fold 2, which no earlier control evaluation used.
   - **Rule.** Identical to amendment 9.
   - **Reported check (not part of the rule).** On fold 2, J's predicted tokens should be closer to the true next-scan tokens than copying the current scan is on planted blocks, and no further on other blocks.
11. **Copy-contrastive objective for both arms (operator decision after the fold-2 rerun; before any real-data training or scoring).**
   - **Why.** Fold 2 showed that J converged to copying the current scan: the planted change is about 2 of 9,600 tokens, so an all-token regression loss rewards persistence. X's pixel latent lost part of the visible cue.
   - **Objective (both arms).** An InfoNCE loss over candidate targets.
     - **Positive:** the true next scan.
     - **Negatives:** (a) a copy of the pair's own current scan, and (b) the other pairs' next scans in the batch.
     - **J** uses summed squared distance between layer-normalized predicted and candidate stage-3 tokens.
     - **X** uses summed L1 distance between its predicted 4 mm image and candidate images inside the brain.
   - **Why it works.** Regions that do not change contribute equally to the positive and copy distances and cancel in their logit difference, so the gradient concentrates on the changing region.
   - **Temperature.** Set per batch to the detached mean gap between each pair's copy distance and positive distance (floored at 1e-6), so the positive-versus-copy contrast stays informative.
   - **Anchor.** A regression term with weight 0.1 keeps predictions in the target space: J smooth-L1 to the next tokens, X L1 to the next image.
   - **Rerun.** J and X are retrained at all three doses on fresh held-out synthetic fold 3, which no earlier control evaluation used.
   - **Rule.** Identical to amendment 9.
   - **Reported check.** J's planted-block distance to the true next tokens versus copying, with any improvement reported, alongside other-block distances.
12. **Control v2, change-weighted delta objective and bug fixes (operator decision on November 22 after an independent advice pass and its verification; before any real-data world-model training).** This is the last objective. A miss stops all objective work.
   - **Why the old control could not test dynamics.** The label sat in the same block as the current-scan cue, so current tokens alone (C) cleared every bar.
   - **Why J failed.** J learned nothing beyond copying: on held-out pairs its loss equalled copying's to five decimals. Its apparent extra error on unchanged blocks was an artifact of different layer-norm conventions.
   - **Fixes.**
     - **One normalization.** A single layer-norm convention, variance-epsilon as in `F.layer_norm`, everywhere: training, readouts and diagnostics.
     - **Cross-fitting.** Readout-training tokens come from models that did not train on those pairs: for each training fold g, a model with folds {h, g} held out.
     - **Coded rule.** The pass rule below is implemented in code.
     - **Real data only.** A common crop box per patient across visits, and re-encoding.
   - **Control v2 (new synthetic generator, MU current scans).**
     - **Action variant (primary).** A cue of +2 SD (secondary +1 SD), 6–10 mm, in T2 and FLAIR. A synthetic binary action (p = 0.5, given to J through the "new treatment" slot with actions known) decides the next scan. If it is 1, a lesion appears 16 mm radially outward from the cue, away from the current lesion, and the cue persists. If it is 0, the cue fades and nothing appears.
     - **No-action variant (secondary; mirrors LUMIERE).** The lesion always appears 16 mm outward, and J gets no action.
   - **Objective (J2: frozen-target latent prediction, JEPA-style).** With c = LN(current tokens), n = LN(next tokens) and Δ = n − c, the predictor outputs Δ̂ directly from a zero-initialized head, and the prediction is P = c + Δ̂. The loss is ½·mean_t‖Δ̂_t − Δ_t‖²/256 + ½·Σ_t w_t‖Δ̂_t − Δ_t‖²/256, with detached weights w_t = ‖Δ_t‖² / (Σ_s‖Δ_s‖² + 1e-8). It is a convex quadratic with a unique minimizer and no term linear in P, and half its mass is on changed tokens.
   - **X** keeps its pixel objective (amendment 10). It is reported but no longer gates; if it fails, H5 is reported as not testable.
   - **Arms.**
     - G: geometry.
     - C: current tokens.
     - C+A: current tokens plus the action (no-action variant: plus interval).
     - Probe: all channels.
     - J2.
     - JA: J2 with shuffled actions.
     - X.
     - Oracle: true next-scan tokens.
   - **Preflight (synthetic folds 0–3 only).** J2 is trained with fold 4 held out. On its own training pairs, J2's distance to the true next-scan tokens at target blocks must be at most 0.5× copying's; otherwise fold 4 is not opened.
   - **Pass rule (fold 4, one run, action variant at +2 SD).** All of the following:
     - J2 − (C+A) ≥ +0.10, with the patient-bootstrap 95% interval above zero;
     - J2 − G ≥ 0.5 × (Oracle − G);
     - the J2 − JA interval above zero;
     - on held-out pairs, J2's target-block distance to the next tokens at most 0.75× copying's, and other blocks at most 1.25×.
   - **Secondary reports, not gates:** the no-action variant (J2 vs C plus interval), +1 SD, and X.
   - **Addendum (before any v2 data was generated).** The appearing lesion is 12–16 mm in diameter rather than the cue's 6–10 mm. A smoke test showed only 1–2 target blocks per action-on pair, which would leave about 30–50 positives per fold.
13. **Exploratory probabilistic world model on real MU data (operator decision on November 22, after amendment 12's stop rule fired; recorded before any training or scoring).** Every result under this amendment is labelled exploratory: it is not a rescue of the control, and it cannot open the reserved cohort.
   - **Why.** Amendment 12 showed J2 memorizes training pairs but on unseen patients is no closer to the next scan than copying. The diagnosis is that a point-prediction loss on sparse, partly random change has copying as its best answer under uncertainty. This amendment changes the output, not the data: the model predicts a per-block probability of new abnormality and is trained with cross-entropy, a proper scoring rule, so it can express "this block may change" without being pulled back to persistence.
   - **Endpoint, folds and labels.** Unchanged from the real-data track: aligned MU pairs (per-patient crop box), the 8 mm new-abnormality candidates and labels of `score_retry3.py real`, the five `retry1:` patient folds, patient-uniform AUROC, paired patient bootstrap (10,000 draws). LUMIERE is not used. JEPA is not part of this amendment, since J2 failed its preflight.
   - **Model (one fixed configuration, no tuning after scoring).** Inputs on the 20×24×20 block grid: layer-normalized frozen current stage-3 tokens (1×1 conv to 64 channels), the three G maps (distance to current abnormality / 24 mm, neighbourhood fraction, block fraction) and the brain mask. Three 3×3×3 conv blocks (64 channels, GroupNorm, GELU, dropout 0.1), each FiLM-conditioned on a global vector, then a 1×1 conv to one logit per block. Loss: binary cross-entropy over candidate blocks, averaged within each pair, then over pairs. AdamW, learning rate 1e-3, weight decay 1e-2, batch 8, at most 1,500 steps, early stopping on cross-entropy of an inner validation set (training patients with `sha256("r13inner:"+pid) % 5 == 0`), checked every 50 steps. Three seeds per fold; their logits are averaged.
   - **Arms (same network and training).**
     - **PC** (current state only): global vector = log lesion mL, log interval, signed log day. The neural counterpart of C.
     - **PW** (world model): PC plus history and treatment. History: the previous visit's layer-normalized tokens (own 1×1 conv to 64 channels, added to the current-token embedding), its block abnormality fraction, and a has-previous flag; the global vector adds log previous gap and Retry 1's nine action features. Pairs without a previous visit (125 of 312) get zeros and the flag off.
     - **PWs** (information control): PW trained and scored with each pair's history and action inputs taken from a different patient's pair (a fixed derangement), testing whether any PW gain comes from that information rather than capacity.
     - **CH** (fair linear baseline, secondary): C plus the previous visit's block fraction and distance to the previous abnormality (zeros and a flag when absent), same logistic readout as C.
   - **Decision (primary contrast PW − C, the frozen linear current-scan readout).**
     - **Positive:** PW − C ≥ 0.02 (the frozen useful-gain threshold, `threshold_retry3.json`), with the 95% interval above zero, AND the PW − PWs interval above zero.
     - **Detected, below useful gain:** both intervals above zero but PW − C < 0.02.
     - **Null:** otherwise. Reported with the detection limit (MDE 0.009 AUROC from C − G); history, treatment and interval are then not shown to add information about where new abnormality appears at this sample size, and no further architectures are tried under this amendment.
   - **Secondary reports, not gates:** PC − C (does the network alone help), PW − PC, CH − C, the 187 pairs with a previous visit, and the beyond-8 mm candidates.
   - **Smoke first:** two real batches through load, train step, save/reload and scoring.
14. **Checks before writing (operator decision on November 22, after an independent advice pass on amendment 13; recorded before any of these runs).** All exploratory except the positive control, which follows the brief's original logic that a real-data null is uninformative until the method passes a control. After these, results freeze and writing starts.
   - **(a) Positive control for the amendment 13 network.** PC and PW (same code and configuration as amendment 13; history inputs are empty because synthetic pairs have no previous visit, so PW differs from PC by the action and gap inputs) are trained on control v2 action variant +2 SD synthetic folds 0–3 and scored once on fold 4, which no evaluation has opened. Linear G, C, C+A and Oracle are scored on the same fold. PWs is PW with each pair's action taken from another patient's pair. **Pass:** PW − (C+A) ≥ +0.10 with the 95% interval above zero, PW − G ≥ 0.5 × (Oracle − G), and the PW − PWs interval above zero. J2 is not scored.
   - **(b) Only if (a) fails: a synthetic learning curve.** Control v2 is regenerated with ten cue placements per current visit (seeded, same rules), and PW is trained on folds 0–3 at about 230, 1,150 and 2,300 pairs (nested patient-complete subsets of placements) and scored on the original fold-4 pairs. Reported descriptively: the pair count at which PW first meets the pass rule, or that it does not within 2,300.
   - **(c) MU block-label noise ceiling.** HD-GLIO-AUTO masks, already computed on the same grid as MU's reviewed masks, are cropped with each visit's cached per-patient box and pooled to 8 mm blocks exactly as the caches are. On the MU candidates (defined by the reviewed current mask), the score is HD-GLIO's next-visit whole-abnormality block fraction and the label is MU's: patient-uniform AUROC, overall and split into lesion-adjacent (8 mm) versus farther candidates; block kappa for "abnormal" and for "new abnormality". Development patients only.
   - **(d) Real-data Oracle.** The existing linear Oracle arm (G + PCA-16 of the true next scan's frozen tokens) on the real MU pairs: the representation ceiling for this endpoint.
   - **(e) One linear history-token arm (CHT, exploratory).** CH plus PCA-16 of the previous visit's layer-normalized tokens and PCA-16 of current-minus-previous tokens (zeros when absent), same logistic readout. Reported overall and on pairs with a previous visit; no decision attached.
   - **(f) Amendment 13 reporting corrections.** Detection limits are stated per contrast as 2.8 × the bootstrap standard error (PW − C: about 0.014, not the 0.009 from C − G). "The network uses history" is not claimed where history exists (PW − PWs on the 87 patients with a previous visit: +0.008 [−0.001, +0.017]). PWs mixed removed and foreign history, because donors were drawn from all pairs. The realized interval is an input to every arm, so all real-data results are conditional on the next scan's timing.
15. **Learner fixes on the positive control (operator decision on November 22, after an independent review found that the control v2 rule is learnable from about 170 pairs by a linear readout that encodes the rule, and that the amendment 13 network memorizes while cross-entropy early stopping selects near-constant models; recorded before any of these runs).**
   - **Question.** Can a generic learner (one that is not told the rule) pass control v2 at the real cohort's scale, about 230 training pairs, once its selection, input width and augmentation are fixed? If so, apply it to real MU.
   - **Variants of PW (same network, 1,500 steps, three seeds):**
     - V0: amendment 13 as run (cross-entropy selection, 256 token channels, no augmentation);
     - V1: selection by inner-validation patient-uniform AUROC;
     - V2: V1 with the token input compressed to 16 channels (PCA of layer-normalized current tokens, fitted on in-brain blocks of synthetic folds 0–3, unsupervised, applied to current and previous tokens);
     - V3: V1 with augmentation: the same random axis flips and ±1 block (8 mm) shifts applied to every spatial input and to the labels;
     - V4: V1 + V2 + V3.
   - **Choosing (synthetic tuning folds 0–3 only).** 4-fold patient CV inside folds 0–3 (about 175 training pairs per split). The chosen variant has the highest patient-uniform AUROC; linear G, C+A and Oracle are reported on the same CV.
   - **Confirmation (one run on held-out synthetic fold 4, 232 training pairs).** Fold 4 was already used by amendments 14a and 14b, so this is a third look at 19 patients and is labelled as such. Pass rule as amendment 14a: PW − (C+A) ≥ +0.10 with the 95% interval above zero, PW − G ≥ 0.5 × (Oracle − G), and the PW − PWs interval above zero.
   - **Real stage (only if the confirmation passes).** The chosen variant replaces the amendment 13 configuration on the real MU pairs: PC, PW and PWs against C and CH, same folds and endpoint, PCA (if used) refitted on each fold's training pairs. PWs donors now come from another patient with the same has-previous status. Decision as amendment 13: positive if PW − C ≥ 0.02 with the interval above zero and the PW − PWs interval above zero; detected but below useful gain if both intervals are above zero and PW − C < 0.02; otherwise null. Exploratory, like amendment 13; it cannot open the reserved cohort.
   - **Real-stage additions (recorded November 22 after a second review, before the confirmation finished and before any real-stage run).**
     - **Margin-label secondary:** candidates currently < 2% abnormal; label positive if ≥ 25% abnormal at the next scan, negative if < 5%, and blocks in between excluded. It is reported for G, C, CH, PC, PW and PWs with the same rule as the primary, but it does not gate. The post hoc review values on this label (G 0.796, C 0.823, Oracle 0.909) were seen before it was declared.
     - **Reported as a second learner on the same real CV patients** as amendment 13.
     - **Consequence of a positive result.** It is a development finding: it motivates pooled cohorts and a future confirmation, and it opens nothing.
   - **If the confirmation fails,** no real stage runs, and the result is reported with the 14b learning curve: this learner family needs more than the cohort's pairs even for a deterministic rule.
16. **J2 with the amendment 15 fixes: a matched latent world model (operator decision on November 22, after the second review noted that JEPA had dropped out; recorded before any J2 run under this amendment).**
   - **Question.** With the same backbone, inputs and fixes as PW, does a latent world model, predicting the next scan's frozen-encoder tokens rather than the label, learn control v2? How does it compare with the supervised predictor at matched settings?
   - **Model.** The amendment 13 network, history and action inputs as in PW, with a 16-channel output head initialized to zero.
     - **Input and target.** The input is the current tokens compressed to 16 dimensions (amendment 15's PCA, fitted on synthetic folds 0–3). The head predicts the change Δ̂ in that space; the target is the next scan's layer-normalized frozen tokens in the same space.
     - **Loss.** Amendment 12's change-weighted delta loss over in-brain blocks.
     - **Unchanged from amendment 13:** 1,500 steps, three seeds, AdamW at 1e-3.
   - **Fix sets (from amendment 15).**
     - **V2-type:** task-metric selection plus 16-d tokens.
     - **V4-type:** V2-type plus flips and ±1 block shifts applied to input, target and masks.
     - **Selection.** The checkpoint with the best inner-validation patient-uniform AUROC of predicted change magnitude ‖Δ̂‖ at candidate blocks. This is a ranking metric; no label is used in training.
   - **Scores.**
     - **J2 (primary):** linear readout of G plus the predicted next tokens. The readout is trained on cross-fitted predictions: for each training fold g, a one-seed model trained with the scored fold and g held out.
     - **J2mag:** the raw ‖Δ̂‖, no readout.
     - **J2A:** the J2 readout applied to test pairs predicted under another pair's action.
   - **Choosing and confirming.**
     - **Choosing.** Tuning CV on synthetic folds 0–3 picks the fix set with the higher J2 AUROC.
     - **Confirming.** One run on fold 4, a fourth look at its 19 patients, labelled as such.
     - **Pass rule, as amendment 15:** J2 − (C+A) ≥ +0.10 with the 95% interval above zero; J2 − G ≥ 0.5 × (Oracle − G); and the J2 − J2A interval above zero.
   - **Matched comparison (reported).** J2 against PW at the same fix set on the tuning CV. On fold 4, J2 against amendment 15's confirmed PW, where the fix sets match.
   - **Real stage.** Only if the confirmation passes, J2 runs on real MU under amendment 15's real-stage design and rules, against C, CH and the amendment 15 PW.
17. **Pooled cohorts, stage 1: MU + LUMIERE (operator decision on November 22, after amendments 15–16 showed both learners are limited at about 230 pairs; recorded before any pooled training or scoring).** Exploratory, like amendment 13; it cannot open the reserved cohort.
   - **Question.** With about 2.5× more real training pairs, does either learner beat the current-scan readout trained on the same pooled data, and does pooling itself help the learners?
   - **LUMIERE preparation (new label path, so a measurement check is triggered).**
     - **Orientation.** The atlas images and masks are flipped along array axis 1, from LAS to MU's LPS, before cropping and encoding. Both cohorts then share one array layout for the frozen encoder and the network.
     - **Labels.** The released HD-GLIO-AUTO FLAIR masks, warped to the DBT atlas grid with DBT's own rigid transform (the warp the block-noise check used). HD-GLIO, unlike DeepBraTumIA, does not label the resection cavity, which matches MU's whole-abnormality definition (labels 1–3) more closely.
     - **Crop.** One box per patient, as for MU.
     - **Check.** Fraction of HD-GLIO abnormal voxels inside the brain, and block Dice of HD-GLIO versus DBT. The smoke run gave a median of 1.0 and 0.72.
     - **Use.** LUMIERE pairs (469; actions unknown, flagged by an "actions known" input set to 0) are training-only.
   - **Scoring and folds.** MU only, on the same five patient folds, endpoint and patient-uniform AUROC. Inner validation (checkpoint selection) uses MU training patients only.
   - **Arms (all V4 learners: AUROC selection, 16-d PCA tokens refitted on each fold's training pairs, flips and shifts).**
     - **Linear current-scan readout:** C_MU (MU training only) and C_pool (MU training plus LUMIERE).
     - **Supervised predictor:** PW_MU and PW_pool, plus PWs_pool, which takes history and actions from another patient with the same has-previous status.
     - **Latent world model:** J2_MU and J2_pool (readout primary; raw change magnitude J2mag reported), plus J2A_pool (another pair's action at scoring).
   - **Decision, separately for PW_pool and J2_pool.**
     - **Positive:** arm − C_pool ≥ 0.02 with the 95% interval above zero, AND the interval against its shuffled control (PWs_pool or J2A_pool) above zero.
     - **Detected, below useful gain:** both intervals above zero but the gain is under 0.02.
     - **Null:** otherwise.
   - **Secondary, reported.**
     - The pooling effect for each arm (pool − MU) and C_pool − C_MU.
     - The paired matched comparison J2mag − PW, on pooled and on MU-only data.
     - The subset of pairs with a previous visit.
   - **Caveats recorded in advance.**
     - LUMIERE labels come from an automated segmenter, while MU's are reviewed.
     - LUMIERE intervals are week bins.
     - No positive control was run at this scale with distinct real scans. The synthetic curve's 1,160-pair point reused scans, so a null here does not by itself rule out learnable dynamics.
   - **Stage 2 (later, separate amendment):** CFB-GBM, and UCSF-ALPTDG if access is granted.
18. **Pooled cohorts, stage 2: MU + LUMIERE + UCSF-ALPTDG + SAILOR (operator decision on November 22–23, after amendment 17 found a small, reliable pooling gain; recorded on November 23 before any stage-2 training or scoring).** Exploratory, like amendment 17; it cannot open the reserved cohort. CFB-GBM is dropped: most follow-ups lack T2 and plain T1, which the four-channel encoder needs.
   - **Question.** Same as amendment 17, with roughly twice the pooled real training pairs: does either learner beat the current-scan readout trained on the same pooled data, and does more pooled data help the learners?
   - **UCSF-ALPTDG preparation (new data and label source, so the measurement check is triggered).**
     - **Grid.** 240 × 240 × 155 at 1 mm, LPS, the same array layout as MU. No flip.
     - **Labels.** Expert labels 1|2|3 (non-enhancing core, FLAIR hyperintensity, enhancing). Label 4, the resection cavity, is excluded, matching MU's 1–3. The meanings were confirmed before encoding from median brain-z-scored intensities in 25 patients: label 3 is bright on contrast T1, and label 4 is bright on T2 but dark on FLAIR (fluid).
     - **Pairs.** One pair per patient (time 1 to time 2), with the interval from the clinical table ("Days from 1st scan to 2nd scan"; median 65 days). Actions are unknown (flag 0). Sequences: T1, contrast T1, T2, FLAIR.
   - **SAILOR preparation (new data and label source).**
     - **Grid.** The MNI2009c derivatives (193 × 229 × 193 at 1 mm, RAS) are reoriented to LPS array axes. MNI2009c is larger than MU's SRI24 template; the scale difference is a recorded caveat.
     - **Labels.** Whole = ContrastEnhancedMask-CL | EdemaMask-CL (expert), enhancing = ContrastEnhancedMask-CL. The ONCOHabitats masks are pooled for a block-Dice check only.
     - **Pairs.** Consecutive kept sessions. Intervals come from intervals-days.txt, aligned to the full session order, so a dropped session's gaps are summed (as in `src/data/sailor.py`). Actions are unknown (flag 0); treatment.txt is too coarse to map to MU's action vector.
   - **Guards for both cohorts.** A session is skipped if any sequence is empty or non-finite (the K3-1 guard), or if any sequence covers under 80% of the union brain. The second rule is new: a SAILOR T2 covering about half the brain was seen during inspection.
   - **Checks, reported.**
     - Orientation: correlation of the mean brain-occupancy map with MU's. As-is must exceed the front-back and top-bottom flips. Left-right cannot be told apart this way and is taken from the header.
     - Placement: fraction of abnormal voxels inside the brain.
     - SAILOR: expert-versus-ONCOHabitats block Dice.
     - A cohort whose median placement is under 0.95, or whose orientation check fails, is left out of the pool and the omission reported.
   - **Design, arms, decision and secondaries.** As amendment 17, with the pool now MU + LUMIERE + UCSF + SAILOR: C_MU, C_pool, PW_MU, PW_pool, PWs_pool, J2_MU, J2_pool, J2mag, J2A_pool; V4 learners; MU-only scoring, folds and inner validation; the same positive / detected-below-useful-gain / null rule against C_pool and the shuffled control.
   - **Added secondary.** Stage-to-stage effect: PW_pool and J2_pool trained on the amendment-17 pool (MU + LUMIERE), rerun in the same job so that contrasts are paired. This uses identical code and settings, so differences reflect only the added cohorts.
   - **Caveats recorded in advance.**
     - UCSF contributes no previous visits.
     - All new pairs lack actions.
     - SAILOR is 27 patients, so its pairs are strongly clustered.
     - Template scale differs between SRI24 and MNI2009c.
     - The UCSF and SAILOR labels are expert masks, unlike LUMIERE's automated ones.
   - **Preparation outcome (recorded November 23, before training).**
     - UCSF: 298 pairs; no session skipped; placement median 1.0; orientation 0.98 as-is against 0.80 and 0.81 flipped.
     - SAILOR: download checksum verified. 141 usable pairs from 24 patients; 69 sessions failed the coverage guard (mostly partial T2 slabs) and 1 failed K3-1. Placement median 0.9999; orientation 0.90 as-is against 0.79 and 0.81 flipped; expert-versus-ONCOHabitats block Dice 0.82.
     - Both cohorts entered the pool.
     - The first training launch was killed for lack of memory. The relaunch reads the per-visit arrays from the caches on access; scores are unchanged.
18b. **Attribution arms for amendment 18 (operator-shared review, November 23; recorded while amendment 18 trained, before any stage-2 result was read).** The review noted that amendment 17's +0.007 cannot be attributed to history or dynamics. No pooled arm removed history from the same network, and no pooled linear history readout was trained, and amendment 18 inherits the gap.
   - **Arms, on the four-cohort pool in one job so every contrast is paired:**
     - PC_pool: the same V4 network without history or actions;
     - CH_pool: the linear history readout of amendment 14d;
     - PW_pool and C_pool rerun.
   - **Attribution rule.** PW_pool − PC_pool with the 95% interval above zero means history or actions add beyond the network's own current-scan readout. Otherwise any PW gain over C_pool is attributed to a better current-scan readout, not to history or dynamics.
   - **Also reported:**
     - PC_pool − C_pool;
     - CH_pool − C_pool;
     - PW_pool − CH_pool;
     - the subset with a previous visit;
     - amendment 15's margin-label secondary (computed from the same predictions; it was declared in 15 but not reported in 17).
   - **Multiplicity, recorded.** The same 124 MU scoring patients have now scored well over a dozen arms with no correction. Every amendment 17–18b result is exploratory and needs the reserved cohort, or an independent cohort, before it is claimed.
19. **Isolating the treatment input on real data (proposed by the review session on November 23; recorded before any subgroup or new arm was scored).** Exploratory. MU only, because only MU has actions, so the reserved cohort is untouched.
   - **Why.** History and treatment were never separated in Retry 3: PW adds both and PWs shuffles both. Treatment is constant across a pair's blocks, so a within-patient block AUROC can register it only through an interaction with location.
   - **Part A: scores by treatment phase, no training.** Amendment 18b's saved per-pair scores (C_pool, CH_pool, PC_pool, PW_pool) on MU pairs, split by three fixed rules from the pair's action vector:
     - **Treatment change in the interval** (new_treatment = 1, or local_procedure = 1, or rt_frac > 0) versus **stable**.
     - **Early after radiotherapy** (rt_recent = 1: current scan within 90 days of radiotherapy ending, the pseudoprogression window) versus not.
     - **Bevacizumab during the interval** (bev_frac > 0) versus none.
     - **Reported in each subgroup:** CH − C, PW − PC, PC − C and PW − C, each with its patient count and detection limit.
     - **Question.** Does history help where treatment is stable (CH − C or PW − PC above zero in "stable")?
     - **Not a gate.** Any subgroup contrast below its detection limit is reported as underpowered.
   - **Part B: linear treatment arms on MU, CPU.** Same folds and endpoint, MU training only.
     - **Arms:**
       - C;
       - CA (C plus the nine actions and log interval);
       - CAX (CA plus each of those ten inputs multiplied by distance to the lesion / 24 mm);
       - CAXs (CAX with actions and interval from another patient's pair, with the same has-previous status, at training and scoring).
     - **Rule.** Treatment is predictive of *where* new abnormality appears if CAX − C ≥ 0.02 with the 95% interval above zero AND CAX − CAXs has its interval above zero. "Detected, below the useful gain" and "null" are defined as in amendment 17.
     - **Reported:** CA − C and CAX − CA.
     - **Interpretation.** Predictive under treatment as given, not a treatment effect: treatment is chosen by indication.
   - **Recorded for a later amendment, not run here.**
     - MU masks carry the resection-cavity label 4 (in 20 of 25 development patients checked), as do UCSF masks. So distance to the cavity is available as a block-level treatment footprint.
     - A pair-level endpoint (whether any new abnormality beyond the noise floor appears) would let pair-level inputs register. It would trigger a new noise-ceiling check.
20. **Pair-level endpoint: does new abnormality appear in previously clean tissue? (Operator go-ahead on November 23, "Yes, endpoint next", relayed verbatim by the review session; recorded before any pair-level number was computed.)** Exploratory. MU development pairs only; the reserved cohort is untouched. The cavity input (review step 4) stays parked.
   - **How it differs from Retry 1.** Retry 1 predicted next-scan compartment *volumes* and total change. This endpoint counts only *new* abnormality in tissue that is clean now, at the pair level. Inputs that are constant across a pair (interval, history pace, treatment) can register here, because the score is ranked across pairs, not within a patient.
   - **Quantity.** N_new = the number of the pair's primary candidate blocks (within 24 mm of the lesion, in brain) that are under 2% abnormal now and at least 25% abnormal at the next scan (amendment 15's margin definition, which removes boundary jitter), using the reviewed MU masks.
   - **Measurement check, run first, before any model.**
     - HD-GLIO-AUTO next-visit masks (amendment 14c) on the same candidates give N_new_hdg.
     - Reported: Spearman correlation of N_new against N_new_hdg, and Cohen's kappa of the binary "N_new ≥ k" for k in {1, 2, 3, 5, 10}.
     - **Threshold.** The primary binary endpoint uses the k with the highest kappa among those with 15–85% prevalence; ties go to the smaller k. The noise ceiling for the binary endpoint is the AUROC of N_new_hdg as a score.
     - If the best kappa is under 0.4, the endpoint is reported as too noisy and the model arms are reported only as descriptive.
   - **Scoring.**
     - Primary: AUROC of "N_new ≥ k" across pairs.
     - Secondary: Spearman correlation of the score with N_new (amount).
     - Intervals: 10,000 bootstrap draws resampling patients (each patient's pairs together), seed 20261122.
     - Detection limit = 2.8 × bootstrap SE of each contrast. The baseline contrast S − I is stated first.
   - **Linear arms.** Logistic regression on standardized features, the same five patient folds, MU training only (only MU has treatment). Every arm includes the log interval.
     - I: log interval only.
     - S (current state, the latest-scan control): log interval, log whole-abnormality volume, log enhancing volume, log candidate-block count, log days from baseline.
     - SH: S + history (has-previous flag; previous-to-current log whole-volume ratio divided by the previous interval in years; zeros when absent).
     - ST: S + the nine treatment inputs.
     - SHT: S + both.
     - SHs and STs: history, or treatment, from another patient's pair with the same has-previous status (shuffled separately).
   - **World-model arms (no training).** The sum of amendment 18b's block probabilities (sigmoid of the saved logits) over the endpoint's candidates (under 2% now): ΣC_pool, ΣPC_pool, ΣPW_pool. Also S+ΣPW: S plus log of ΣPW, cross-fitted in the same folds.
   - **Rule, separately for history (SH) and treatment (ST).**
     - **Positive:** arm − S ≥ +0.05 AUROC with the 95% interval above zero, AND arm − its shuffled control with the interval above zero.
     - "Detected, below useful gain" and "null" are defined as in amendment 17.
     - The history contrasts are also reported on pairs with a previous visit.
   - **Also reported:** S − I; ΣPW − ΣPC; S+ΣPW − S; and each arm's Spearman correlation for amount.
   - **Caveats recorded in advance.**
     - Treatment is chosen by indication, so any treatment result is predictive under treatment as given, not an effect. Amendment 19 found treatment fitting associations that did not transfer, and that risk is larger here, where the metric no longer cancels pair-constant inputs.
     - About 311 pairs from 124 patients, with history on 87 patients.
21. **Resection cavity as a spatial treatment input (operator decision on November 23, "Test cavity input first"; recorded before any cavity map was computed).** Exploratory. Block endpoint and MU development pairs only; the reserved cohort is untouched.
   - **Why.** Treatment inputs failed on both endpoints (amendments 19–20), but they have no spatial footprint. Surgery leaves one: recurrence classically appears at the resection margin. MU's reviewed masks label the cavity (label 4), which the whole-abnormality definition (labels 1–3) excludes, so no arm so far has seen it except through the image.
   - **Cavity blocks.** For each MU development visit, the reviewed mask is cropped with the visit's cached box, and the fraction of label 4 is pooled to 8 mm blocks. Nothing is cached for the reserved patients.
   - **Features per candidate block (current visit only):**
     - the block's own cavity fraction;
     - the 3 × 3 × 3 neighbourhood mean;
     - distance to the nearest block with cavity fraction of at least 0.1 (capped at 48 mm, divided by 24);
     - a has-cavity flag.
   - **Arms (linear, the C pipeline, MU training only, same folds and patient-uniform AUROC):**
     - C;
     - CK = C + the cavity features;
     - CKs = C + another patient's cavity features (same has-cavity status; that patient's maps in the same box coordinates);
     - GK = geometry + the cavity features, without tokens, against G (does the cavity carry information that geometry lacks?).
   - **Rule.** Positive if CK − C ≥ +0.02 with the 95% interval above zero AND CK − CKs with the interval above zero. "Detected, below useful gain" and "null" are as in amendment 17.
   - **Also reported:** GK − G; CK − C on patients with a cavity; the share of candidate blocks with any cavity.
   - **Follow-on, only if CK is at least "detected".** Add a cavity channel to the pooled network (MU + UCSF, which also labels the cavity) in a separate amendment.
22. **Replicating amendment 20's history result on LUMIERE and SAILOR (operator go-ahead on November 23, "Yes, replicate", relayed verbatim by the review session; recorded before any pair-level number on either cohort was computed).** A replication check on development cohorts: not a pooled estimate, not a confirmation, and it cannot open the reserved cohort. It covers history only, because neither cohort has actions. UCSF has no previous visits and stays out.
   - **Frozen from amendment 20.**
     - The endpoint: N_new ≥ 10 primary candidate blocks under 2% now and at least 25% next. The threshold is not moved.
     - The features of I, S, SH and SHs. Days from baseline is unknown in both cohorts and set to 0.
     - The fitting recipe (standardized logistic regression, C = 1) and the patient-clustered bootstrap (10,000 draws, seed 20261122).
     - The labels: each cohort's pooled primary labels (LUMIERE HD-GLIO-AUTO; SAILOR expert CL masks).
   - **Measurement check per cohort, reported before the arms.**
     - LUMIERE: HD-GLIO against DeepBraTumIA, which labels the cavity differently, as recorded.
     - SAILOR: expert CL against ONCOHabitats.
     - Reported for each: k = 10 prevalence, kappa, Spearman, and the ceiling AUROC. A low kappa or a very different prevalence is reported, not fixed.
   - **Two readings, kept separate.**
     - **Transfer:** each arm fitted on all MU development pairs and applied unchanged. Transfer's SHs is MU's SH model applied with history from another patient's pair in the same cohort (same has-previous status).
     - **Within-cohort:** refitted with the five hash folds inside the cohort, with SHs fitted on shuffled history as in amendment 20.
   - **Replication, per cohort and reading.** SH − S and SH − SHs both have their 95% intervals above zero. Detection limits are reported for every contrast. A cohort whose SH − S detection limit exceeds +0.10 is reported as unable to test replication.
   - **Recorded in advance.**
     - LUMIERE intervals are week bins, so its growth rate is coarser, and its labels are automated.
     - SAILOR has 24 patients and 141 pairs on the MNI2009c grid, so its block counts are on a slightly different scale, and it is expected to be underpowered.
     - If the result replicates, the multiplicity caveat on amendment 20 is eased, not removed. If it does not, amendment 20's +0.034 is reported as unreplicated.
23. **Image features on the pair-level endpoint: the last test before the results freeze (operator go-ahead on November 23, "Image test, then write", relayed verbatim by the review session; recorded before any image feature was computed).** Exploratory. MU development pairs are scored; the reserved cohort is untouched. After this amendment, results are frozen for writing.
   - **Why.** The pair-level endpoint is the only one with large headroom (best arm 0.65 against a 0.94 ceiling), and only hand-built volume, geometry and summed block probabilities have been tried on it.
   - **How it differs from Retry 2.** Retry 2 tested pooled image features on the volume-change endpoint (null, with the AUROC-rule defect on record). Here the endpoint is the appearance of new abnormality in clean tissue, with a measured noise ceiling.
   - **Frozen from amendment 20:** the endpoint (k = 10), across-pair AUROC, the patient-clustered bootstrap, and the +0.05 useful gain. The primary contrast's expected detection limit, from amendment 20's comparable SH − S, is about 0.045; the computed one is reported.
   - **Image features (primary, fixed now).**
     - Frozen stage-3 tokens of the current scan, layer-normalized per block.
     - Mean-pooled over the lesion blocks (whole at least 0.1) and, separately, over the candidate shell, giving 512 values.
     - Reduced to **8 dimensions** by PCA fitted on each fold's training pairs only.
   - **Fitting.**
     - Every arm in this amendment uses standardized logistic regression, with C chosen from {0.01, 0.1, 1} by 3-fold patient-grouped inner validation (AUROC) on the training pairs.
     - S is refitted the same way, so contrasts are matched.
   - **Arms.**
     - S (amendment 20's current-state features).
     - **SI = S + image** (primary contrast SI − S).
     - IMG = image only.
     - SIs = S + another patient's image features (same has-previous status).
     - SIn = S + 8 Gaussian noise features.
   - **Rule.** Positive if SI − S ≥ +0.05 with the 95% interval above zero AND both SI − SIs and SI − SIn have intervals above zero. "Detected, below useful gain" and "null" are as in amendment 17.
   - **Secondaries (labelled, not gating).**
     - SIP: SI plus 8 PCA dimensions of the current-minus-previous pooled tokens (same masks, same per-patient box), on pairs with a previous visit, against SI on those pairs.
     - SI_pool and S_pool: training adds LUMIERE and SAILOR pairs (their labels are noisier: kappa 0.46 and 0.42), scored on MU only.
   - **Reporting.** This is about the twentieth arm family scored on the same MU patients, so it is exploratory whatever it shows. A positive would need within-cohort replication on LUMIERE and SAILOR, which requires a separate operator decision.
24. **Why does history add so little? A post-freeze diagnostic (operator request on November 23, "Let's investigate *why* history isn't enough"; recorded before any number below was computed).** This comes after the amendment 23 results freeze. It is a diagnostic, not a new attempt to win: it cannot change a frozen paper result and it cannot open the reserved cohort. Data are MU, LUMIERE and SAILOR development pairs that have a previous visit, using the existing main_pool2 caches. UCSF has no triples and stays out.
   - **What is being explained.** On MU, previous growth added +0.034 at pair level (its interval was above zero, below the +0.05 useful gain). It added +0.005 at block level. Within-cohort, it added +0.009 on LUMIERE and −0.012 on SAILOR (amendments 14de, 18b, 20 and 22).
   - **Unit.** A triple is three consecutive visits a → b → c.
     - g1 is the log-volume growth rate per year from a to b (the history feature).
     - g2 is the same rate from b to c.
     - N_new is amendment 20's outcome, new abnormality in clean tissue from b to c.
     - "A" is the primary mask: reviewed on MU, released on LUMIERE, CL on SAILOR. "B" is the second segmenter: HD-GLIO on MU, DeepBraTumIA on LUMIERE, ONCOHabitats on SAILOR.
   - **Five candidate explanations, each with a fixed test.**
     - **E1, shared measurement error.**
       - Hypothesis: an error in the current mask enters g1 with a plus sign and g2 or N_new with a minus sign, which biases autocorrelation down.
       - Test: compare rho_same = Spearman(g1^A, g2^A) with rho_cross = Spearman(g1^B, g2^A). The current-visit error is not shared in rho_cross.
       - Supported if rho_cross − rho_same has a pooled 95% interval above zero. The same contrast is computed with N_new in place of g2.
     - **E2, no signal.** Supported if rho_cross (g1^B with g2^A, and with N_new) has a pooled interval that includes zero with an upper bound below 0.15.
     - **E3, an unreliable feature.**
       - Measure the reliability of the history feature itself as r1 = Spearman(g1^A, g1^B), and of the outcome as r2 = Spearman(g2^A, g2^B).
       - Report the approximate disattenuated autocorrelation rho_cross / sqrt(r1 · r2) as a descriptive estimate of history measured without error.
     - **E4, redundancy with the current state.**
       - Cross-validated R² of g1^A from amendment 20's S features (linear, five hash folds).
       - Also the partial Spearman of g1 with N_new after removing S from both. Redundant if R² ≥ 0.5.
     - **E5, a signal whose sign depends on disease phase or treatment (MU only, where actions and days are known).**
       - Split by time since radiotherapy ended at visit b: up to 180 days (the pseudoprogression window) versus later.
       - Split separately by whether a new treatment or local procedure falls in the b → c interval.
       - Supported if the difference in rho_same between strata has an interval excluding zero.
   - **One diagnostic arm (MU pair endpoint, pairs with a previous visit; amendment 20's fitting recipe).** S, SH (g1^A), and SHx (g1^B, HD-GLIO). SHx − SH tests whether a history feature free of the shared current-mask error carries more signal. It is labelled diagnostic, not gating. Missing g1^B (no HD-GLIO mask at a or b) sets the pair's history-present flag to 0.
   - **Statistics.** Patient-clustered bootstrap, 10,000 draws, seed 20261122. Pooled estimates resample patients within each cohort and average the per-cohort Spearman values, weighted by triples. Detection limits are reported (2.8 × SE).
   - **Reporting.** Descriptive, multiple looks, patient-free aggregate only. The paper can cite this only as a post-freeze diagnostic, and only by the operator's choice.
25. **Explicit change maps as input (operator request on November 23, "Test the explicit change map input"; recorded before any code or number).** A post-freeze diagnostic like amendment 24. It cannot change a frozen paper result and cannot open the reserved cohort. Block endpoint; four-cohort pooled training; scored on MU; amendment 18b's network, learner (V4) and folds.
   - **Why.** PW receives the previous scan's tokens and maps beside the current ones, plus the previous interval as a global input. Its first layer can represent a plain difference, but not change per unit time at each location. Amendment 24 found that volume growth does not persist; this tests whether *local* change, given explicitly, does.
   - **Change maps (four channels per 8 mm block; zeros when there is no previous visit).**
     - Δwhole = abnormal fraction now minus at the previous visit.
     - Δrate = Δwhole divided by the previous interval in years (floor one week), clipped to ±4 and scaled to ±1.
     - Δdistance = change in distance to the lesion, capped at 48 mm, divided by 24.
     - Δneighbourhood = change in the 3 × 3 × 3 mean abnormal fraction.
   - **Arms (all trained in one job so every contrast is paired; 5 folds × 3 seeds).**
     - PC: no history.
     - PW: rerun.
     - **PWD = PW + change maps.**
     - PWDs = PWD given another patient's history and change maps (same has-previous status).
     - Linear C, and CHD = amendment 14d's CH plus the four change maps at each candidate.
   - **Rule.**
     - Positive if PWD − PW ≥ +0.02 (the block useful gain) with its 95% interval above zero AND PWD − PWDs has its interval above zero.
     - "Detected, below useful gain" if both intervals are above zero but the gain is under +0.02; otherwise null.
     - Contrasts are also reported on pairs with a previous visit: PWD − PW, PWD − PC, CHD − C and CHD − CH.
   - **Smoke first.** Two real batches end to end on the host.
   - **Reporting.** Patient-free aggregate. Per-pair scores stay on the host.
26. **Skip-interval growth correlation (operator go-ahead on November 24, "Run both tests", after an independent review of amendment 24; recorded before any code).** A post-freeze diagnostic. In amendment 24, error common to the scan at visit b, or a real transient swing there, enters g1 with a plus sign and g2 with a minus sign. This test uses intervals that share no scan.
   - **Unit.** A quadruple is four consecutive visits a → b → c → d (MU, LUMIERE and SAILOR, primary masks). It gives g_ab, g_bc and g_cd (log-volume growth per year), and N_new on c → d.
   - **Primary.** Spearman(g_ab, g_cd), pooled across cohorts as in amendment 24. On the same quadruples, the adjacent correlations Spearman(g_ab, g_bc) and Spearman(g_bc, g_cd) are reported for comparison. Secondary: Spearman(g_ab, N_new on c → d).
   - **Reading (fixed now).**
     - **Persistence masked by shared scan error:** the skip correlation's pooled interval is above zero, AND skip minus the mean adjacent correlation is above zero.
     - **No persistence at lag 2:** the skip interval includes zero and its upper bound is below 0.15.
     - Otherwise unresolved. A lag-2 correlation measures persistence over two intervals; if growth follows a lag-1 process with coefficient φ, it estimates φ².
   - Patient bootstrap of 10,000 draws, seed 20261122; detection limits reported. CPU only.
27. **Planted-history positive control (same go-ahead; recorded before any code).** It tests whether the history path of amendments 18b and 25 (previous tokens, previous maps, change maps) can carry a signal that only the previous visit contains. Real pooled pairs with a previous visit (MU, LUMIERE and SAILOR); MU pairs are scored on their usual folds, and the other cohorts are training-only. Amendment 18b's network and learner (V4: 16-d PCA, AUROC selection, flips and shifts), 5 folds × 3 seeds.
   - **Synthetic label.**
     - In each pair, three candidate blocks that are clean now (under 2% abnormal) are chosen by a fixed hash of the pair; they are positive and every other candidate is negative.
     - The current scan is unchanged, so only history can locate the positives.
   - **Two cue types, the same positives.**
     - **Token cue.** In the 16-d projected previous-visit tokens, the cue blocks are shifted by 2 SD along a fixed random unit direction; the SD is that of the projection over the fold's previous-visit blocks. It is re-planted after each fold's PCA.
     - **Mask cue.** The previous-visit abnormal fraction is set to 0.5 at the cue blocks: abnormal before, clean now, abnormal next. Previous distance and the change maps are recomputed from the modified previous mask.
   - **Arms.**
     - PC (no history; the same for both cues).
     - Token cue: PW_tok, and PWs_tok (another patient's history).
     - Mask cue: PW_mask, PWD_mask and PWDs_mask.
   - **Pass rule (as amendment 14a).** A path passes if:
     - its arm reaches patient-uniform AUROC of at least 0.75;
     - its arm minus PC is at least +0.10 with the interval above zero;
     - its arm minus its shuffled control is above zero.
     - The token path is judged by PW_tok, the mask path by PWD_mask, and PW_mask is reported.
   - **Consequence.** If a path fails, the real-data nulls that rest on it (PW − PC for tokens, PWD − PW for change maps) are uninformative and are reported as such. If it passes, those nulls are informative at about this cue strength.

**Justification.** Retries 1–2 found no predictable *amount* of change beyond current volumes and timing, from volume history, treatment timing, handcrafted image features or pooled frozen-encoder features. Three gaps remain untested:
- **Spatial information.** Retry 2 mean-pooled the encoder and reduced it to 16 PCA components, discarding spatial structure.
- **A dynamics objective.** No representation was trained to predict the next scan.
- **The question images most plausibly answer.** *Where* the lesion changes, not *how much* in total.

This retry tests those gaps with one pre-declared spatial endpoint, a matched non-JEPA arm and a positive control. It is one evaluated method within the evaluation paper; a positive and a negative result are both reportable.

```text
Question & capability tested:
  Can a JEPA world model, predicting the next scan's latent from the current scan, the delivered
  treatment and the interval, predict WHERE FLAIR abnormality appears next, beyond a geometric
  model of the current lesion, and better than a matched pixel-prediction world model?

Hypothesis & method:
  H4 (dynamics in images): a world model's predicted next-scan latent improves block-level
  prediction of new abnormality beyond geometry (G), and beyond the current-scan latent
  without a dynamics model (C).
  H5 (JEPA vs generative): the JEPA arm (J) is at least as good as the matched pixel arm (X).
  Encoder: OpenMind ResEnc-L, MAE-pretrained on a large MRI corpus. This is the large-scale
  self-supervised pretraining, so labeled-patient count does not bound representation learning.
  Stages 0-3 frozen, stages 4-5 trainable; four sequences enter as four input channels using the
  official averaged-stem adaptation (as in src/patient_state/observation.py).
  Dynamics predictor: small 3D transformer over stage-5 tokens, FiLM-conditioned on Retry 1's
  action features plus log interval. LUMIERE pairs, which have no treatment data, get a learned
  "actions unknown" embedding.
  J (JEPA): target = EMA encoder (momentum 0.996, stop-gradient) applied to the next scan.
    Loss: smooth-L1 on layer-normalized tokens, plus a variance/covariance (VICReg-style) term.
    Effective rank of predicted tokens is logged every 500 steps, and collapse stops the run.
  X (pixel): identical encoder, trainable stages and predictor; a ResEnc decoder predicts the
    next scan's four z-scored sequences (L1 inside the brain). Same steps, batch and optimizer.
  Both arms are read out from the predictor's output tokens, so readouts see matched
  representations.

Baselines:
  P persistence (a block is abnormal next if abnormal now; scored only for the resolution
    secondary)
  G geometric: logistic model on distance to the current lesion boundary, smoothed
    current-abnormality fraction in the neighbourhood, current lesion volume, log interval,
    and days since diagnosis
  C current-scan latent: G + PCA of the frozen encoder's current-scan tokens at the block (no
    dynamics; the spatial analogue of Retry 2)
  J, X: G + PCA of predicted next-scan tokens at the block
  JA-shuffled: J's predictor fed another patient's actions at scoring (tests action use)

Information cutoff & split:
  Inputs: the current scan's images and reviewed mask, delivered treatment between the scans,
  and the interval. The next scan is a training target only.
  MU: the same patient-level 5-fold hash as Retries 1-2. For each fold, J and X train on
    LUMIERE pairs plus MU pairs from the other four folds, then are scored on the held-out fold.
    That is 5 folds x 2 arms = 10 trainings.
  LUMIERE uses released DeepBraTumIA atlas-space images and masks (same space; no affine
  join) and is training-only. MU is scored; reserved patients stay unopened.
  Final confirmation, only if the CV decision is positive: retrain J, X, C and G once on all 163
  MU development patients, then score once on the 40 reserved patients with the same frozen
  readout settings.

Primary metric & nuisance check:
  Endpoint: 8 mm blocks (MU 1 mm grid, 8^3 voxels) within 24 mm of the current whole
  abnormality (MU labels 1-3), that are currently not abnormal (< 10% abnormal voxels). Label:
  block >= 10% abnormal at the next scan ("new abnormality"). Whole abnormality is used because
  two segmenters agree on its change direction 91% of the time (MU_NOISE.md).
  Primary: patient-uniform AUROC (AUROC within each patient's pairs, averaged over patients).
    Contrasts: J vs G (H4), J vs C (H4, dynamics beyond the current image), J vs X (H5).
  Secondaries:
    - enhancing new-block AUROC
    - resolution AUROC (currently abnormal blocks that become normal)
    - the bevacizumab-interval stratum (enhancement resolution), and J vs JA-shuffled
  Nuisance: scores recomputed with each sequence's intensity scaled by 1.2 at scoring time.

Pipeline/target version & measurement-validity status:
  MU: provider-space images and reviewed masks; noise ceiling measured. LUMIERE: released atlas
  images and masks in one space (label placement holds by construction); training-only.

Smallest detectable effect vs useful-gain threshold:
  Before any J/X/C readout is scored, bootstrap G's patient-level AUROC (10,000 patient draws)
  and set MDE = 2.8 x SD of patient-level AUROC differences between G and a G-with-noise
  proxy. Threshold = max(MDE, 0.02 AUROC); underpowered if MDE > 0.05.

Positive control (runs first; gates everything):
  Synthetic pairs from MU current scans. Plant a faint FLAIR/T2 hyperintensity (+0.5 SD,
  6-10 mm) adjacent to the lesion in the current scan; in the synthetic next scan, that region
  becomes lesion. J and X are trained on synthetic training-fold pairs. The pipeline passes if J
  and X reach new-abnormality AUROC >= 0.75 on planted blocks versus G <= 0.6 on held-out
  synthetic pairs. If it fails, stop: a null on real data would be uninformative.

Compute target & approximate runtime:
  mosaic-gpu RTX 5090. About 4-6 h per training, so 10 CV trainings take about 2-2.5 GPU-days;
  the positive control about 0.5 day. Readouts on CPU. Smoke first: two real pairs through
  load, train step, save/reload, predict and score.

Stop rule / what falsifies the hypothesis:
  H4 supported if J beats G AND J beats C by at least the threshold, with patient-bootstrap 95%
  intervals excluding zero, and J beats JA-shuffled on the bevacizumab stratum or overall.
  H5 supported if J >= X within the threshold (non-inferior) or better.
  If J fails to beat G and C: no dynamics information was detected in images at this scale, and
  that is reported as an evaluated negative result. No rescue tuning after scoring. The reserved
  cohort is opened only after a positive CV decision, and only once.
```

## Schedule (target: results by about December 8, writing until December 22)

| Days | Work |
|---|---|
| 1–2 | Move LUMIERE atlas data to the host; block endpoint and G; positive-control generator; MDE frozen |
| 3–4 | J and X training code, smoke test, positive control |
| 5–8 | 10 CV trainings (5 folds × 2 arms); readouts and scoring |
| 9–10 | Reserved-cohort confirmation if positive; figures |
| 11+ | Paper writing (evaluation framing with this as the world-model case study) |
