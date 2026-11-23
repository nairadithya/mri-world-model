# Review 1 of the ICWM 2027 first full draft (November 23, 2026)

Reviewed: `docs/paper-icwm-2027/paper.typ`, as built with `typst compile` (9 pages: main text pp. 1–8, references p. 8, appendix p. 9), figures from `make_figures.py`, bibliography `refs.yml`.
Checked against: `docs/retry-3-jepa-world-model/*.json`, `CONTROL.md`, `BRIEF.md`, `review_diagnostics/README.md`, `info/EXPERIMENTS.md`, `docs/retry-audit-2026-11-21/RETRY_AUDIT.md`.
Perspective: a skeptical area-7 ("benchmarks, datasets and evaluation") reviewer.

Overall: the arithmetic is very clean. Almost every number traces to a committed aggregate, and the figures are generated from the JSONs. The problems are mostly about **what is selected and how strongly it is stated**. In several places the draft is more confident than the record. Some results that cut against the narrative are left out, notably the linear-history signal in patients with a previous visit, and J2's change magnitude on the control. A reviewer who reads the repository will find these. Severity order: **Major** (fix before submission), **Moderate** (a reviewer will likely raise it), **Minor**.

---

## Major

### M1. Results that cut against the narrative are omitted (§5.2, §4, Discussion)
Two recorded results are missing, and both bear directly on the central claim that the gain is "not dynamics".
- **Linear history where a previous visit exists.** In amendment 18b, in the 87 patients with a previous visit, CH_pool − C_pool = **+0.005 [+0.002, +0.009]**, with its interval above zero. Amendment 14 found the same: CH − C = +0.007 [+0.003, +0.011], detection limit 0.006. This is the only *block-level* history signal ever detected, and the paper never mentions it. Its own record calls it "plausible ... not established" (CONTROL.md, 18b reading).
- **J2's change magnitude on the control.** On fold 4, J2's label-free predicted-change magnitude scores **0.736**, +0.169 [+0.067, +0.269] over G. That roughly matches the supervised PW (0.732), and on the tuning folds it beats PW (0.720 vs 0.699) (amendment 16). The paper says instead that J2 "does not locate the change" (§4, "Generic learners fail at cohort scale"). That sentence is true of J2's linear *readout* (0.687), but not of the model. For a world-model venue, this is the most relevant positive finding in the study.

**Fix.**
- In §5.2 *Attribution*, add: "In the 87 patients with a previous visit, linear history adds +0.005 [+0.002, +0.009] over C (detection limit about 0.006). This is a small, unreplicated history signal at the detection limit."
- Change the closing sentence of that paragraph to: "We detect no contribution from history or treatment above 0.007 overall. The measurable gain is a better nonlinear reading of the current scan."
- In §4, replace "it does not locate the change" with: "Its label-free predicted-change magnitude ranks future lesion blocks about as well as the supervised predictor (0.736 vs 0.732 on the held-out fold; no paired interval was saved). Its linear readout loses this (0.687), and neither beats CA."
- In Discussion, add J2's change magnitude to what held. Its collapse to 0.58 on real data is the interesting contrast.

### M2. The realized interval to the next scan is an input, which breaks the information cutoff (§2.2, §5)
The protocol claims to "fix an information cutoff". But every real-data arm takes the *realized* interval to the next scan as input (CONTROL.md, amendment 13: "all real-data results are conditional on when the next scan happened"). So do CA/CAX and the pair-level S and I. Clinically, an early rescan is often triggered by suspected progression, so the interval can leak the outcome. A methods reviewer will spot this at once, because the paper's own selling point is leakage control. The paper never mentions it.

**Fix.**
- State it in §2.2: "All arms receive the realized interval to the next scan. Results are therefore conditional on when the next scan happened. A rescan triggered by suspicion could leak outcome information."
- Add it to Limitations.
- If the S − I and I results are reported, note that I alone reaches 0.550 on the pair endpoint. That is a measure of how much timing alone carries.

### M3. "Persistence controls" are claimed but never reported (Abstract, §1 contribution 1, §2.2)
The abstract and contribution 1 say every model is "matched against current-scan and persistence controls". No persistence arm appears in any table or figure. On the block endpoint, persistence is degenerate: candidates are currently under 10% abnormal, so persistence predicts "no new abnormality" everywhere. On the pair endpoint, persistence is undefined. A reviewer will ask where the persistence numbers are.

**Fix.** Either define the persistence control for each endpoint and report it, or reword. For example: "Every model is matched against a readout of the current scan given the same inputs (the current-state control), and against a shuffled control that receives another patient's history or treatment. On these endpoints, persistence predicts no new abnormality, so the current-state control takes its place."

### M4. The sample-size claim is overstated and mixes runs (Abstract, §1, Table 3, Fig. 1, §4, Discussion)
- **The 232-pair comparison point comes from a different run.** Fig. 1 and Table 3 set "0.592 at 232 pairs" against "0.855 at 1,160". The 0.592 is amendment 14a. The learning curve's own 232-pair arm (amendment 14b, same curve, same configuration) scored **0.674**. CONTROL.md notes the 0.08 run-to-run difference. Using 0.592 makes the jump look larger.
- **The "pass" was never tested against the shuffled-action control.** §4 defines passing as requiring a win over the shuffled-action control, but CONTROL.md (14b caveats) says "The shuffled-action check was not part of (b)". So the 1,160-pair "pass" meets two of the three pass criteria.
- **"Five times more training pairs than the cohort has."** The ratio is 1,160 / 232 synthetic *training* pairs. MU has 311 pairs, so against the cohort the ratio is about 3.7×. The units also differ: synthetic pairs carry about 3 positive blocks and real pairs about 78, and the paper says so itself.
- **"Held-out fold".** Fold 4 was looked at four times (amendments 14a, 14b, 15 and 16; CONTROL.md says so explicitly). Calling it "held-out" without that note overstates its independence.

**Fix.**
- Plot both 232-pair points (0.592 and 0.674), or use 0.674 for the curve and give 0.592 as a separate run.
- Say "meets the CA and oracle-gain bars (the shuffled-action check was not run)".
- Replace "about five times more training pairs than the cohort has" with "about five times more synthetic training pairs (1,160 vs 232)".
- Add to the Fig. 1 caption: "Fold 4 was scored by four successive amendments, so it is a reused test fold."

### M5. Claims that "held" or are "real" rest on one development cohort with about twenty arm families (Discussion, §5.2)
- **"What held across the study".** This list includes the PC − C readout gain, "which holds in every subgroup". It was never replicated on another cohort, and Limitations correctly says "every real-data result is therefore exploratory". In the bevacizumab subgroup, PC − C = +0.008 **[−0.001, +0.016]**: the point estimate is positive, but the interval crosses zero.
- **The margin-label result.** The +0.016 margin-label result is presented as a strength. Yet BRIEF amendment 15 records that "post hoc review values on this label ... were seen before it was declared."
- **The cavity.** It is called "real" (§5.2 *Treatment*), but +0.004 is just under its own detection limit (0.005), on the same reused patients.

**Fix.**
- Rename "What held across the study" to "What is robust within this study". Split it into (a) measurement facts (audit defects, ceilings, failure-mode diagnostics) and (b) exploratory MU-only results.
- Write "PC − C is positive in point estimate in all six subgroups, and its interval is above zero in five".
- Add after the margin-label number: "(this label was declared after post hoc values on it had been seen)".
- Replace "which is real but far below the threshold" with "both intervals are above zero, but the effect is just under its detection limit (0.005) and far below the useful gain".

### M6. The headline pair-level history result is reported without its detection limit (§5.3, Abstract)
SH − S = +0.034 [+0.004, +0.065] has detection limit **0.044**. SH − SHs = +0.036 has limit 0.038. The 89-patient subset gain of +0.047 has limit 0.059. All three are below their own detection limits, and the record says this ("suggestive, not established"). The project's guardrails require stating the detection limit for every claim. The paper states it for the replications but not for the MU result being replicated.

**Fix.** "AUROC rises from 0.620 to 0.653: +0.034 [+0.004, +0.065], detection limit 0.044, and +0.036 [+0.010, +0.063] over shuffled history (limit 0.038). On the 89 patients with a previous visit, the gain is +0.047 (limit 0.059). Each estimate is below its own detection limit, so the result is suggestive." Also add the SAILOR transfer result (−0.018 [−0.057, +0.033], limit 0.064) to the replication list, for completeness.

### M7. The abstract contradicts the body on treatment (Abstract)
The abstract says "Treatment inputs never help." §5.2 says "the one treatment-derived input that helps is spatial", meaning the resection cavity, +0.004 with both intervals above zero.

**Fix.** "Pair-level treatment inputs never help. A spatial input, the resection-cavity map, adds +0.004 [+0.001, +0.008], below its detection limit and the useful gain."

### M8. Venue fit: world modeling is not yet central, and the area-7 contribution is not packaged as reusable (whole paper)
- **Little world-model content in the real-data results.** The only latent world model (J2) gets two sentences in §5. The best real-data results come from a nonlinear current-scan readout (PC) and a logistic regression on growth rate (SH), and neither is a world model. A reviewer may read this as a medical prediction benchmark with a world-model frame. The strongest world-model-specific material is M1's J2 magnitude result, the JEPA failure catalogue, and the J2 real-data collapse (0.578 change magnitude against 0.825 readout).
- **"JEPA-style" needs qualifying.** The encoder is frozen and J2 regresses changes in its fixed token space. There is no jointly trained encoder or EMA target in the final model. Say so plainly, or reviewers will say it.
- **The area-7 contribution needs an artifact.** As written, the protocol is a list of good practices: patient folds, bootstrap intervals, minimum detectable effects, inter-rater ceilings and positive controls. Each is standard on its own.
- **No related-work section.** There is none on tumor-growth prediction (biophysical and deep), on medical or longitudinal world models, or on persistence and copy baselines in video and weather forecasting. Area-7 reviewers will expect it.
- **No world-model-specific evaluation axes.** There are no multi-step rollouts, no counterfactual or action-conditioned consistency checks, and no calibration of PW's probabilities, although the framing promises a world model "with uncertainty".

**Fix.**
- **Recenter the paper.** Make the question "what does a world model of longitudinal MRI need, and what does the evaluation have to establish before a dynamics claim is believable?", and put the J2 results up front.
- **Release a benchmark package** and list it as a contribution: fold assignments for the public cohorts, candidate and label definitions, the scoring and bootstrap code, the synthetic control generator (`synth_v2.py`), and the reference arms G, C, CA, PC and PW. Check with the data terms which IDs can be released; SAILOR's cannot.
- **Add a related-work paragraph (about 0.3 page).** The main text ends about 1.3 pages under the limit, so there is room. Candidate areas are listed under R2. Do not cite from memory.
- **Report the calibration of PW**, if it is already in the aggregates. If not, say it was not evaluated.

### M9. The reserved cohort is never used, so no result is confirmed (Table 1 caption, Limitations)
The rule "open only if a model reaches its useful gain" means nothing in the paper is confirmatory. That includes the nulls and the PC − C gain, which the paper treats as its main positive finding. AGENTS.md says the reserved patients stay closed "until the paper's single final confirmation". The paper's own rule leaves them closed for good. For an evaluation paper, a pre-declared confirmation of the frozen headline contrasts would be a strong addition. Those contrasts are PC − C, PW − PC and J2 − C on the block endpoint, and SH − S on the pair endpoint. Detection limits at 40 patients would be roughly √(124/40) ≈ 1.8× larger, so about 0.012 for PW − PC. That is coarse, but it is still a direction check.

**Fix (a decision for the authors).** Either pre-declare a one-time confirmation of these contrasts on the 40 reserved patients and report it, or state in Limitations why the confirmation rule is asymmetric and that the nulls are therefore unconfirmed.

---

## Moderate

### Mo1. Numbers that do not match the record
| Location | Paper | Record | Fix |
|---|---|---|---|
| Table 2, row "Volume targets near segmentation noise" | "noise ÷ persistence change ≈ 1.0 for whole-lesion log volume (LUMIERE)" | RETRY_AUDIT §1c: 1.21 (whole) and 0.84 (enhancing) for log1p(mm³); 0.66 / 0.35 in log1p(mL) | "1.21 for whole-abnormality log volume in mm³ (0.66 in mL)" |
| Table 2, row "Baselines given less information than the model" | "persistence and current-state arms lacked timing" | RETRY_AUDIT D11 and §2: the *learned* arms never received the current volume, while persistence did. The defect is the reverse of what the row says. | Row: "Learned arms given less information than persistence" / "image and history readouts lacked the current volume that persistence used" / "matched information for all arms" |
| §2.1, orientation bullet | "correlates 0.90–0.98 with MU's as stored, against 0.79–0.81 when flipped", implied for every pooled cohort | True for UCSF (0.98 / 0.80 / 0.81) and SAILOR (0.90 / 0.79 / 0.81). LUMIERE needed an axis-1 flip: 0.78 / 0.83 after the flip, against 0.37 / 0.38 without it (CONTROL.md, amendment 17). | Add "LUMIERE was stored flipped front to back (0.37–0.38 as stored, 0.78–0.83 after flipping)." Also note that SAILOR's 0.90 vs 0.81 is a narrow margin. |
| Table 1 | MU patients "124 (+40 reserved)" | 125 patients enter the pair endpoint; 124 is the block-endpoint scoring count, which excludes one single-class patient (CONTROL.md, amendment 20) | "125 (+40 reserved)", with a footnote that the block endpoint scores 124 |
| Table 2 vs Table 1 | "290 of 312 MU pairs" vs 311 pairs | Both are in the record (312 aligned in amendment 12; 311 used from amendment 13 on) | Explain the dropped pair in one clause, or write "290 of 312 MU pairs (before one exclusion)" |
| Discussion, "Why copying wins" | "detection limits of 0.007 (block) and 0.03–0.05 (pair)" for "no learner" | The only learned pair-level arms are ΣPW − S (limit 0.091) and S+ΣPW − S (0.012). The 0.03–0.05 limits belong to linear history arms (SH) and image features (SI), not learners. | "at detection limits of 0.007 (block world models) and 0.012 (adding the block model's summed probabilities to current state)" |
| Table 3 and §4 | PW 0.592 (amendment 14a) | JSON 0.5925; CONTROL.md table says 0.593 | Fine per JSON; align CONTROL.md's rounding or say "0.59". See also M4. |
| Fig. 2b | SI 0.627 plotted beside S 0.620 | SI comes from a different S fit (inner-validated S = 0.631). SI − S = −0.005, yet the figure makes SI look 0.007 *above* S. | Plot amendment 23's S (0.631) beside SI as its own row, or drop SI from the ladder and keep only the contrast in Fig. 3b |

**Untraced** (not found in the record I checked; verify or cite the source):
- UCSF-ALPTDG "298 patients" (Table 1). The record gives 298 pairs only.
- "more than twenty pre-declared arm families" (Limitations). BRIEF calls one amendment "about the twentieth arm family", so this is roughly consistent; give the exact count.
- §2.1 "mean brain map" orientation statistic. The record reports mean FLAIR/T1 intensity maps; name what was correlated.

Everything else checked matches. That covers the abstract numbers; Table 1 except as noted above; the noise ceilings (0.896 [0.874, 0.917], 0.94, ρ 0.91, κ 0.65, LUMIERE 0.909); Table 3 symptoms; the control numbers (0.732, 0.687, 0.745, 0.855, 0.853, 0.991, 0.567, +0.11 [+0.05, +0.17], probe 0.94–0.96, 0.903, about 170 pairs, about 3 vs 78 positives); every §5 contrast and interval; the replication rows; §3's retry figures (0.7% [+0.03%, +1.4%], −1.3% [−3.8%, +0.9%], 4.6%, 91–93%); the audit's 9.7 / 16.8 mm, Dice 0.62 and 290/312; and the Appendix A outcomes.

### Mo2. The synthetic control is misdescribed (§4)
- **"A faint FLAIR cue".** The primary control v2 uses a **+2 SD** cue in **T2 and FLAIR** (BRIEF amendment 12; `synth_v2.py`). That is not faint; the faint (+0.5 SD) cue belonged to the earlier, abandoned control.
- **The lesion size is missing.** The appearing lesion is 12–16 mm in diameter.

**Fix.** "A +2 SD cue, 6–10 mm across, is planted in T2 and FLAIR 1–8 mm outside the lesion. If a synthetic action is on, a 12–16 mm lesion appears in the next scan 16 mm further out."

### Mo3. Shuffled-treatment and margin wording (§5.2, §5.3)
- **"Treatment again hurts (−0.031)".** On the pair endpoint, ST − STs = +0.002 [−0.045, +0.048], so real treatment does no worse than shuffled treatment. The harm comes from adding nine inputs at 311 pairs, not from treatment information. Write: "Adding treatment lowers AUROC (−0.031 [−0.063, −0.001]) but does no worse than another patient's treatment, which is consistent with overfitting nine inputs."
- **"PC recovers the gain".** PC − C is +0.007 against PW − C +0.009. Write "recovers most of the gain".

### Mo4. Overstated or unsupported mechanism statements
- **J2's real-data change magnitude.** §5.2 says it "carries no lesion signal on real data (0.58 AUROC), so it does not use its dynamics to locate change". CONTROL.md (18b correction) says that what the magnitude tracks was never measured, and that a near-zero predicted change would give the same score. Write: "Its predicted-change magnitude ranks real lesion blocks at 0.58, far below geometry (0.81), whereas on the control it reached 0.74. We did not measure what its predicted change tracks on real data."
- **"That gap bounds what any model predicting next-scan tokens could add" (§5.1).** It bounds what this linear PCA-16 readout of the true tokens adds. A nonlinear readout of true next tokens could add more. Write: "That gap is what a perfect token predictor would add through the same linear readout."
- **"The bottleneck is therefore the learner's inductive bias as much as the data" (§4).** This rests on one deterministic synthetic rule. Add "on this synthetic rule".

### Mo5. "Pre-registered" overstates the process (§2.2 *Process*)
The amendments are dated entries in a version-controlled brief, not a public registry. Some arms were added after related results were seen: amendment 18b's arms came after amendment 17's result, and the margin label after its post hoc values. Write: "Each experiment was declared as a dated amendment to a version-controlled brief before it ran. Where an amendment followed an earlier result, we say so." Disclose the two cases above in the appendix table.

### Mo6. The failure-mode catalogue needs positioning to count as a contribution (§1 contribution 2, Table 3)
- **Some modes are known.** EMA collapse and copy-last-frame equilibria are known failure modes in self-supervised learning and video prediction.
- **Some modes are self-inflicted.** The variance term was used with a frozen target, where it has no purpose, and the copy-contrastive loss was degenerate as specified. A reviewer may call these bugs rather than findings.
- **The contribution is the diagnostics.** Each mode came with a cheap measurement that exposed it: effective rank, distance to copying, generalization ratio, and the positive-control gap.

**Fix.**
- Present Table 3 as "diagnostics a world-model evaluation should run".
- Mark which modes are generic and which are design errors.
- Cite prior reports of collapse and copy baselines (see R2).
- Make the "Diagnostic" column the measurement and the "Fix" column the remedy, rather than merging them.

### Mo7. Pooled labels mix segmenters (§2.1, Table 1)
The four-cohort pool trains on HD-GLIO-AUTO labels for LUMIERE and expert masks elsewhere, and scores on MU's reviewed masks. The audit flagged cross-cohort label mismatch (D13). Mention it in Limitations as a possible reason pooling stopped helping.

---

## Minor (clarity, labels, self-containment)

### C1. Undefined or late-defined shorthand
A reader without the repository cannot follow these. Define each label at first use, in the text rather than only in figure labels, or replace it with a short descriptive name.

| Label | Problem | Suggested definition |
|---|---|---|
| G | First used in Fig. 1; never defined in the text | "geometry (G): distance to the lesion, local abnormality and lesion volume" (move §5.1's definition to §2.2) |
| C | Defined only in §5.1 | Define in §2.2 with G |
| CA | Means "C + action" on the control (§4), but in Fig. 3 and amendment 19 the real-data arm is "C + treatment + log interval" | Use CA only for the control, and call the real-data arms "C + treatment" and "C + treatment × distance" |
| CAX, CK | Appear in Fig. 3 only; CK is never mentioned in the text | Spell out in the figure labels ("C + treatment × distance", "C + cavity"), or define them in §5.2 |
| PC, PW | PC is first used in the Fig. 2 caption, before its §5.2 definition; neither name explains itself | Define both in §4/§2.2: "PW: the network with history and treatment; PC: the same network with current scan only" |
| J, J2 | J2 first appears in Table 3, and the text never says what J2 is | "J2: J with a change-weighted loss, frozen target, 16-d input, flips and shifts and AUROC-based checkpoint selection" |
| X | Introduced, then never reported | Drop it, or state its outcome in one clause |
| S, I, SH, ST, SI, ΣPW | Defined only as figure labels | Define in §5.3. In particular, say what "current state" S contains: current lesion volumes and timing (per amendment 23) |
| EMA, κ, MNI2009c, FiLM | EMA, κ and MNI2009c undefined | "exponential-moving-average (EMA) target", "Cohen's κ", "the MNI ICBM 2009c template" |
| "amendment 20 / 23" in the Fig. 2 caption | Refers to the appendix from the main text | Say "fixed regularization" / "inner-validated regularization" without amendment numbers |

### C2. Figure-specific issues
- **Fig. 1.** Does not show the second pass criterion (half the oracle's gain over G, here 0.779) or that the shuffled-action check is missing for the 1,160 and 2,320 points. Add a second dashed line, or a note in the caption.
- **Fig. 2.**
  - The 95% interval is shown for the block ceiling but not the pair ceiling. Add it, or say in the caption that no interval was computed.
  - The value labels sit above the points and crowd the next row; the 0.825 and 0.831 labels nearly touch. Put the labels to the right of the points.
- **Fig. 3.**
  - The caption doesn't say what black means. Add "black: interval includes zero".
  - The title "Real-data contrasts on MU" covers rows that are LUMIERE and SAILOR. Write "on MU, plus within-cohort replications on LUMIERE and SAILOR".
  - "Adding UCSF + SAILOR (PW)" is a data contrast, not an input contrast. Separate it with a rule or move it into the text.
  - The ΣPW − S detection-limit tick at 0.091 stretches the axis. Consider clipping it with an arrow.
- **Table 3.** "Diagnostic and fix" mixes two things (see Mo6). In the "Data-limited learner" row, the fix "inductive bias or more data" was not applied "to the next round", which contradicts the caption.

### C3. Wording and framing
- **Title.** "A world model of the brain" overreaches: the model predicts new abnormality near a glioma. Consider "When does a world model of glioma MRI beat the current scan?"
- **"Four public cohorts" (Abstract, §1).** SAILOR is controlled-access. Write "four research cohorts (three public, one controlled-access)".
- **"1,214 scan pairs" (Abstract).** Only MU's 311 pairs are scored; the rest are used for training and replication. Say so.
- **"Generic learners fail at cohort scale" (§4).** The tuning-fold rule-aware readout (0.903) is compared with fold-4 numbers. Say which split each number is from.
- **The rendered PDF heading reads "Bibliography".** The usual heading is "References".
- **Data release (Appendix A).** "In the project repository" gives no URL. For single-blind review, give the URL, or say that one will be provided.
- **Possible spare text.** Repeating the audit numbers in both §1 and Table 2 is redundant.

---

## References (`refs.yml`)

### R1. Entries marked "verify", plus rendering problems
| Key | Problem | What to check |
|---|---|---|
| `muglioma` | Marked "verify"; no authors; the title carries a note inside it ("verify citation"), which prints in the PDF | The TCIA collection page's required citation and DOI, and any data descriptor paper |
| `fields2024ucsf` | Marked "verify title, authors and venue"; the note prints in the PDF; no venue | The TCIA page and data descriptor (journal, volume, DOI) |
| `sailor` | Marked "verify"; no authors; the note prints | The EBRAINS dataset page's citation and DOI, and the data descriptor if one exists |
| `wald2025openmind` | Marked "verify"; the note prints; no venue or arXiv ID | Final venue and identifier for the OpenMind paper |
| `ha2018world`, `bardes2024vjepa` | The arXiv IDs are in `refs.yml` but do **not** render under the IEEE style ("D. Ha and J. Schmidhuber, 'World Models,' 2018.") | Render them explicitly (e.g., `parent: {type: repository, title: arXiv}` or a `url`). Check whether V-JEPA should cite a later venue version. |
| `lecun2022path` | Renders with no venue ("OpenReview" is dropped) | Add the OpenReview URL and version |
| `assran2023ijepa`, `bardes2024vjepa`, `suter2022lumiere`, `brandsma2008…`, `wen2010rano` | "and others" renders literally ("M. Assran and others") | List the full authors, or use the "et al." form your style needs; add volume, pages and DOI |
| all journal entries | No volume, pages or DOI | Add from the publisher pages |

The titles, years and venues of the following match my knowledge, but check them against the source before submission: `kickingereder2019automated` (Lancet Oncology 2019), `swanson2000quantitative` (Cell Proliferation 2000), `brandsma2008pseudoprogression` (Lancet Oncology 2008), `wen2010rano` (JCO 2010), `suter2022lumiere` (Scientific Data 2022), `assran2023ijepa` (CVPR 2023). I did not invent any details; anything not listed above is unchecked.

### R2. Citations that look missing
These tools and ideas are used or named in the paper but not cited. Source each entry from the original paper; do not cite from memory.
- **Feature-wise modulation (FiLM).** Used in §4.
- **The ResEnc-L / nnU-Net architecture.** The encoder backbone (§2.1).
- **The variance regularizer** (VICReg-style) and the **EMA target** (BYOL-style). Both are behind failure modes in Table 3.
- **The second segmenters.** DeepBraTumIA and ONCOHabitats supply the LUMIERE and SAILOR κ values (§5.3) but are not named or cited.
- **The patient bootstrap and the "2.8 × SE" detection-limit convention.** A statistics reference.
- **The MNI ICBM 2009c template.**
- **Related work for M8:**
  - longitudinal tumor-growth prediction, both biophysical and deep;
  - persistence and copy baselines in video or weather forecasting;
  - noise ceilings from inter-rater agreement;
  - positive controls and synthetic-injection checks in medical imaging evaluation.

---

## Summary: top five issues

1. **Selective reporting (M1).** Two results that bear on the main claim are missing. Linear history helps in patients with a previous visit (+0.005 [+0.002, +0.009]). J2's label-free change magnitude matches the supervised predictor on the control (0.736 vs 0.732), although the text says J2 "does not locate the change". Both must appear.
2. **Leakage and missing controls (M2, M3).** The realized interval to the next scan is an input to every real-data arm, which undercuts the information-cutoff claim. The "persistence controls" the abstract promises are never reported.
3. **The sample-size story is overstated (M4).** The comparison uses a 232-pair run that is not on the learning curve (0.592 instead of 0.674). The 1,160-pair "pass" never ran the shuffled-action check. "Five times the cohort" compares synthetic training pairs with real pairs. The "held-out" fold was looked at four times.
4. **Development-set results are stated as established (M5, M6, M7).** The "what held" list, "holds in every subgroup", the "real" cavity effect, and the pair-level +0.034 are all reported without its 0.044 detection limit. The abstract also says treatment "never helps", which contradicts the cavity result. Restate each with its detection limit and as exploratory.
5. **Venue fit (M8, M9).** World modeling is not yet central to the real-data story. There is no related work, and the protocol is not packaged as a reusable benchmark. The reserved cohort is never used, so nothing is confirmed. Recentering on J2, releasing the scoring package and control generator, and deciding whether to run a one-time confirmation would address most of this.
