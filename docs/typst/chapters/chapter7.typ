// Content ported verbatim from the corresponding LaTeX chapter.
#import "../content-helpers.typ": report-cite

= Results and analysis
<ch:results>
Thus, volume / mask prediction, sequence completion and high resolution spatial features improve several current-state readouts. Improvements in forecasting are significantly more bounded. The comparisons we performed did not establish a useful contribution from history.

== Current anatomy and observed change
<current-anatomy-and-observed-change>
The densely supervised spatial pipeline reduced LUMIERE current volume MAE from 1.5 to 1.11 log1p($m m^3$). The spatial encoder received mask and volume data directly while the fixed encoder received a scalar volume. This reduction in error is only in-domain. When we evaluated this model on SAILOR, the spatial model scored 2.24 against 2.11 with a constant predictor.

#figure(
  [#image("../figures/added_anatomy_transfer.pdf", width: 100%)],
  caption: [Current-volume MAE differences on 149 LUMIERE visits (26 patients) and 269 SAILOR visits (27 patients), against each named comparator. Points average three seed scores; bars are ordinary 95% patient-bootstrap intervals. Negative differences favour the spatial model. LUMIERE compares dense mask-and-volume supervision with a fixed encoder trained with scalar-volume supervision; SAILOR compares the transferred spatial model with a source-trained mean. The comparators differ, and the LUMIERE contrast does not isolate architecture from supervision. Automated anatomical targets and reused development cohorts limit interpretation.],
) <fig:anatomy-transfer>

Pretrained initialization improved Dice over a random encoder although overlap in general remained low (Figure~#ref(<fig:readout-results>, supplement: none)A).

When given two observed scans, the change-balanced model's trained head estimated tissue change more accurately than the whole-grid-trained model's head. However, a separate test using frozen features and matched simple readouts did not establish a clear improvement. This experiment measured change between available scans, not prediction of a future scan.

== Accounting for postoperative cavity
<accounting-for-postoperative-cavity>
On MU, cavity supervision improved lesion overlap and reduced confusion between cavity and tumour core, though the model still tended to predict cavities even when there were none.

#figure(
  [#image("../figures/updated_cavity.pdf", width: 100%)],
  caption: [Cavity model versus baseline on reused selection data.],
) <fig:cavity>
On LUMIERE, the conditional readout retained lesion overlap, but the native five-category readout agreed less well with available labels. LUMIERE has no cavity reference. Missing-FLAIR error also increased, so the MU anatomical gain comes with a cross-dataset and cross-task tradeoff.

== Completing missing MRI
<completing-missing-mri>
Additional sequences improved current-FLAIR completion, particularly T2, with adjusted intervals favouring each addition (Figure~#ref(<fig:completion>, supplement: none)A). Higher-resolution spatial features also improved completion (panel B). The panels compare different models and do not represent successive improvements.

#figure(
  [#image("../figures/updated_completion.pdf", width: 100%)],
  caption: [FLAIR completion on reused LUMIERE development patients. Negative differences favour the added input or enabled spatial path. Panel A shows adjusted 98.75% paired patient-bootstrap intervals from the sequence-addition study; panel B shows 95% intervals from the spatial-feature study. Each comparison averages three seed scores over 18 patients. Lesion scoring uses 112 visits; nonlesion scoring uses 116. The two panels have independent scales.],
) <fig:completion>
Frozen features retained useful anatomical information, but the compact state did not preserve the full completion predictor's performance. For segmentation, the learned state outperformed random features but remained behind direct-image adaptation, exceeding the prespecified retention margin. The full representation also required substantial storage: 334.75 MiB per visit, or 4.05 times the Float32 input payload.

#figure(
  [#image("../figures/added_frozen_segmentation.pdf", width: 100%)],
  caption: [Frozen-state segmentation on 116 LUMIERE visits from 18 reused development patients. Panel A shows patient-uniform Dice averaged across three seeds. Panel B shows paired differences with two-sided 95% patient-bootstrap intervals from 20,000 draws. Higher differences favour the learned state. The dashed -0.05 Dice retention margin applies to learned minus direct; zero is the learned-minus-random threshold. Learned features beat random features, but the entire direct-image contrast interval falls below the retention margin. Targets are automated masks.],
) <fig:frozen-segmentation>

== Forecasting anatomical measurements
<sec:initial-results>
In the representation-forecast comparison, current-scan, mean-history and JEPA next-visit volume-error ratios relative to measured persistence were 1.325, 1.377 and 1.393 on LUMIERE. On SAILOR they were 3.374, 5.235 and 2.883. MRI models estimate anatomy from images, whereas persistence receives current mask measurements. These ratios therefore include the cost of estimating the current state. The matched history comparisons below test the additional value of earlier visits.

The frozen-history study compared history with latest-only MRI using the same past timing and availability information. On 75 pairs from 18 LUMIERE patients, history minus latest-only CRPS was +0.003 log1p(mm³), with an adjusted 99% interval of \[-0.047, +0.052\]. The joint-training study allowed forecast gradients into the encoder; current-state MAE rose from 1.473 to 1.540 in the history arm. The supplied-horizon study provided the realised follow-up interval and obtained a 0.05% history CRPS reduction, below its fixed 5% criterion.

#figure(
  [#image("../figures/added_frozen_history.pdf", width: 100%)],
  caption: [Frozen-state next-visit forecasts on 75 pairs from 18 reused LUMIERE development patients, using three automated compartment log-volumes. Panel A shows descriptive CRPS means; panel B shows MRI history minus each control with paired 99% patient-bootstrap intervals from 10,000 draws, adjusted for five comparisons. Scores average fitted-seed scores, observations within patients, then patients equally. Negative differences favour history. Latest-only retains past timing and availability; decoded-state persistence copies MRI-derived volumes. Every paired interval spans zero, leaving added history benefit unestablished.],
) <fig:frozen-history>

Adding recorded treatment status to MRI history gives a further test of the available context, using 242 SAILOR pairs from 27 patients. The CRPS difference was +0.001 \[-0.081, +0.082\], using a 99% patient-bootstrap interval. The input was a coarse per-session status category whose prospective availability was unverified.

Supplying measured current anatomy removes the encoder's estimation error from the numerical forecast. With the retrospective interval also supplied, current-only CRPS was 1.007 against persistence at 1.120 on 253 pairs from 48 LUMIERE patients. The paired difference was -0.113 \[-0.196, -0.031\], using an adjusted 97.5% interval. History reduced the point score by another 2.21%, with an interval spanning zero. Transferred unchanged to 215 SAILOR pairs from 27 patients, current-only scored 1.020 against persistence at 0.867.

#figure(
  [#image("../figures/added_measured_transfer.pdf", width: 100%)],
  caption: [Forecasting from measured current anatomy with the retrospective realised interval supplied. Panels show current-only minus persistence and history minus current-only CRPS on a shared scale; negative values favour the first method. Bars are adjusted 97.5% paired patient-bootstrap intervals. LUMIERE uses 253 pairs from 48 patients and averages scores across two repeated patient partitions; locked SAILOR transfer uses 215 pairs from 27 patients. These are reused developmental cohorts. The in-domain current-state gain does not establish added history benefit or successful transfer.],
) <fig:measured-transfer>

Regional forecasts favour persistence in both cohorts (Figure~#ref(<fig:regional-results>, supplement: none)). On MU, history reduced error on nonempty cells but increased it on empty cells. Both cohorts selected the strongest ridge penalty and a zero trend coefficient.

#figure(
  [#image("../figures/results_regional.pdf", width: 100%)],
  caption: [Patient-averaged regional MAE on LUMIERE (30 pairs from eight patients; three automated compartments) and MU (33 triples from 18 development patients; four reviewed compartments including cavity). Panel A shows point scores; panel B shows history minus persistence with multiplicity-adjusted paired patient-bootstrap intervals. Lower error is better.],
) <fig:regional-results>
== History in image prediction
<history-in-image-prediction>
Completion adaptation improved recovery of current FLAIR but did not establish a forecasting benefit (Figure~#ref(<fig:future-flair>, supplement: none)). Two-patient and direct spatial-code fitting diagnostics also fell below their prespecified criteria. Smoothing persistence reduced intensity MAE, showing that this metric can reward reduced image detail.

#figure(
  [#image("../figures/results_future_flair.pdf", width: 100%)],
  caption: [Patient-averaged MAE contrasts for completion adaptation and forecasting on LUMIERE. Current completion uses 60 visits from 13 patients; future prediction uses 45 pairs from ten patients. Points are differences and bars are multiplicity-adjusted paired patient-bootstrap intervals. Negative differences favour the first named method.],
) <fig:future-flair>
An earlier scan also showed no clear improvement in current-FLAIR completion over current-only or donor-history controls (Figure~#ref(<fig:history-completion>, supplement: none)). Genuine history increased local gradient error, while the learned models beat registered previous-FLAIR persistence.

#figure(
  [#image("../figures/results_history_completion.pdf", width: 100%)],
  caption: [Current-FLAIR completion on 64 visits from 18 LUMIERE patients, averaged over three seeds. Panel A shows lesion MAE point scores; panel B shows genuine-history minus control gradient MAE with paired 95% patient-bootstrap intervals. Higher differences indicate worse gradient error.],
) <fig:history-completion>
== Structured forecasts at 12 and 24 weeks
<structured-forecasts-at-12-and-24-weeks>
The structured-forecast evaluation contains 259 targets across the two cohorts and horizons. Figure~#ref(<fig:structured>, supplement: none) compares segmentation scores and isolates the contribution of history.

#figure(
  [#image("../figures/updated_forecast.pdf", width: 100%)],
  caption: [Structured forecast Dice on reused selection patients. Higher is better. Panel A shows point scores for the weighted scenario-vote maps. Panel B shows history minus current-only with unadjusted 95% paired patient-bootstrap intervals. LUMIERE has 112 targets/16 patients at 12 weeks and 89/15 at 24; MU has 36/18 and 22/13. Patients can contribute at both horizons.],
) <fig:structured>
History reduced Dice on LUMIERE, while MU differences were smaller and less consistent. It also had higher volume MAE in every cohort and horizon group; the volume-CRPS contrasts had intervals spanning zero.

Much of the MU aggregate Dice gain over persistence came from empty core compartments (Figure~#ref(<fig:forecast-attribution>, supplement: none)). On targets whose core remained present, current-only Dice was lower than persistence; its paired 95% interval also favoured persistence.

#figure(
  [#image("../figures/updated_forecast_attribution.pdf", width: 100%)],
  caption: [Current-only minus model-persistence Dice on 22 MU 24-week targets from 13 reused selection patients. The first three points are contributions to the original patient-weighted, three-compartment aggregate, not within-group Dice differences. Other compartments combine compartments 1 and 3. The square is the overall difference. Values are in percentage points; points are descriptive estimates without intervals. Rounded contributions may not sum exactly to the rounded overall difference.],
) <fig:forecast-attribution>
Current-only prediction improved FLAIR-abnormality Dice over persistence, including in a subset with substantial volume change. This is a post-hoc development finding on 22 targets and requires independent confirmation.

Using the cavity-supervised observation state gives another current-only forecast comparison. At 24 weeks, original-three-compartment Dice increased from persistence's 0.2488 to 0.3760, while nonempty-core Dice fell from 0.1361 to 0.0123. Four-compartment volume CRPS improved from 16.4198 to 13.5597 mL; the scalar control scored 13.6599. Nonempty-core nominal 90% coverage was 6.7% at 12 weeks and 0% at 24 weeks. The scalar control covered 93.3% and 100%, with wider intervals. The aggregate Dice gain therefore does not establish reliable recovery of nonempty core or calibrated uncertainty about its amount.

#figure(
  [#image("../figures/added_core_uncertainty.pdf", width: 100%)],
  caption: [Nominal 90% core-volume intervals from the cavity-supervised spatial current-only forecaster and its scalar control, on the same nonempty-core MU selection subsets: 21 targets from 15 patients at 12 weeks and 12 targets from eight patients at 24 weeks. Panel A shows patient-averaged coverage; the dashed line marks 90%. Panel B shows patient-averaged width in mL. Points are descriptive estimates without sampling intervals. The spatial model produces narrow intervals with very low coverage; these reused development results do not establish independent calibration.],
) <fig:core-uncertainty>

== Predicting compartment quantities
<predicting-compartment-quantities>
A small sample from the heavy-tailed quantity distributions changed the apparent model ranking. Exact scores showed that neither fitted distribution beat its scalar CRPS control (Figure~#ref(<fig:quantity-scores>, supplement: none)).

#figure(
  [#image("../figures/results_quantities.pdf", width: 100%)],
  caption: [Nonempty-core forecasts at 24 weeks on 12 MU selection targets from eight patients. Panel A compares MAE from 64-sample and exact fitted-distribution means, with persistence as reference. Panel B shows exact CRPS and the scalar-distribution control. Points are descriptive scores; no intervals are shown.],
) <fig:quantity-scores>
The prespecified criteria required mean-volume error no worse than persistence and CRPS no worse than the scalar-distribution control at each horizon. Across 24 fits with different populations and input combinations, no configuration met both conditions for both the selected seed and the three-seed average. Coverage of nonempty core was also poor. Regularized scalar and PCA-MRI models likewise failed these criteria.

== Choosing MRI sequences
<choosing-mri-sequences>
On all 48 MU visits from 16 development patients, fixed, direct and JEPA acquisition policies chose T1, then CT1, then FLAIR. All scored 0.62525 on anatomy utility averaged after observing two and three sequences, leaving no observed advantage for either learned policy. Oracle utility was 0.62709, a gain of 0.00184 \[0.00010, 0.00410\] under this observer and offline reveal task.

The new observer improved missing-FLAIR completion across all fixed input panels (Figure~#ref(<fig:acquisition>, supplement: none)).

All-four-sequence anatomy Dice fell from 0.71769 to 0.67177, a difference of -0.04592 \[-0.07020, -0.02220\]. The interval crossed the -0.05 retention margin. Empty-core false-positive volume increased from 1.179 to 1.976 mL, and empty-cavity false positives increased from 4.516 to 8.908 mL. Thus, completion improved at the cost of anatomical agreement. The full four-sequence state occupies 16.09 GB; encoding averaged 12.84 seconds and the shared anatomy/image readout 1.58 seconds, limiting its practicality.

#figure(
  [#image("../figures/expanded_acquisition.pdf", width: 100%)],
  caption: [Lesion-region MAE differences in standardised intensity units on 48 MU visits from 16 development patients. Negative values favour the acquisition observer. Bars are paired 95% patient-bootstrap intervals. The reference observer was trained on a broader population. Panel A shows these completion contrasts. Panel B shows the all-four-sequence anatomy Dice difference on the same cohort with its paired 95% interval; higher is better. The dashed -0.05 retention margin is crossed by the interval, so anatomical retention is not established. The dotted lines mark zero; the panels have different metrics and scales.],
) <fig:acquisition>
== What predictive learning retains
<what-predictive-learning-retains>
All declared clinical-classification objective contrasts had adjusted intervals spanning zero, providing no clear benefit of JEPA over direct adaptation (Figure~#ref(<fig:readout-results>, supplement: none)B).

#figure(
  [#image("../figures/results_readouts.pdf", width: 100%)],
  caption: [Independent development comparisons. Panel A shows mean Dice across two matched seeds on 60 visits from 13 reused LUMIERE patients; the paired pretrained-minus-random difference has an adjusted 97.5% patient-bootstrap interval of \[0.020, 0.059\]. Panel B shows mean calibrated log loss across two seeds on ten patients; the prevalence control uses fitting data. Points are descriptive scores.],
) <fig:readout-results>
The shape-and-activity simulator makes the distinction between retained factors explicit. Predictive representations recover ellipse axes with normalised mean-squared error near 0.02, while the local activity factor remains poorly recovered, with a Brier score near 0.25. Direct factor supervision achieves activity Brier 0.10890 and 85.35% accuracy. A predictive objective alone does not ensure that a readout can recover every quantity needed for a downstream task.
