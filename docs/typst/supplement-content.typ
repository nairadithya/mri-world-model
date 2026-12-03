= Frozen-state forecasting: scores
<frozen-state-forecasting-scores>
#image("figures/insert_history_scores.pdf", width: 100%)

#strong[Fig. S1A: Frozen-state MRI forecasts and their controls.] CRPS scores next-visit distributions of three automated compartment log-volumes on 75 pairs from 18 reused LUMIERE development patients. Lower is better. Scores average fitted-seed scores, then observations within patients, then patients equally. Points show descriptive means; paired uncertainty is shown in Fig. S1B on the next page.

Latest-only omits earlier MRI maps while retaining past timing and availability information. Decoded-state persistence copies MRI-derived volumes, not measured mask volumes. Pooled history removes spatial detail from earlier maps. Ridge dynamics and empirical change provide simpler forecast controls. These are the frozen-history comparisons discussed in Section 7.4.

#pagebreak()

= Frozen-state forecasting: paired comparisons
<frozen-state-forecasting-paired-comparisons>
#image("figures/insert_history_contrasts.pdf", width: 100%)

#strong[Fig. S1B: MRI history minus each control.] Points are paired patient-uniform CRPS differences on the log1p(mm³) scale. Bars are two-sided 99% patient-bootstrap intervals from 10,000 draws, adjusted for the five primary comparisons. Negative values favour MRI history; the dashed line marks zero difference. The cohort and aggregation are the same as in Fig. S1A.

Every interval spans zero. The small differences in point scores therefore do not establish an added history benefit, superiority over the other controls, or equivalence. Automated targets and reused development patients limit the scope of these comparisons.

#pagebreak()

= Nonempty-core uncertainty: coverage
<nonempty-core-uncertainty-coverage>
#image("figures/insert_core_coverage.pdf", width: 100%)

#strong[Fig. S2A: Coverage of nominal 90% core-volume intervals.] The cavity-supervised spatial current-only forecaster and its scalar control are evaluated on the same MU selection targets with nonempty reference core: 21 targets from 15 patients at 12 weeks and 12 targets from eight patients at 24 weeks. Points are patient-averaged coverage; the dashed line marks the nominal 90% level. No sampling intervals are shown.

The spatial model covers 6.7% and 0% of outcomes at the two horizons, compared with 93.3% and 100% for the scalar control. Coverage must be read alongside interval width in Fig. S2B. These are reused development results from the cavity-state forecasting comparison in Section 7.6, not independent calibration evidence.

#pagebreak()

= Nonempty-core uncertainty: interval width
<nonempty-core-uncertainty-interval-width>
#image("figures/insert_core_width.pdf", width: 100%)

#strong[Fig. S2B: Width of the nominal 90% core-volume intervals.] Points show patient-averaged interval width in mL for the same models and nonempty-core subsets as Fig. S2A. No sampling intervals are shown. The spatial current-only intervals average approximately 0.35 mL at both horizons, while the scalar intervals average 5.13 mL at 12 weeks and 7.60 mL at 24 weeks.

Narrow intervals alone do not establish useful uncertainty: the spatial intervals have very low coverage. The scalar control's higher coverage accompanies wider intervals. The two panels separate how often the intervals contain the reference volume from how much volume range they admit; neither measure alone establishes forecast quality.
