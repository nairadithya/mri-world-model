// Content ported verbatim from the corresponding LaTeX chapter.
#import "../content-helpers.typ": report-cite

= System testing
<ch:testing>
We test the path from source masks and MRI inputs through model updates to reported scores, using synthetic cases, short real-data runs and independent scoring of saved predictions.

== Preserving geometry and physical volume
<preserving-geometry-and-physical-volume>
Geometry tests cover axis flips, translations, anisotropic voxels and mismatched MRI-sequence grids. The loader checks finite image values and valid mask labels before measurement. Masks are aligned using their source and MRI transforms: resizing them independently as arrays can place otherwise valid labels in the wrong anatomical location.

Correct alignment alone does not preserve volume: coarse nearest-neighbour sampling can discard small labelled regions. Across 322 inspected visits, coarse counting erased 605 of 7,728 regional compartment measurements. Among 5,784 regional changes, 102 reversed direction relative to source-volume aggregation (Figure~#ref(<fig:6.1>, supplement: none)). A forecast trained on those targets could learn sampling effects rather than anatomical change.

#figure(
  [#image("../figures/figure_6_1.png", width: 100%)],
  caption: [Regional target discrepancies across 322 visits. Each bar divides the number of affected region-compartment measurements or changes by all corresponding comparisons in that partition. Counts are printed beside the bars. These pooled counts describe the inspected cohort, with no sampling interval.],
) <fig:6.1>
Tests require the regional and out-of-field volumes described in Chapter~#ref(<ch:implementation>, supplement: none) to conserve the source total, preserve exact zeros for empty masks, and reject invalid labels. Independent extraction reproduced the regional volumes for all 322 visits. The targets retain physical units and visit order, and the regional regressions use newly fitted normalizers.

== Enforcing the prediction cutoff
<enforcing-the-prediction-cutoff>
Chronology checks preserve LUMIERE visit order using week bins and within-week suffixes. Forecast pairs refer to the original visit sequence, so removing an unusable intermediate scan cannot silently redefine the next visit. MU pairs require complete, increasing scan times.

Future-field and held-out-outcome perturbations test whether excluded information affects the predictor (Table~#ref(<tab:6.1>, supplement: none)). These assertions address failures found during development: an earlier forecasting path admitted later-visit images, masks and interval features, and a clinical loader included eventual survival. The affected forecasting gains were withdrawn, and survival is excluded from default clinical inputs.

#figure(
table(
columns: 2,
table.header([#strong[Test case]],
[#strong[Expected behaviour]]),
[Padding and availability],
[Adding masked padding leaves the prediction unchanged; malformed availability flags are rejected.],
[Forward and backward pass],
[Outputs, losses and gradients remain finite; the intended trainable parameters receive gradients.],
[Frozen components],
[Frozen decoder or encoder parameters remain unchanged while gradients can reach the trainable predictor.],
[Checkpoint round trip],
[Saving and restoring the model reproduces its predictions and optimizer state.],
[Known metric fixture],
[CRPS agrees with a known analytic case; patient weighting matches an explicitly calculated result.],
[Future-input perturbation],
[Changing excluded future fields cannot alter the constructed forecast inputs or prediction.],
[Held-out-target perturbation],
[Changing held-out outcomes does not alter a fitted prediction or fitted model parameters.]
),
kind: table,
caption: [Assertions used to test model behaviour and the information available at prediction time.],
) <tab:6.1>
== Exercising training and saved states
<exercising-training-and-saved-states>
Short real-data checks apply the component assertions in Table~#ref(<tab:6.1>, supplement: none) to one or two batches, from loading through a training update and checkpoint restoration. For FLAIR forecasting, replacing earlier images can change history predictions while leaving latest-only predictions fixed. Replacing withheld current FLAIR leaves the completion path unchanged.

When a model improves little, fitting a few fixed examples helps distinguish a fitting problem from poor generalisation. The FLAIR diagnostics use two patients for this purpose. A direct spatial-code diagnostic also bypasses the image encoder by optimising its output codes. Chapter~#ref(<ch:results>, supplement: none) relates these fitting results to the completion and forecasting errors.

Acquisition tests verify that unavailable images cannot enter the observed state and that reveal order leaves set fusion unchanged. Reloading a saved state reproduces its outputs; six inspected maps also reproduced their displayed native volumes.

== Scoring and reproducing predictions
<scoring-and-reproducing-predictions>
Two latent comparisons mixed representation spaces, and their claimed 2.7-fold improvement was withdrawn after a same-space calculation. The representation-forecast ratios in Section~#ref(<sec:initial-results>, supplement: none) use patient-uniform errors for both the predictor and persistence, correcting an earlier mixture of pair-weighted ratios and patient-uniform absolute errors.

Beyond the metric fixtures in Table~#ref(<tab:6.1>, supplement: none), tests cover empty targets and distinguish averaging seed scores from scoring an ensemble prediction. Reproduction restores parameters and normalizers, reconstructs predictions, and recalculates patient errors and paired intervals (Table~#ref(<tab:6.2>, supplement: none)).

#figure(
table(
columns: 2,
table.header([#strong[Comparison]],
[#strong[Verification]]),
[FLAIR completion and forecasting],
[Ninety complete prediction archives replayed exactly. Independent calculations reproduced the five primary contrasts and intervals, including tokens, normalizers, controls and scoring fields.],
[LUMIERE regional history],
[Thirty prediction arrays replayed exactly. Reconstruction covered 582 uses of measurements from 270 distinct visits. Three ridge solutions and selected penalties matched independent calculations.],
[MU measured history],
[Independent source-array counting reproduced volumes for 479 complete development visits. Nineteen prediction arrays, three selected ridge solutions and patient-bootstrap contrasts were checked.],
[Sequence addition],
[Nine selected checkpoints reproduced all 14,249 numerical assessment values.],
[Structured forecasting],
[Independent aggregation of 259 target records agreed within $1.5 times 10^(- 14)$. Anatomy and image outputs replayed exactly for four inspected forecast pairs.]
),
kind: table,
caption: [Reconstruction of saved outputs and independent calculations of measurements and scores.],
) <tab:6.2>
Resolution and intensity perturbations test sensitivity to the image input. Their interpretation depends on preprocessing: nonzero intensity standardisation can largely cancel an affine intensity change. A fixed reduction in resolution tests the frozen-history predictor's dependence on image detail.

#pagebreak(weak: true)

== Numerical stability and uncertainty
<numerical-stability-and-uncertainty>
The likelihood calculation must retain gradients for unlikely true labels. Taking a logarithm after flooring tissue probabilities gives zero gradient below the floor. Stable log-softmax and log-sum-exp calculations restore those gradients; the correction leaves saved-model inference outputs unchanged.

For equally weighted predictive samples, quantiles are computed from exact ranks. This avoids floating-point errors in cumulative weights selecting the wrong interval endpoint. The corrected calculation changes some conditional interval widths, while coverage and the quantity-model conclusions remain unchanged.

All 116 Gaussian family/target sample sets replayed exactly. We also compare their saved 64-sample estimates with deterministic scores from the fitted quantity distributions: exact replay does not ensure that a small sample approximates a heavy-tailed distribution well. Chapter~#ref(<ch:results>, supplement: none) reports the effect on forecast performance.
