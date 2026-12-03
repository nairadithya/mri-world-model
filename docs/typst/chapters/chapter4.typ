// Content ported verbatim from the corresponding LaTeX chapter.
#import "../content-helpers.typ": report-cite

= System design
<ch:design>
== Representing the patient state
<representing-the-patient-state>
We attempt methods that learn a patient state that allows us to connect our MRI scans to anatomical predictions. The patient state needs to retain enough information about the current anatomy such that the temporal model can use it to enrich its context while making future anatomy observations.

We decouple the problem into two forms: 1. Fitting small models on the learned latents to estimate anatomical features 2. Forecasting future tests

The JEPA model encodes each visit into a latent vector and predicts the latents of a later visit. We then fit models that map these latents into compartment volumes. A later experiment involving spatial models retained feature maps and decoded masks along with volumes. We carried this out while giving the decoder direct access to spatial information.

Figure~#ref(<fig:4.1>, supplement: none) shows how the two learned latents connect observed MRI to future targets.

#figure(
  [#image("../figures/figure_4_1.png", width: 100%)],
  caption: [JEPA and spatial forecasting models. Observed MRI acts as input; future MRI scans and masks act as targets for learning and evaluation.],
) <fig:4.1>
#pagebreak(weak: true)

== MRI inputs and supervising anatomy
<sec:cohorts>
The input sequences are T1, contrast-enhanced T1 (CT1), T2 and fluid-attenuated inversion recovery (FLAIR). We pass in flags to show sequence availability so that the model can distinguish between a sequence that's missing and a low intensity image. All visits are ordered when they enter a temporal model.

The LUMIERE and SAILOR datasets contain longitudinal MRI scans with automated masks from DeepBraTumIA and ONCOHabitats respectively. The generated masks cover enhancing tumour, necrotic or nonenhancing tissue, and edema or FLAIR abnormality. The other dataset we used specifically for evaluating our models' ability to read masks was MU-Glioma-Post, which provides radiologist-reviewed masks with a separate resection-cavity label. These masks act as the targets for some of our experiments.

Training a model to predict masks gives a spatial encoder information about tissue location and boundaries. Volume supervision encourages the learned latents to capture the amount of abnormal tissue. Our method for doing this is that we measure physical volume from the segmentation.

Training a model to predict the cavity gives a model five output categories: background, enhancing tumour, nonenhancing core, FLAIR abnormality and cavity. Since LUMIERE has no cavity annotation, the loss only uses the four annotated categories. We then evaluate both a fitted model on that latent that completely removes the cavity logit and the normal five-category model. This allows us to truly see how well the model is doing due to the extra output category.

#pagebreak(weak: true)

== Learning from partial observations
<learning-from-partial-observations>
Another way to check what the learned latent retains is to complete missing sequences. The model must predict FLAIR from what's available. We evaluate methods that complete missing sequences from CT1 alone, with CT1 + T1 and finally CT1 + T1 and T2. This gives us a measure of how much each sequence contributes to completing the final sequence. On top of this, giving this decoder higher-resolution spatial features allows us to test whether it requires information that the learned latent lost.

A model that's fitted on the frozen state then tested whether these features were useful for other anatomical tasks. For segmentation, we tested the model against random features and direct image adaptation. This allowed us to test how much information was learned and the cost of fixing the representation.

We then tested history-assisted completion; the question we were trying to answer was whether a previous scan helps recover the current FLAIR sequence. Current images alone along with MRI history help us isolate the contributions of the patient's own earlier observations. Our model for persistence here is to copy the previous FLAIR sequence over to the current FLAIR, which gives us a way to measure how much can be recovered simply by retaining the previous image.

#pagebreak(weak: true)

== Forecasting from the observed state
<sec:cutoff>
A history model takes in the current state and earlier states, along with the timing. In the case of the spatial family of models we evaluated, a recurrent model combines feature maps and predicts a correction instead of the latest state. In other words, it predicts the amount of change on the current state. We get our future state by adding this change to the current state and compute the error. We also fit models that can forecast volumes and previous change, allowing us to test history without needing an MRI encoder for those measurements.

Our baseline control is a current state only model. This model receives the current MRI state and all other clinical information but without the patient history. For volume models, we remove previous measured change.

On top of this we test persistence by copying the current anatomy onto the target visit. For volume, we copy volume from the current visit's mask. For state, we copy the latent.

Figure~#ref(<fig:4.2>, supplement: none) shows the information available on each side of the prediction.

#figure(
  [#image("../figures/figure_4_2.png", width: 100%)],
  caption: [History and latest-only predictors share the current visit. Persistence copies current anatomy / latents, and the later observation acts as the target.],
) <fig:4.2>
One of the methods we evaluated was a model that predicted the next visit without knowing the interval in advance. In tandem with this, horizon conditioned models receive an interval: the structured forecasts use horizons of either 12 or 24 weeks, while we supply the actual follow-up gap when it's available. LUMIERE intervals use weeks and MU uses days.

We then freeze the sequence-completion and original encoders and fit history and latest-visit-only heads to each. Both heads can use the latest observed FLAIR. This allows us to test whether recovering an image carries over to predicting a future image.

Compartment presence, amount and spatial allocation determine each scenario, with volumes computed from its segmentation. Quantity models isolate presence and amount before introducing spatial allocation. Scalar-volume controls test whether MRI features add predictive information beyond current anatomical measurements. Recorded treatment status can also enter as an additional covariate in a matched forecast comparison.

#pagebreak(weak: true)

== Choosing another MRI sequence
<choosing-another-mri-sequence>
The state also supports a choice about what to observe next. Starting with T1, the acquisition model chooses which available sequence to reveal. The JEPA selector uses predicted features of a candidate sequence alongside the observed state; the direct selector uses the observed state alone. Once the chosen MRI is revealed, it updates the state.

We compare both selectors with a fixed acquisition order at budgets of two and three observed sequences. Their utility is the anatomical score at those budgets, so a useful choice must improve the state available for anatomical prediction. An oracle that chooses using target outcomes estimates how much improvement is available under the same observer. This separates the quality of the selection rule from the observer's ability to benefit from an additional sequence.

#pagebreak(weak: true)

== Evaluation design
<sec:evaluation>
Table~#ref(<tab:4.1>, supplement: none) summarizes the main questions and the controls that make them interpretable.

// Keep this short table and its caption on the same page.
#block(breakable: false)[
#figure(
table(
columns: 3,
table.header([#strong[Question]],
[#strong[Comparison]],
[#strong[Endpoint]]),
[Does initialisation help?],
[Pretrained and random encoders with matched architecture and supervision],
[Current masks and volumes],
[Does spatial access help?],
[Higher-resolution decoder features enabled or zeroed],
[Current FLAIR and local image detail],
[Does history help forecasting?],
[History versus latest-only or current-only, with persistence as a reference],
[Future anatomy and volume distributions],
[Does history help completion?],
[Current images alone, genuine history and donor history],
[Withheld current FLAIR],
[Does sequence selection help?],
[JEPA selector, direct selector and fixed order],
[Anatomy after two and three sequences]
),
kind: table,
caption: [Design questions, matched comparisons and anatomical endpoints.],
) <tab:4.1>
]

Mean absolute error (MAE) scores a point prediction, while the continuous ranked probability score (CRPS) scores a predictive distribution. Lower is better for both. Dice measures segmentation overlap from zero to one. Empty and nonempty reference compartments are reported separately where required, since predicting absence and recovering the shape of present tissue are different tasks.

The volume endpoint depends on the model. Whole-compartment regression comparisons use log1p(mm³), the logarithm of one plus numerical volume in cubic millimetres. Corrected regional forecasts use log1p(mL), and structured and quantity forecasts score volumes in mL. Image errors use standardised intensity. We compare models on the same target and scale, rather than ranking absolute errors across these endpoints.

For scenario forecasts, Dice scores the weighted vote of the segmentations and volume MAE scores the distribution mean. The final quantity comparisons compute core mean-volume and CRPS scores from the fitted discrete distribution, avoiding dependence on a small scenario sample.

Patients contribute different numbers of visits, so we average eligible observations within each patient before averaging across patients. Multi-seed results average scores from separately fitted models; repeated-partition comparisons average their partition scores. Paired bootstrap intervals resample patients while keeping competing predictions together. Paired results are presented in Chapter~#ref(<ch:results>, supplement: none).
