// Content ported verbatim from the corresponding LaTeX chapter.
#import "../content-helpers.typ": report-cite

= System implementation
<ch:implementation>
We evaluate several methods. We create encoders that create a latent vector, a spatial feature grid or a set of feature maps in a hierarchy. This is separated from the temporal predictors and the fitted models on top, so that we can test those independently.

== Preparing images and longitudinal batches
<preparing-images-and-longitudinal-batches>
The BrainIAC input pipeline applies N4 bias-field correction, isotropic resampling and brain extraction before preparing a 96 × 96 × 96 array. We carry out intensity normalisation and all anatomical volumes come from source masks in their pre-resize geometry; we then resize the arrays to act as input for the networks.

Padding is added because patients can have different numbers of visits. This padding step allows us to have the same tensor shape for all of them. We then apply a visit mask to tell us how many visits a given patient actually had; similarly, for sequence availability, we can provide information about which sequences are available for a given sequence. This is different information from a normal image with very low intensity, which is why it is necessary we perform this. We then have an image encoder which will process all available sequences, and a JEPA model pair on top of this which requires MRI at both observed and target visits. We encode all clinical features separately before fusing them with the JEPA latents.

== JEPA encoding and temporal prediction
<jepa-encoding-and-temporal-prediction>
The image encoder is a 3D ViT that we initialize from BrainIAC #report-cite("ref16"). Averaging the sequence vectors gives us a 768-dimensional latent representation of that visit even when we have missing sequences. We fine-tune the weights using LoRA.

For multimodal prediction, we first normalize and then concatenate the image features and clinical features into a 'visit token', then add timing encodings. The temporal transformer only gets visits until a cutoff. The output at the last visit gives us a temporal latent state.

An MLP maps this temporal latent state into the target feature space. The target encoder is an EMA copy of both the image encoder and the projector. It runs without gradient updates, and by the structure of JEPA, acts as a slowly changing target while the context encoder learns. We use 1 - cosine similarity as the representation error.

Figure~#ref(<fig:5.1>, supplement: none) shows how the two paths meet at the loss. Anatomical readouts map the learned representations to compartment volumes.

#figure(
  [#image("../figures/figure_5_1.png", width: 100%)],
  caption: [JEPA context and target paths. The target encoder and projector keep up with their online counterparts through an EMA update.],
) <fig:5.1>
== Spatial states and anatomical readouts
<spatial-states-and-anatomical-readouts>
The other encoder we try is a convolutional spatial encoder, which receives 4 MRI channels, with 4 sequence availability channels. It contains 3D residual blocks with widths - { 16, 32, 64 and 128 }. A decoder combines these spatial maps to predict compartment masks, while we test volume prediction with spatially averaged features. During training, we compare the predicted masks with reference masks using binary cross-entropy and Dice loss (overlap of predicted segmentation with reference segmentation). The predicted volumes are compared with reference volumes after a log transformation and standardisation.

The spatial token encoder maintains the ViT sequence-specific tokens on a 6 x 6 x 6 grid and fuses all of the tokens into 64 channels. Mask decoding occurs at 24 x 24 x 24.

This model retains higher resolution encoder maps along with the latent state for both downstream tasks of anatomy and missing sequence decoding.

== Completing and predicting FLAIR
<completing-and-predicting-flair>
The other method we evaluate, a token-based sequence completion model, attempts to predict FLAIR from CT1, T1 and T2. A frozen BrainIAC encoder provides 216 spatial tokens for each sequence. A newly trained head projects all concatenated features to 64 channels and upsamples the 6 x 6 x 6 with convolutions to 96 x 96 x 96. This head is then fitted with an adapted encoder or the original frozen encoder to test whether sequence completion trains a richer latent representation.

Taking this idea further, for future image prediction, each encoder is frozen and receives new predictors (which contain the same architecture). A recurrent network then combines non-FLAIR tokens across visits at each spatial location. The decoder then predicts the residual for the FLAIR sequence change. We evaluate this against predicting no residual, for the persistence test. Sequence completion and forecasting have the objective of minimising image MAE in a fixed field we derive from T1 scans.

== Predicting change in spatial features
<predicting-change-in-spatial-features>
The frozen-state predictor holds the anatomical encoder and volume head fixed while learning how their state changes. It reduces 128-channel maps to a 16-channel recurrent state and processes up to four visits with a convolutional gated recurrent unit. Past gaps and sequence-availability flags enter alongside each map. A residual head predicts a correction to the latest map, and a scale head produces 128 positive uncertainty scales.

The frozen affine volume decoder converts the predicted feature means and scales into Gaussian log-volume distributions. Training minimises anatomical CRPS plus 0.1 times standardised feature-mean squared error.

Latest-only replaces earlier input maps with zeros but retains their timing, availability flags and visit mask. Pooled history replaces each earlier map by its spatial mean. Together, these controls distinguish the contribution of earlier images from that of their spatial detail.

Gradient routing determines whether the state itself can adapt to forecasting. Joint training lets forecast losses update the encoder. Observation-only training detaches the encoder from forecast losses while continuing to train its current-anatomy readouts. The supplied-horizon variant adds the realised week-bin interval to both history and latest-only predictors and compares spatial recurrence at two resolutions.

== Forecasting from anatomical measurements
<forecasting-from-anatomical-measurements>
Ridge regression provides a forecast directly from anatomical quantities. Treatment-status models use saved volume estimates from the spatial encoder, adding the preceding state difference for history and current treatment status with its state interactions. Inner patient folds select the ridge penalty and estimate residual uncertainty; outer folds provide predictions for patients outside that fit. Measured-state models use whole-compartment reference volumes, with horizon-aware variants adding the supplied interval and interactions with current volume and prior velocity.

Regional models use source-mask measurements. Each labelled voxel contributes its physical volume to the region containing its centre. The implementation records out-of-field volume separately so that regional and outside totals can be checked against the source total. Eight regions give 24 region-compartment values for LUMIERE and 32 for MU-Glioma-Post, which includes cavity.

The numerical predictors comprise persistence, mean change, constrained trend extrapolation, current-only ridge, history ridge and shuffled history. Current-only ridge uses current measurements and the past gap; history adds the previous measured change. We standardize features using fitting patients, giving each patient equal total weight. The ridge penalty is selected from 0.01, 0.1, 1, 10 and 100 by minimum selection MAE. Predictions are clipped at zero because volumes cannot be negative. Each cohort has its own fitted coefficients and normalizers.

== Structured anatomy and quantity models
<structured-anatomy-and-quantity-models>
The structured forecaster represents possible futures as anatomical scenarios. It conditions spatial changes on current images, predicted anatomy and, in the history version, the previous observed change. Current volumes, timing and the requested horizon determine scenario coefficients and mixture weights. Each scenario supplies a segmentation and the volumes measured from it, keeping its shape and burden consistent. Scalar controls predict volume distributions from the corresponding current or historical quantities.

The quantity model separates compartment presence and amount from spatial allocation. It fits presence and voxel counts, constraining each count by the remaining available voxels and reserving space for later compartments sampled as present. Exact discrete cumulative distributions provide deterministic core mean-volume and CRPS scores.

== Selecting another MRI sequence
<selecting-another-mri-sequence>
The acquisition model uses a shared sequence encoder and order-independent fusion: the same observed sequences produce the same state regardless of reveal order. A hypothetical-feature predictor estimates the representation of a candidate sequence. Matched ridge selectors use features of the observed state, with the JEPA selector receiving an additional block of predicted candidate features and the direct selector using zeros in that block.

Hypothetical features guide sequence selection. Once revealed, the actual MRI updates the saved observation state for anatomical and completion decoding.

== Training and restoring the models
<training-and-restoring-the-models>
The JEPA trainer uses AdamW with learning-rate warmup and cosine decay. Mixed precision, chunked image encoding and activation checkpointing reduce memory use. Gradient accumulation combines several small batches into one optimizer update, weighting each batch by its valid prediction-pair count in the pair-weighted variant. The learning-rate schedule and moving-average target update advance with optimizer steps.

Checkpoint selection follows the output being learned: anatomical CRPS for probabilistic forecasting, nonempty-compartment Dice for the matched anatomical encoder, and image MAE for completion and image prediction. The frozen-state forecast also selects an uncertainty multiplier on selection patients. Ties retain the earlier checkpoint, and numerical regressions choose their penalties before final scoring.

Saved checkpoints contain model parameters, optimizer state, epoch and configuration. Evaluation restores the fitted normalizers and readouts with the weights. Stored features retain patient, visit and encoder identities so that competing predictors can use the same observations. Chapter~#ref(<ch:testing>, supplement: none) describes the reproducibility checks.
