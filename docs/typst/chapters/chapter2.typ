// Content ported verbatim from the corresponding LaTeX chapter.
#import "../content-helpers.typ": report-cite

= Literature review
<literature-review>
Qazi et al. #report-cite("ref2") make a distinction between temporal prediction, action-conditioned prediction, counterfactual rollouts and planning. MeWM, proposed by Yang et al. #report-cite("ref5"), involves a vision-language policy model with tumour dynamics for treatment planning. Bai and Xiong #report-cite("ref14") learn the temporal cost from trajectories in a latent world model. Our work revolves around longitudinal observed MRI visits. Our main hypothesis surrounds what anatomy a learned state can maintain, what anatomy predictions can occur and whether or not earlier visits can improve these predictions.

== Learning features that retain anatomy
<learning-features-that-retain-anatomy>
I-JEPA, introduced by Assran et al. #report-cite("ref3"), predicts latents from masked regions within the same image provided context of the unmasked region. Moving this idea to successive MRI visits: the prediction is now a future visit, where the anatomy may or may not have changed. We still need to recover anatomy from the features. A low representation error is not necessarily a good signal, of course; we must ensure that anatomy is maintained. We verify this with readouts fitted on the latents and test against the data directly.

Predictive learning methods for the medical field are established for learning the anatomy and differences in image appearance. CheXWorld #report-cite("ref10") looks at local anatomy, its place in the global context and variations in radiographs. Neuro-JEPA #report-cite("ref11") uses a sparse latent predictive objective and an MoE architecture to learn from T1, T2 and FLAIR MRI scans.

Mager and Hansen #report-cite("ref12") combine predictive and contrastive objectives for structural MRI and evaluate finding related scans, segmentation and estimating age. Segmentation is relevant to our experiments since it allows us to test whether the learned latent understands anatomy enough to segment the MRI scans.

#block[
The data also matters. Li et al. #report-cite("ref13") pretrain a multimodal JEPA on CT scans and annotated clinical data for lung cancer. After supervised fine-tuning, their model achieved an AUC of 0.91, compared with 0.73 for imaging alone.

]
== Predicting future anatomy
<predicting-future-anatomy>
Predicting future anatomy requires modelling how change is represented. In TumorFlow, Biller et al. #report-cite("ref6") use a growth model to predict how tumour concentration changes across space, and use the results to generate MRI scans. The fields show where tumour cells are expected to be and their concentration. Our learned latents don't directly represent anatomy, so we use mask and volume downstream tests to evaluate what anatomy can be recovered from them as mentioned earlier.

Other methods use observed scans and treatment information to generate future MRI. Liu et al. #report-cite("ref7") use sequential scans and treatment information to generate future MRI and tumour masks with a diffusion model. Huisman et al. #report-cite("ref9") use flow matching with pre-radiotherapy MRI, radiation-dose maps, timing and chemotherapy information. The dose maps show where radiation was delivered and the dosage. This provides more detail than the treatment-status variables available in our forecasting comparisons.

The kind of information that a model receives also bounds the kind of predictions you can test. Laslo et al. use a baseline MRI scan and a target tumour area as inputs for generating possible spatial growth for glioma. In their longitudinal evaluations, the target is the future scan. The model can then predict where growth occurs when the actual extent of the tumour is already known, rather than simply predicting from just the baseline scan.

Table~#ref(<tab:2.1>, supplement: none) details the inputs and outputs used in these studies. It's feasible to inspect a generated MRI, but a plausible MRI doesn't mean it has predicted the correct anatomy. The downstream check is to compare how the generated images and predictions that are decoded from the learned latents fare in the evaluations. After this, add in earlier visits to measure how much learning signal history adds to the prediction.

#figure(
table(
columns: 3,
table.header([#strong[Study]],
[#strong[Input or state]],
[#strong[Prediction or evaluation]]),
[Assran et al. #report-cite("ref3")],
[Observed image context],
[Representations of target image regions],
[Mager and Hansen #report-cite("ref12")],
[Structural MRI],
[Retrieval, segmentation and age regression from learned features],
[Biller et al. #report-cite("ref6")],
[Biophysical tumour-concentration fields],
[Conditioned MRI synthesis],
[Liu et al. #report-cite("ref7")],
[Sequential imaging and treatment information],
[Longitudinal MRI and tumour-mask generation],
[Huisman et al. #report-cite("ref9")],
[Pre-radiotherapy MRI, dose maps, timing and chemotherapy],
[Post-treatment MRI prediction],
[Laslo et al. #report-cite("ref8")],
[Baseline MRI slice and target tumour area],
[Spatial growth conditional on the supplied area]
),
kind: table,
caption: [Inputs and endpoints in selected representation and prediction studies.],
) <tab:2.1>
== Timing and the contribution of history
<timing-and-the-contribution-of-history>
Clinical visits don't really happen on a regular basis, and the date of the next scan is often unknown when a forecast is made. So we must make a distinction between methods that can predict with a given time interval and those that do not.

Chen et al. #report-cite("ref15") evaluate five different conditioning configurations with the same architecture and training dataset in their retinal imaging study. Aligning the input distributions for both training and inference helped improve image scores. Although the study concerned retinal imaging, it is a useful framework for thinking about input condition and how it can affect a comparison between different forecasting methods.

For our purposes, the comparison is between just a model given history and a model that has the current state with all other inputs fixed. Persistence is our baseline that we evaluate all methods against. Beating persistence allows us to ensure that the model is learning something useful. A history model must beat a model that only contains the current state for us to be able to make the claim that providing history is useful for forecasting. The separation is warranted this way.
