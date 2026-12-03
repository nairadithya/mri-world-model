// Content ported verbatim from the corresponding LaTeX chapter.
#import "../content-helpers.typ": report-cite

= Introduction
<introduction>
Glioma is monitored with repeated MRI scans over time. It's done to evaluate how well the patient is responding to treatment and the current status of the disease. Historical scans provide a record of the changes leading up to the present visit. The hypothesis of this entire project is that this historical data is useful context for learned methods to estimate disease status and anatomy.

== Learning a patient state
<learning-a-patient-state>
World models are a newer entry into the ML research landscape. They act as an extension of representation learning. They simultaneously learn a rich representation of a given system and predict how that representation of the system changes over time, potentially conditioned on actions #report-cite("ref2"). For longitudinal MRI, this implies learning a rich latent representation of a patient from scans available and clinical information. Evaluating whether this state is useful is done by doing downstream tasks on the learned state such as estimating compartment volumes and segmentation masks by fitting simple predictors as a head on top of the world model.

We started with JEPA (Joint Embedding Predictive Architecture) #report-cite("ref3"). We made an MRI encoder that produced a latent state for each visit, and a temporal encoder that would learn a temporal latent state from all visit latent states. In the initial evaluations, copying the measured current volumes gave us a lower error than the JEPA-derived prediction. The results on their own didn't allow us to identify where the failure was occurring: whether the representation was losing specific details around anatomy, whether the predictor was failing to model change between scans or both. This motivated the next set of experiments.

The spatial encoders provided later maintained a grid of features and were trained to predict masks and volumes from the current MRI. We tried providing some experiments around providing volumes measured from the masks directly, along with their previous changes. This could test whether history helped without relying on an MRI encoder to estimate the input volumes.

== Testing the contribution of historic scans
<testing-the-contribution-of-historic-scans>
The naive baseline we test all our models against is persistence. Persistence is simply copying the current volume or segmentation to the future visit, and we measure the error obtained from that copy against the true volume or segmentation at that future visit. Comparing all our methods against persistence is warranted because if a method can't beat persistence, it is clearly not learning patient dynamics or anatomy well enough to provide meaningful features. Most, if not all, of our methods did not beat persistence. We also test our methods with a similar current-only method which receives only the current MRI latent and all other inputs with no history. This allows us to build a proper evaluation ladder of our two hypotheses. The first is that a world model can learn patient dynamics rich enough for downstream tasks such as volume estimation and mask segmentation. The second is that such a world model benefits significantly from previous scans to inform its current estimates. We reported measured-volume and decoded-state persistence separately: the first uses volumes from current masks, while the second uses estimates recovered from MRI. The second implies a certain amount of estimation error. For forecasting probability distributions (predicting a range of possible outcomes and how likely they are), we also used probabilistic scores to assess accuracy and uncertainty.

== Data and scope
<data-and-scope>
LUMIERE #report-cite("ref4") acted as the main dataset that we evaluated our methods on. We used SAILOR #report-cite("ref18") to examine how well our methods transferred to another longitudinal MRI dataset. We derived automated segmentation masks from these two datasets. During later experiments, we also used MU-Glioma-Post #report-cite("ref19"), which contained radiologist-reviewed masks. The anatomical regions that we identify with a segmentation mask were enhancing tumour, necrotic or nonenhancing tissue, edema or fluid-attenuated inversion recovery (FLAIR) abnormality.

Follow-up was not periodic. Being able to predict the next visit without knowing the date is a separate task that we evaluated, as compared to predicting anatomy at a given interval. Chapter~#ref(<ch:design>, supplement: none) elaborates on the experiments which were given the interval retrospectively. Some treatment records were incomplete and the way in which an MRI scan was taken could also affect the apparent change between scans, which could potentially cause issues.

Some methods improved current estimates but we overall did not obtain any consistently useful forecasting gain from earlier MRI history.

Figure~#ref(<fig:1.1>, supplement: none) shows one LUMIERE patient's FLAIR scans and automated compartment contours at three visits. The volumes below each scan come from the full masks, including tissue outside the displayed slice.

#figure(
  [#image("../figures/figure_1_1.png", width: 100%)],
  caption: [FLAIR MRI and automated DeepBraTumIA segmentation masks at week bins 0, 44 and 56. Source: Suter et al., LUMIERE MRI and automated segmentations #report-cite("ref17").],
) <fig:1.1>
