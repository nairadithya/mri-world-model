# Study status

**Reopened November 21, 2026 (operator decision)** to pursue a JEPA world model for longitudinal MRI, targeting [ICWM 2027](https://icwm.cc/call-for-papers/). The submission deadline is December 22, 2026 (AoE). The reason for reopening is the [retry audit](../docs/retry-audit-2026-11-21/RETRY_AUDIT.md), which found:
- the original LUMIERE masks were a median 10 mm off their images;
- the early volume targets were dominated by segmentation noise;
- the forecasting cohorts were too small to detect the 5% gain they tested for;
- several baselines and controls were broken.

The closed study's negative results therefore do not settle the question. New work follows the November 21 [research guardrails](research_guardrails.md).

**Closed November 11, 2026 (historical).** The closure below described the study before the audit. Its synthesis and records remain unchanged.

## Current status and open decisions

- **Scope bounded, December 1, 2026 (operator decision).** [Retry 4](../docs/retry-4-jepa-retention/BRIEF.md) (synthetic JEPA versus reconstruction) is closed without a grid run and produced no result. The study and the ICWM 2027 paper are bounded to the retry audit and Retries 1–3, including Retry 3's synthetic positive controls.
- **Open decision: the single paper claim.** It needs a fixed endpoint, cohort and comparison, sized by the detectable-effect figures in the audit.
- **Compute host: `mosaic-gpu` (RTX 5090), re-authorized and set up November 21.** The environment is ready at `~/experiments/world-model-icwm/repo` (see AGENTS.md), with about 277 GB free disk. No project data is on the host yet.
- **Before new training:** use a mask-to-image pipeline that passes the label-placement check, either the label provider's atlas space or one shared registration chain.
- Read the [final study synthesis](STUDY_SUMMARY.md) and [evidence index](README.md) as the pre-audit record.
- Use the [artifact catalog](ARTIFACTS.md) for the authoritative private LaTeX report, preservation locations, and GPU retirement status.
- Forty hash-reserved MU patients remain unopened, reserved for the paper's single final confirmation.

## Deferred possibilities

These are dependencies for a separately authorized study, not a work queue:

- R64: valid controlled-access approval and an authorized downloader.
- R68: cutoff-dated clinical plans, clarification of conflicting records, and qualified longitudinal adjudication.
- Independent validation and longitudinal annotation of ambiguous core/cavity transitions.
- Any new forecasting formulation, publication revision, or external assessment.

Results and protocols remain in [Experiments](EXPERIMENTS.md) and [Methods](METHODS.md); interpretation belongs in [Notes and insights](NOTES_AND_INSIGHTS.md).

## Historical work log

The [completed work log](archive/2026-11-11/WORK_LOG.md) retains the dated decisions and superseded queues. Its [byte-exact original](archive/2026-11-11/TODO.original.md) and [archive manifest](archive/2026-11-11/manifest.json) preserve provenance. Earlier forward-looking statements are historical and do not authorize new work.

<details>
<summary>Earlier section links</summary>

| Historical section | Archived record |
|---|---|
| <a id="1-r38-joint-state-and-dynamics-pilot-expr38-joint-state-dynamics"></a>1 r38 joint state and dynamics pilot expr38 joint state dynamics | [Work log](archive/2026-11-11/WORK_LOG.md#1-r38-joint-state-and-dynamics-pilot-expr38-joint-state-dynamics) |
| <a id="2-workshop--archival-paper-track"></a>2 workshop  archival paper track | [Work log](archive/2026-11-11/WORK_LOG.md#2-workshop--archival-paper-track) |
| <a id="active-threads"></a>active threads | [Work log](archive/2026-11-11/WORK_LOG.md#active-threads) |
| <a id="amount-first-build-completed-with-early-exit-november-8-2026"></a>amount first build completed with early exit november 8 2026 | [Work log](archive/2026-11-11/WORK_LOG.md#amount-first-build-completed-with-early-exit-november-8-2026) |
| <a id="cavity-supervised-observation-development-november-6-2026"></a>cavity supervised observation development november 6 2026 | [Work log](archive/2026-11-11/WORK_LOG.md#cavity-supervised-observation-development-november-6-2026) |
| <a id="completed--closed-experiments"></a>completed  closed experiments | [Work log](archive/2026-11-11/WORK_LOG.md#completed--closed-experiments) |
| <a id="eight-pre-audit-threads-bounded-program-completed"></a>eight pre audit threads bounded program completed | [Work log](archive/2026-11-11/WORK_LOG.md#eight-pre-audit-threads-bounded-program-completed) |
| <a id="establish-what-a-validation-result-could-support"></a>establish what a validation result could support | [Work log](archive/2026-11-11/WORK_LOG.md#establish-what-a-validation-result-could-support) |
| <a id="execute-selected-questions-in-this-order"></a>execute selected questions in this order | [Work log](archive/2026-11-11/WORK_LOG.md#execute-selected-questions-in-this-order) |
| <a id="forecasting-recipe-closed-next-formulation-november-8-2026"></a>forecasting recipe closed next formulation november 8 2026 | [Work log](archive/2026-11-11/WORK_LOG.md#forecasting-recipe-closed-next-formulation-november-8-2026) |
| <a id="frozen-state-information-program--completed-november-8-2026"></a>frozen state information program  completed november 8 2026 | [Work log](archive/2026-11-11/WORK_LOG.md#frozen-state-information-program--completed-november-8-2026) |
| <a id="gaussian-quantity-replacement-november-8-2026"></a>gaussian quantity replacement november 8 2026 | [Work log](archive/2026-11-11/WORK_LOG.md#gaussian-quantity-replacement-november-8-2026) |
| <a id="hypothesis-validation-checklist-october-31-2026"></a>hypothesis validation checklist october 31 2026 | [Work log](archive/2026-11-11/WORK_LOG.md#hypothesis-validation-checklist-october-31-2026) |
| <a id="integrated-patient-state-development-november-5-2026"></a>integrated patient state development november 5 2026 | [Work log](archive/2026-11-11/WORK_LOG.md#integrated-patient-state-development-november-5-2026) |
| <a id="keep-controlled-actions-separate-from-causal-treatment-claims"></a>keep controlled actions separate from causal treatment claims | [Work log](archive/2026-11-11/WORK_LOG.md#keep-controlled-actions-separate-from-causal-treatment-claims) |
| <a id="observability-program-november-3-2026"></a>observability program november 3 2026 | [Work log](archive/2026-11-11/WORK_LOG.md#observability-program-november-3-2026) |
| <a id="preserve-the-answers-we-already-have"></a>preserve the answers we already have | [Work log](archive/2026-11-11/WORK_LOG.md#preserve-the-answers-we-already-have) |
| <a id="priority-1-comparator-readiness-r48-source-only-probe"></a>priority 1 comparator readiness r48 source only probe | [Work log](archive/2026-11-11/WORK_LOG.md#priority-1-comparator-readiness-r48-source-only-probe) |
| <a id="priority-1-resolve-the-limits-on-interpretation"></a>priority 1 resolve the limits on interpretation | [Work log](archive/2026-11-11/WORK_LOG.md#priority-1-resolve-the-limits-on-interpretation) |
| <a id="priority-2-decide-the-next-scientific-question-before-implementation"></a>priority 2 decide the next scientific question before implementation | [Work log](archive/2026-11-11/WORK_LOG.md#priority-2-decide-the-next-scientific-question-before-implementation) |
| <a id="r39-treatment-status-feasibility-completed-october-30-2026"></a>r39 treatment status feasibility completed october 30 2026 | [Work log](archive/2026-11-11/WORK_LOG.md#r39-treatment-status-feasibility-completed-october-30-2026) |
| <a id="r40-trainable-spatial-history-with-a-supplied-horizon"></a>r40 trainable spatial history with a supplied horizon | [Work log](archive/2026-11-11/WORK_LOG.md#r40-trainable-spatial-history-with-a-supplied-horizon) |
| <a id="r47-validate-the-anatomical-measurement-leads"></a>r47 validate the anatomical measurement leads | [Work log](archive/2026-11-11/WORK_LOG.md#r47-validate-the-anatomical-measurement-leads) |
| <a id="r49-patient-held-out-anatomy-pretraining-comparison"></a>r49 patient held out anatomy pretraining comparison | [Work log](archive/2026-11-11/WORK_LOG.md#r49-patient-held-out-anatomy-pretraining-comparison) |
| <a id="r50-and-r51-clinical-comparator-and-jepa-attribution"></a>r50 and r51 clinical comparator and jepa attribution | [Work log](archive/2026-11-11/WORK_LOG.md#r50-and-r51-clinical-comparator-and-jepa-attribution) |
| <a id="r50-v3-and-r51-v3-limited-adaptation-clinical-follow-up"></a>r50 v3 and r51 v3 limited adaptation clinical follow up | [Work log](archive/2026-11-11/WORK_LOG.md#r50-v3-and-r51-v3-limited-adaptation-clinical-follow-up) |
| <a id="r52-matched-single-visit-spatial-token-encoders"></a>r52 matched single visit spatial token encoders | [Work log](archive/2026-11-11/WORK_LOG.md#r52-matched-single-visit-spatial-token-encoders) |
| <a id="r53-missing-flair-pretraining-and-frozen-forecasting"></a>r53 missing flair pretraining and frozen forecasting | [Work log](archive/2026-11-11/WORK_LOG.md#r53-missing-flair-pretraining-and-frozen-forecasting) |
| <a id="r54-two-patient-fitting-capacity-diagnostic"></a>r54 two patient fitting capacity diagnostic | [Work log](archive/2026-11-11/WORK_LOG.md#r54-two-patient-fitting-capacity-diagnostic) |
| <a id="r55-direct-spatial-code-fitting-diagnostic"></a>r55 direct spatial code fitting diagnostic | [Work log](archive/2026-11-11/WORK_LOG.md#r55-direct-spatial-code-fitting-diagnostic) |
| <a id="r56-regional-probabilistic-observation-assimilation"></a>r56 regional probabilistic observation assimilation | [Work log](archive/2026-11-11/WORK_LOG.md#r56-regional-probabilistic-observation-assimilation) |
| <a id="r57-regional-graph-state-estimation"></a>r57 regional graph state estimation | [Work log](archive/2026-11-11/WORK_LOG.md#r57-regional-graph-state-estimation) |
| <a id="r58-spatial-latent-prediction-for-anatomical-forecasts"></a>r58 spatial latent prediction for anatomical forecasts | [Work log](archive/2026-11-11/WORK_LOG.md#r58-spatial-latent-prediction-for-anatomical-forecasts) |
| <a id="r59-measured-history-and-target-quality-diagnostic"></a>r59 measured history and target quality diagnostic | [Work log](archive/2026-11-11/WORK_LOG.md#r59-measured-history-and-target-quality-diagnostic) |
| <a id="r60-source-volume-regional-target-correction"></a>r60 source volume regional target correction | [Work log](archive/2026-11-11/WORK_LOG.md#r60-source-volume-regional-target-correction) |
| <a id="r61-corrected-source-measured-history-repeat"></a>r61 corrected source measured history repeat | [Work log](archive/2026-11-11/WORK_LOG.md#r61-corrected-source-measured-history-repeat) |
| <a id="r62-mu-glioma-post-entry-study-november-1-2026"></a>r62 mu glioma post entry study november 1 2026 | [Work log](archive/2026-11-11/WORK_LOG.md#r62-mu-glioma-post-entry-study-november-1-2026) |
| <a id="research-todo"></a>research todo | [Work log](archive/2026-11-11/WORK_LOG.md#research-todo) |
| <a id="standing-interpretation-limits--future-options"></a>standing interpretation limits  future options | [Work log](archive/2026-11-11/WORK_LOG.md#standing-interpretation-limits--future-options) |
| <a id="storage-cleanup-before-the-current-only-mu-forecast-adaptation"></a>storage cleanup before the current only mu forecast adaptation | [Work log](archive/2026-11-11/WORK_LOG.md#storage-cleanup-before-the-current-only-mu-forecast-adaptation) |
| <a id="structured-transition-development-november-6-2026"></a>structured transition development november 6 2026 | [Work log](archive/2026-11-11/WORK_LOG.md#structured-transition-development-november-6-2026) |
| <a id="test-additional-cutoff-available-information"></a>test additional cutoff available information | [Work log](archive/2026-11-11/WORK_LOG.md#test-additional-cutoff-available-information) |
| <a id="test-clinical-capabilities-with-their-own-endpoints"></a>test clinical capabilities with their own endpoints | [Work log](archive/2026-11-11/WORK_LOG.md#test-clinical-capabilities-with-their-own-endpoints) |
| <a id="test-observed-change-and-future-dynamics"></a>test observed change and future dynamics | [Work log](archive/2026-11-11/WORK_LOG.md#test-observed-change-and-future-dynamics) |
| <a id="test-representation-and-supervision-separately"></a>test representation and supervision separately | [Work log](archive/2026-11-11/WORK_LOG.md#test-representation-and-supervision-separately) |
| <a id="test-spatial-information-and-acquisition-effects"></a>test spatial information and acquisition effects | [Work log](archive/2026-11-11/WORK_LOG.md#test-spatial-information-and-acquisition-effects) |
| <a id="world-model-architecture-options-november-1-2026"></a>world model architecture options november 1 2026 | [Work log](archive/2026-11-11/WORK_LOG.md#world-model-architecture-options-november-1-2026) |

</details>
