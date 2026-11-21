# LUMIERE block-endpoint label noise: DBT vs HD-GLIO-AUTO

Code `block_noise.py`; patient-free aggregate `block_noise_aggregate.json`. Per-patient tables are in the session scratchpad only.
Reuses `docs/retry-audit-2026-11-21/noise-ceiling/endpoints/extract.py` (HDG `segmentation_FLAIR_origspace` warped to the DBT atlas grid with `flair.tfm`; HDG CT1_origspace not used).

Method: one 160x192x160 box per patient (centre of the union of that patient's DBT atlas brain-mask bounding boxes, clipped to the 182x218x182 grid), whole abnormality (any label) average-pooled to 8 mm blocks, abnormal at >= 10%. Brain = pooled DBT atlas brain mask > 0.5. Candidates = currently non-abnormal in-brain blocks within 24 mm of currently abnormal blocks; label = abnormal next visit. Pairs = consecutive visits in week order, same-week pairs skipped, pair dropped if either visit lacks a file. Patient-uniform = mean within patient, then across patients.

Counts: 599 visits, 91 patients, 469 pairs; 458 (DBT candidates) / 464 (HDG candidates) pairs with candidates, 81 patients; 327k candidates, 29,169 DBT-positive (26,704 HDG-positive in the swapped setup).

| Quantity | Result |
|---|---|
| Visit block kappa (abnormal), patient-uniform | 0.76 (median of patient means 0.78) |
| Visit block Dice, patient-uniform | 0.77 (median visit 0.83); median abnormal blocks DBT 194 vs HDG 138 |
| New-abnormality kappa, DBT candidates | 0.61 |
| Fraction of DBT-positive blocks also HDG-positive | 0.55 patient-uniform (0.67 pooled) |
| New-abnormality kappa, HDG candidates | 0.61 |
| Fraction of HDG-positive also DBT-positive | 0.90 patient-uniform (0.94 pooled) |
| AUROC ceiling, HDG next fraction scored on DBT labels | 0.909 patient-uniform (bootstrap 95% 0.888-0.928); median 0.942; patient P10-P90 0.79-0.99; pooled 0.919 |
| AUROC ceiling, DBT next fraction scored on HDG labels | 0.963 (0.954-0.970); median 0.976 |

Caveats: segmenter disagreement is a proxy for label noise, not test-retest; it includes definitional differences (HDG is systematically smaller: fewer abnormal blocks, so DBT-positives are often HDG-negative). Candidate sets depend on whose current mask defines them. A real model has less information than a second segmenter's next-visit mask, so these are optimistic ceilings. The brain mask is DBT's; the box rule is the planned per-patient union box.
