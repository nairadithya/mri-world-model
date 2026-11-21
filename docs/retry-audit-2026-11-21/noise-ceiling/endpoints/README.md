# Endpoint-level noise ceiling and MDE (LUMIERE, DBT vs HD-GLIO-AUTO)

Files: `extract.py` (per-visit masks, read from the zip), `geom_check.py`, `analyze.py`; aggregates `endpoints_aggregate.json`, `geom_check_aggregate.json`. Per-visit tables are in the session scratchpad only. Inter-segmenter disagreement is a proxy for noise, not test-retest: it includes definitional differences between tools.

## Geometry
- HD-GLIO `segmentation_CT1_origspace` is mislocated in world space (median centroid distance to DBT native 82 mm; 8.7% of visits within 5 mm). `segmentation_FLAIR_origspace` agrees (median 4.0 mm; 93% within 20 mm). HDG CT1 and FLAIR volumes agree (median |dlog1p mL| 0.003, max 0.078; 81% within 1%), so volume-only results (A) are not affected; spatial work uses FLAIR.
- Common space for B: the DBT atlas grid (MNI152 1 mm, 182x218x182; the atlas masks have 1 mm voxels so mm3 = count). No HDG atlas output exists. HDG FLAIR masks are warped to it using DBT's `flair.tfm` (rigid, ITK LPS, native to atlas; checked to reproduce DBT atlas masks, Dice floor median 0.945 on 136 visits, thin-slice resampling). Aligned whole Dice DBT-atlas vs HDG median 0.73 (81% >= 0.5), enhancing 0.48. Octants as in R60 (split at shape/2-0.5). Assumes the DBT atlas grid equals R60's pre-resize MNI grid (not verified).
- DBT labels: 1 enhancing, 2 necrotic, 3 edema (match measured_volumes json). 599 visits / 91 patients / 508 consecutive pairs / 87 patients with pairs (39 visits lack an HDG file). Pairs include same-week visits.

## A: whole-volume log1p, patient-uniform (native DBT vs HDG)
Ratio = estimated noise in a DBT pair change / DBT persistence |change| (SD-based, mean; "proxy" = |d1-d0|/sqrt2 per pair).
| | enh mm3 | enh mL | whole mm3 | whole mL |
|---|---|---|---|---|
| median scan |DBT-HDG| | 0.43 | 0.16 | 0.41 | 0.39 |
| ratio SD-based, pair-mean | 0.94 | 0.44 | 1.14 | 0.68 |
| ratio SD-based, patient-uniform | 0.84 | 0.35 | 1.21 | 0.66 |
| ratio proxy, patient-uniform | 0.78 | 0.31 | 0.57 | 0.51 |
| ratio MAD-based median | 0.32 | 0.22 | 0.67 | 0.66 |
Specks (either tool < 100 voxels): enh 38% of visits, whole 2%. Enhancing: speck visits carry 94% of squared disagreement; excluding them the ratio falls 0.94 to 0.57. Whole: 58% of squared disagreement (emptiness disagreements 53%); excluding them ratio 1.14 to 0.73.

## B: 8 octants x compartment, log1p(mm3/1000), patient-uniform, 87 patients
| cell class (DBT-defined) | enh share | enh persist | enh proxy noise | enh ratio | whole share | whole persist | whole noise | whole ratio |
|---|---|---|---|---|---|---|---|---|
| all | 1 | 0.262 | 0.074 | 0.28 | 1 | 0.417 | 0.173 | 0.42 |
| empty in both visits | 0.71 | 0 | 0.003 | n/a | 0.48 | 0 | 0.020 | n/a |
| nonempty | 0.29 | 0.877 | 0.238 | 0.27 | 0.53 | 0.754 | 0.284 | 0.38 |
| changed >0.1 | 0.23 | 1.055 | 0.281 | 0.27 | 0.41 | 0.908 | 0.309 | 0.34 |
| DBT-empty both, HDG nonempty | 0.016 | 0 | 0.176 | n/a | 0.028 | 0 | 0.237 | n/a |
Scan-level |DBT-HDG| / persistence is higher (enh 0.34, whole 0.62). Octant boundaries make the regional ratio smaller than the whole-volume ratio because cell changes are larger.

## MDE (approximate bound)
Truth = DBT minus w x (DBT-HDG), w=0.5 (equal tool noise) or 1.0 (all disagreement is DBT noise, pessimistic). Perfect-information model error equals the noise at t1 only. Relative-improvement ceiling over persistence: A 0.70 (w=.5) / 0.39 (w=1); B 0.74 / 0.49. Power by simulation, paired patient bootstrap, one-sided upper 0.9875 quantile < 0. MDE at 80% power, relative improvement; model-variance assumption dominates: det = improvement identical in every pair (optimistic), pair/patient = model is perfect in a random fraction of pairs/patients (pessimistic).
| endpoint, w | cohort | det | pair | patient |
|---|---|---|---|---|
| B, 0.5 | 8 pat/30 pairs | 0.04 | 0.17 | 0.46 |
| B, 0.5 | 18/33 | 0.04 | 0.15 | 0.26 |
| B, 0.5 | 26/117 | 0.04 | 0.06 | 0.18 |
| B, 1.0 | 8/30 | 0.04 | not reachable (power 0.75 at ceiling) | 0.49 (at ceiling) |
| B, 1.0 | 18/33 | 0.04 | 0.32 | 0.38 |
| B, 1.0 | 26/117 | 0.04 | 0.12 | 0.22 |
| A, 0.5 | 8/30 | 0.04 | 0.26 | 0.47 |
| A, 0.5 | 18/33 | 0.04 | 0.20 | 0.30 |
| A, 0.5 | 26/117 | 0.04 | 0.08 | 0.20 |
| A, 1.0 | 8/30, 18/33 | 0.04 | not reachable | not reachable |
| A, 1.0 | 26/117 | 0.04 | not reachable (power 0.74) | not reachable (0.79) |
The "det" column is unrealistically optimistic; use the pair/patient columns as the plausible range. Caveats: pairs resampled from LUMIERE only; noise independent across scans; the segmenter disagreement includes definitional bias; real models cannot reach the perfect-information ceiling.
