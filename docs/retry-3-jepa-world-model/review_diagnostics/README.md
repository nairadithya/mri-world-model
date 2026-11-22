# Review diagnostics (November 22, 2026; exploratory)

These scripts and their patient-free outputs come from an independent review session. They were copied here from a temporary scratchpad so that the record can cite them. They ran on the GPU host on synthetic tuning folds 0–3 and MU development pairs only. Fold 4 and the reserved patients were not touched.

- `diag_v2_cue.*`: is control v2's cue visible in the frozen tokens, and is the rule learnable by a linear readout that encodes it? Findings: cue probe 0.94–0.96 per-pair AUROC; the rule-aware readout scored 0.903 against C+A's 0.733.
- `diag_pw_trace.*`: AUROC and cross-entropy traces of the amendment 13 network on the control. Training AUROC reaches 1.0 by step 500, and held-out AUROC peaks at about 0.67–0.71 near step 300.
- `diag_real_endpoint.*`: what the real MU endpoint measures. Distance alone scores 0.775 of geometry's 0.810, and 60% of positives sit in the adjacent shell. Post hoc margin labels give C − G +0.026 [0.014, 0.039].
