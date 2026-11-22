# AGENTS.md — working guide for this repo

**Study reopened November 21, 2026** for an ICWM 2027 submission, after the [retry audit](docs/retry-audit-2026-11-21/RETRY_AUDIT.md) showed the closed study's negative results were unreliable. It had been closed on November 11, 2026, and that record is preserved. New experiments follow `info/research_guardrails.md`. The forty reserved MU patients stay unopened until the paper's single final confirmation. Compute: `mosaic-gpu` (RTX 5090, 32 GB) is re-authorized for this project as of November 21; see the compute section below. Historical host paths and execution instructions below describe prior work, not a claim that those resources remain available.

Research repo: longitudinal glioma MRI using LUMIERE for development and SAILOR for developmental transfer. The research direction is a **JEPA world model for longitudinal MRI**: maintaining a patient-state representation from available observations and predicting aspects of future observations (with uncertainty, conditioned on known interventions where available) while separating acquisition nuisance. The publication target is [ICWM 2027](https://icwm.cc/call-for-papers/) (deadline December 22, 2026 AoE; public single-blind OpenReview, so only aggregate results can appear).

**Before trusting any earlier result, read [`docs/retry-audit-2026-11-21/RETRY_AUDIT.md`](docs/retry-audit-2026-11-21/RETRY_AUDIT.md).** It found that the original LUMIERE masks were a median 10 mm off their images, that early volume targets were dominated by segmentation noise, that forecasting cohorts could not detect the 5% gains they tested for, and that several baselines and controls were broken. The rules added to `info/research_guardrails.md` on November 21, 2026 exist to prevent these failures.

Read `info/README.md` for the documentation map and `info/STUDY_SUMMARY.md` for the final synthesis. `info/RESEARCH_SUMMARY.md` is the dated synthesis through R62. Use `info/TODO.md` for closure and deferred dependencies, and its archived work log for historical decisions, `info/EXPERIMENTS.md` for completed outcomes, `info/METHODS.md` for protocols, and `info/NOTES_AND_INSIGHTS.md` for reasoning. Before implementing a new experiment, follow [`info/research_guardrails.md`](info/research_guardrails.md).

R62 added MU-Glioma-Post for development. Its forty hash-reserved patients remain unopened; do not load their images or segmentation measurements as part of routine development or verification. The fixed membership and cohort roles are documented in `info/METHODS.md`.

## Research direction and workflow rules

1. **Hypothesis-driven world-model research.** Start a new experiment with one capability under test, a falsifiable hypothesis, and matched baselines (including latest-scan-only and persistence controls when testing longitudinal benefit). Respect the prediction-time information cutoff and evaluate anatomically meaningful outputs, not only latent error.
2. **Bound data and target checks to the experiment.** Never bypass known leakage, invalid targets, privacy terms, or broken geometry, but do not let data auditing or infrastructure perfection become an open-ended prerequisite program. Automated masks are development proxies, not expert-verified biological truth.
3. **Keep execution lean — no compliance theater:**
   - **Direct implementation on one branch.** Do not split one experiment across multiple git worktrees, spawn competing design subagents for straightforward code, or run multi-round review gates before testing if the code runs.
   - **Never build custom process/budget-killing supervisors.** Compute budgets are scoping guidelines, not software lockouts. Do not wrap training runs in custom process-tree monitors or hash-locked budget ledgers that abort long GPU runs on transient errors.
   - **Run a quick real-data smoke test first.** If research is explicitly reopened, verify 1–2 real batches end-to-end (load → train step → save/reload → score) on the authorized compute host before launching a multi-seed training matrix.
4. **Measurement checks are triggered, not per experiment.** Label-placement and noise-ceiling checks attach to a data pipeline and target version. Rerun them only for a new data or label source, a new mask-to-image registration path, a new endpoint, or a paper claim. Never join masks to independently registered images by affine alone.
5. **Skepticism applies to nulls too.** Any claimed result states the smallest effect its cohort could detect; below-threshold gates are reported as underpowered. Fair baselines get the same information as persistence. JEPA claims need a matched non-JEPA arm and anatomical decoding, not latent wins. After three consecutive nulls on the same data, review data and targets before trying a new architecture. Full rules: `info/research_guardrails.md`.

## Compute and historical execution

- **GPU host:** `ssh mosaic-gpu`. It has an RTX 5090 (32 GB), 32 CPU cores and about 91 GB RAM, and it was re-authorized for this project on November 21, 2026. Constraints as checked that day:
  - **Disk.** The machine is the operator's own and also hosts their other projects. About 277 GB was free after the user cleared space on November 21. Do not delete other projects' files, and check `df -h ~` before large writes.
  - **Project environment (set up November 21).** The checkout is at `~/experiments/world-model-icwm/repo`, with `.venv` on Python 3.12 and PyTorch 2.11.0+cu128 (the 5090 is Blackwell and needs CUDA 12.8 or later). Versions are pinned in `requirements-gpu.txt`, whose header has the rebuild command. `torchvision` and `hd-bet` are deliberately absent. `dynamic-network-architectures` is installed with `--no-deps`.
  - **Syncing code.** The host has no GitHub access. Run `git bundle create wm.bundle <branch>`, copy the bundle over, then `git pull` from it in the host checkout.
  - **Data.** No project data remains from before the November 11 cleanup; old paths there are historical (see `info/ARTIFACTS.md`).
  - **Known test failures (pre-existing, not environment problems).** The R38 authorization-window and budget tests are tied to dates that have passed. `test_r35_closure` expects a link that the November 11 docs no longer contain. The notebook-pair test needs the `dev` extra.
  - **The GPU can be busy with other jobs.** Check `nvidia-smi` before launching.
- **SAILOR** may be stored and processed on `mosaic-gpu`, which is the operator's own machine (operator decision, November 22, 2026). It must not go to cloud services, public hosts or git.
- **Laptop:** never run heavy tests, feature extraction, or training on this CPU-only laptop.
- **Local laptop:** Use only for lightweight editing, git operations, doc checks, and SSH orchestration.
- **Privacy:** SAILOR is controlled-access. Do not upload SAILOR data to cloud viewers or public hosts. Never commit `data/`, `checkpoints/`, `outputs/`, `.venv/`, or `.env`.

## Layout

- `src/` — library code:
  - `data/` — LUMIERE dataset/collate/splits, SAILOR adapter (`sailor.py`).
  - `model/` — spatial state & dynamics (`spatial_dynamics.py`), BRAINIAC+LoRA, clinical encoders, fusion, temporal transformer, predictor, gap-conditioned horizon head, velocity-field dynamics (`dynamics_field.py`), EMA target, JEPA loss, RANO aux (`heads.py`).
  - `train/` — trainer, baselines.
  - `preprocessing/` — BRAINIAC contract pipeline.
  - `harness/` — modular train/eval harness (`cli`, registries, `ReadoutEvaluator`, `analysis/` for R35–R37 spatial state, delta representation, and spatial dynamics runners).
- `scripts/` — runnable entry points:
  - `run_spatial_dynamics.py` & `run_spatial_noise_ablation.py` — R37 frozen-state spatial dynamics pilot and empirical-change ablation.
  - `harness.py` — unified CLI (`encode`, `eval`, `train <jepa|field|head|lora|cnn3d|cnn2d|readout>`, `run <name>`, `list`).
  - `refresh_research_run.py` — regenerates `info/research_run.html` from aggregate JSON metrics.
  - `build_technical_handbook.py` — builds and checks `info/technical_handbook.html` from `info/handbook/`.
  - `documentation_sources.py` & `render_documentation_coverage.py` — verifies archive hashes, local links, and historical ID coverage.
  - Data & viewer scripts: `preprocess.py`, `preprocess_qa.py`, `bet_repair.py`, `raw_mni_deltas.py`, `view_scans.py`, `shot_viewer.py`.
- `info/` — canonical research record:
  - `TODO.md` — closure status and deferred dependencies; links the archived work log.
  - `STUDY_SUMMARY.md` — final synthesis linking the owning records.
  - `ARTIFACTS.md` — private preservation map and GPU retirement status.
  - `EXPERIMENTS.md` — measurements, controls, uncertainty, corrections, and withdrawals (preserving historical D, A, I, R, G, V, E, and K3 IDs).
  - `METHODS.md` — definitions, fixed protocols, evaluation rules, and reproduction commands.
  - `NOTES_AND_INSIGHTS.md` — reasoning, interpretation, and open questions.
  - `technical_handbook.html` — generated prerequisite-first educational guide (edit `info/handbook/` and run `python3 -B scripts/maintenance/build_technical_handbook.py --check`).
  - `archive/` & `documentation_sources/` — immutable historical records and snapshots. Never edit archived files in place.
- `kaggle/` — legacy/pushable Kaggle notebooks (`.py` is source of truth; keep `.ipynb` synchronized via `uv run --extra dev jupytext --to ipynb <file>.py`).

## Maintain the research documentation

When recording new experimental results or updating docs:

1. **Put each fact in its owning page:** actions/priorities in `info/TODO.md`, measurements/outcomes in `info/EXPERIMENTS.md`, protocols in `info/METHODS.md`, and interpretation in `info/NOTES_AND_INSIGHTS.md`.
2. **Preserve historical integrity:** Keep existing D, A, I, R, G, V, E, and K3 IDs. Do not erase earlier negative or withdrawn results; supersede old statuses with dated entries. Never modify files inside `info/archive/` or `info/documentation_sources/versions/`.
3. **Write plain, direct English:** Define shorthand and keep tables readable. Keep private participant inventories, raw images, predictions, and weights out of git.
4. **Run the fast verification suite before committing doc updates:**
   ```bash
   python3 -B -m unittest discover -s tests -p 'test_documentation*.py' -v
   python3 -B scripts/maintenance/documentation_sources.py verify
   python3 -B scripts/maintenance/build_technical_handbook.py --check
   ```

## Setup & common commands

```bash
uv sync                  # create .venv from uv.lock (uv >= 0.9.8)
uv sync --extra dev      # + jupytext (for notebook pair checks)
uv sync --extra viewer   # + playwright for shot_viewer.py
```

```bash
# Run spatial dynamics unit tests
.venv/bin/python -B -m unittest discover -s tests -p 'test_spatial*.py' -v

# Check notebook pairs (.py <-> .ipynb)
uv run --extra dev python -B scripts/maintenance/check_notebook_pairs.py

# Local scan explorer (client-side NiiVue; binds 127.0.0.1 only)
.venv/bin/python scripts/view_scans.py                                   # SAILOR derivatives
.venv/bin/python scripts/view_scans.py --root data/lumiere_preprocessed  # LUMIERE 96³
```

## Key codebase gotchas

- **Deps**: pin `transformers<5`; never install `torchvision` in the local CPU venv (a skewed build breaks `peft` imports; see D16/D37).
- **Data**: pandas `NaN` is truthy — coerce clinical numerics via explicit `isna` guards. Drop imageless visits; require pixels on both sides of every loss pair.
- **LUMIERE timing**: LUMIERE visit labels use week bins (`week-XXX`), not exact scan-day intervals; suffixes (`-1`, `-2`) indicate visit order within a week, not 1-day gaps.
- **SAILOR**: `-icor` files carry background NaNs (~200 sessions) — prefer base variants; finite-check any new site before encoding. Median inter-visit gap is ~76 days (A14).
- **Gitignore**: anchor data-dir rules (`/data/`, not `data/`) so `src/data/` is never ignored.
- **Figures & HTML**: generate plots from JSON metrics (`info/plots/make_plots.py`), never hardcoded numbers. Visually inspect rendered plots or HTML pages with the image-aware read tool before committing layout changes.

## Enforced agent rules

| Rule | Enforcement |
|---|---|
| Kaggle `.py` notebook sources and executable `.ipynb` pairs must stay synchronized; `.py` is the source of truth. | `uv run --extra dev python scripts/maintenance/check_notebook_pairs.py` (also run in `.github/workflows/notebook-pairs.yml`); regression fixture: `tests/test_notebook_pair_check.py`. |
| Consolidated documentation links, archive hashes, and baseline IDs must remain valid. | `python3 -B scripts/maintenance/documentation_sources.py verify` and `python3 -B -m unittest discover -s tests -p 'test_documentation*.py' -v`. |
