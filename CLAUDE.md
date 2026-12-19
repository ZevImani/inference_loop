# inference_loop: instructions for Claude

Recover a particle's 3D momentum from a 64×64 detector (edep) image by gradient descent through a momentum-conditioned latent diffusion model (LDM). An image-space loss between the generated and target images (sliced W1, or its unbalanced variants) is backpropagated through a differentiable DDIM sampler to `(px, py, pz)`. Protons are the main case and electrons are the extension. Photons have a dataset (`photons64`) and inference code (`particle: photon`, 2026-12-01); their LDM is in training. **The current goal is turning this into a paper.**

Cluster, Python and Slurm rules are in `~/.claude/CLAUDE.md` and apply here. The login node only runs probes. Ask the user for an interactive job for anything that loads the LDM. Never `sbatch` or `scancel`.

## Read first
| File | What it holds | When |
|---|---|---|
| `ROADMAP.md` | Paper goals, what's running, decisions made and needed, checks owed | Start of any session that does more than answer one question |
| `docs/FINDINGS.md` | Every reviewed result, with date, job ID, results root and report path | Before quoting or re-deriving any number. Numbers live here, not in memory |
| `docs/PAPER.md` | Paper outline: each claim → figure → script → data status | When planning studies or figures |
| `README.md` | How to use the library and run studies | Usage questions. Keep it about usage; findings go in `docs/FINDINGS.md` |
| `paper/main.tex` | The paper draft. `paper/` is its own git repo (github.com/ZevImani/inference-loop-paper, synced to Overleaf), gitignored here. Figures go in `paper/images/`; the first paper is in `paper/old_diffusion_paper/`; Claude's notes are in `paper/notes/` (ignored by the paper repo) | Writing or adding figures. Commit and push in that repo only when the user asks |
| `paper_plots/references/renoising_related_work.md` | Renoising method and related-work notes | Method / related-work writing |

## Run
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ldm
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib
python studies/run_study.py -c <study> n_events=N run_name=<name> [inference.key=value ...]   # GPU
python studies/run_study.py --plot_only run_name=<name>     # redraw one run's summary
python -m protoninfer event.npy [--truth px py pz] [key=value ...]                            # GPU
```
- Studies are in `configs/studies/`. Override precedence: paths → `inference/default.yaml` → `particles/<p>.yaml` → `-c` files → `key=value`.
- Report scripts that read many runs (`studies/study_scripts/*`, `studies/study_plots/*/`) count as heavy under the global rules. Run them on a compute node.

## How the code is organised (keep it this way)
- **`protoninfer/`** is the library: optimizer, differentiable generator, losses, initial guesses, config schema. `studies/run_study.py` is the only entry point for dataset-level studies.
- **A new study** is a loader in `studies/common/datasets.py`, a `STUDIES` entry in `studies/common/registry.py`, and `configs/studies/<name>.yaml` (README "Adding a study").
- **A sweep** is a submit script in `studies/submit_scripts/`. It sources `renoise_sweep_lib.sh`, which provides the shared claim queue, time guard, canonical `min_steps` filing and `PACK_EVENTS`. Move finished scripts to `submit_scripts/archive/`.
- **Comparison/report scripts** go in `studies/study_scripts/` and write to `studies/study_plots/<topic>/`, with a `.txt` report next to the PNGs. **Paper-figure scripts** go in `paper_plots/<topic>/`.
- `studies/temp_plots/` is scratch. `archive/` is frozen; don't edit it.
- `latent-diffusion/`, `Proton64_Reco_Model/` and `Proton64_Analysis/` are git submodules (separate repos). Ask before changing them.
- `run_inference.py` / `helper_inference.py` at the root are compatibility shims. New code imports from `protoninfer`.

## Analysis conventions (each of these has caused a wrong conclusion before)
- **Fold pz for single-view fits.** An xy image can't tell the sign of pz. Judge xy-only fits on pz-folded metrics (`|pz|`). Studies whose name starts with `dual` are unfolded. (User decision 2026-11-12. Before the fix, unfolded errors made the init look best.)
- **Compare configs paired**, event by event: same events, same seed. Report Δ ± SEM or a paired-bootstrap P(win). Don't compare medians of separate runs; `comparison.txt` medians misled on 2026-11-11.
- **Sweeps run with `min_distance=0`.** Replay early-stop thresholds offline (`tuning_report.py`, `electron_tuning.py`). Runs with early stopping and runs without don't pair.
- **`eval.npz` EMD of a renoised run scores the chain's own image**, so it is biased toward renoising. Use a fresh-DDIM image metric when image quality matters.
- **The "EMD" in summary files is whatever loss the run used** (SW1 by default).
- **`uemd` values before 2026-11-09 are not comparable** to later ones (params renamed, mass normalisation changed).
- **Selection bias:** a config picked as best of many on the same events is optimistic. Before a number is quoted in the paper, confirm it on held-out events with ≥ 2 seeds.
- **Electrons:** the bar is "beat the vertex initial guess". SW barely constrains electron |p|.

## Results, docs and git
- `studies/results/`, `*.png`, `*.npy` and `*.npz` are **gitignored**, so a result exists only on disk. Once you review a result, log it in `docs/FINDINGS.md` with the date, job ID, results root and report path, in the same session. Tag it `[paper]` (current code, final config, held-out, enough events) or `[explore]`.
- Don't delete or move results roots without asking. Superseded runs are kept as records.
- Big sweeps: `PACK_EVENTS=1`, and check `df -h ~` first (home is tight).
- Keep `ROADMAP.md` current. When a roadmap item finishes, tick it with the date and job ID or commit, in the same session.
- When code changes a documented default or number, update `README.md` (usage) and `docs/FINDINGS.md` (what the change invalidates) in the same commit.
- One commit per logical change, and only when the user asks. Push only when the user says so.
- PNG names: `plot_<script>.png` (global rule).

## The paper draft
- Writing, discussing or editing the draft (its text, claims, figures or references) uses the `/paper` skill (`.claude/skills/paper/SKILL.md`). Its memory lives in `paper/notes/` (local only, never pushed): `DRAFT.md` (draft map, status, open issues), `REFERENCES.md` (one entry per bib key, with verification), `LOG.md` (dated decisions and edits), `STYLE.md` (voice, terminology, markup). Read those before answering, and update them before the session ends.
- `paper/`, `refs/` (downloaded papers) and `.claude/skills/paper/` are gitignored, as in emd_paper (Zev, 2026-12-08). Build the PDF with `.claude/skills/paper/build.sh` (login node is fine).
- **Outside reviewers** (Zev, 2026-12-18): ChatGPT and Gemini review the clean PDF; Codex reviews with full read access and edits its own copy, `paper/_codex/` (rules in `AGENTS.md`). Their reports go in `paper/notes/reviews/` and are triaged with `/paper` (`paper/notes/EXTERNAL_REVIEW.md`). Don't edit `paper/_codex/` or `AGENTS.md` without being asked.

## Claude tooling in this repo
- `/infer-manage [focus]`: one project-management pass (orient, set goals, audit, plan, apply, plan compute, update the roadmap).
- `/infer-review [results root | job ID]`: review a finished study, log its findings, tick the roadmap, propose the follow-up.
- Agents: `code-auditor` (read-only audit of one area) and `slurm-planner` (writes submit scripts sized from `sacct`; never submits).
