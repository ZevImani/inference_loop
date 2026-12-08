---
name: infer-review
description: Review a finished inference_loop study (or an older result on disk) and turn it into a dated FINDINGS entry, roadmap ticks, and a recommended next step. Use when the user types /infer-review, or says a job/study finished and asks what it did or how to interpret it. Argument: a results root, a study_plots/paper_plots folder, a submit script, a Slurm job ID, or nothing (find what finished since the last roadmap pass).
---
# /infer-review: interpret a finished study and record it

Target: **$ARGUMENTS**

## 1. Identify what ran
- **Job ID:** `sacct -j <id> -X --format=JobID,JobName%30,State,Elapsed,Timelimit,MaxRSS,ReqMem`. Find the submit script by its `#SBATCH -J` name in `studies/submit_scripts/` (or `archive/`).
- **Results root:** read one run's `config.yaml`, and find the submit script that writes the root (`grep -l <root> studies/submit_scripts/*.sh studies/submit_scripts/archive/*.sh`).
- **Nothing given:** list roots and reports newer than the "Last pass" date in `ROADMAP.md`, plus `sacct -u zimani -S <date>`, and review each one that FINDINGS doesn't cover.
- Read the submit script's header. It says what question the study asks, the grid, the events and seed, and which report script reads it. **State the question in one sentence before looking at any numbers.**
- Don't run `grep -r` or `find` inside `studies/results/`; list run folders with `ls`.

## 2. Check completeness
- Did every run finish? A run is done when `summary/eval.npz` exists (or `summary/summary.npz` for older runs). Compare against the grid in the header.
- If any are missing, find out why: TIMEOUT in `sacct`, the slot guard in `studies/logs/log_<name>_*.log`, or a crash. Give the exact resubmit command (the shared queue skips finished runs) and say whether the missing runs matter for the question.
- Compare `Elapsed` and `MaxRSS` with the script header's estimate. If they differ by more than ~20%, note it for slurm-planner.

## 3. Get the numbers
- If the report `.txt` already exists and is newer than the last run, read it.
- Otherwise the report script needs running. One run's `--plot_only` is fine on the login node. A report that reads many runs needs a compute node, so ask the user for an interactive job ID (global rules).
- Look at the key figures with Read.

## 4. Interpret (apply the conventions in `CLAUDE.md`)
- pz-folded metrics for single-view fits; unfolded for `dual*` studies.
- Paired Δ ± SEM or P(win) against a named reference config, never medians of separate runs.
- With early stopping off (`min_distance=0`), replay any threshold before comparing step counts or times.
- Watch for selection bias (best of N configs on the same events) and for regret picks driven by one outlier dataset.
- For electrons, compare against the vertex initial guess, not against SW.
- Separate what the data shows from what it suggests. Say how big an effect is relative to its SEM.

## 5. Record it
- **`docs/FINDINGS.md`:** add an entry under the right topic, newest first: the date, a one-line headline, the key numbers with uncertainties, the evidence (results roots, report path, job ID), and a tag (`[paper]` / `[explore]` / `[superseded]`). If the result supersedes an older entry, retag that entry and say what replaced it. If it came from the Backfill list, tick the item.
- **`ROADMAP.md`:** tick or annotate the item with the date and job ID. Update "Running / waiting on". Add any follow-up or decision this result raised.
- **`docs/PAPER.md`:** update the figure status if this result feeds a paper figure.
- Don't commit unless the user asks.

## 6. Report to the user
Keep it short:
1. **What it tested**: the question, the grid, and the events.
2. **Answer**: the headline with numbers and uncertainties, plus the figure to look at (file path).
3. **Caveats**: missing runs, selection bias, small N.
4. **Next step**: the recommended follow-up, and a resubmit or new-study command if one is needed (slurm-planner writes new scripts).
