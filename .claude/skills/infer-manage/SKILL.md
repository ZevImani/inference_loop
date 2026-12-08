---
name: infer-manage
description: Project-manager pass for the inference_loop paper. Reads ROADMAP.md, picks the goals that move the paper most, optionally runs parallel code audits, applies approved changes as small commits, has slurm-planner write submit scripts for the compute those goals need, then updates ROADMAP.md, docs/FINDINGS.md and docs/PAPER.md. Use when the user types /infer-manage (optionally with a focus such as "audit protoninfer", "jobs", "paper", or a goal).
---
# /infer-manage: one project-management pass

Optional focus from the user: **$ARGUMENTS**
- Empty: run every step.
- `audit [area]`: steps 1, 3, 4, 5, 6 and 8.
- `jobs` or `plan jobs`: steps 1, 2, 7 and 8.
- `paper`: steps 1, 2 and 8, plus a pass over `docs/PAPER.md`. For each section, update figure status, flag claims whose evidence is `[explore]`, and list the runs needed to make them `[paper]`.
- Anything else: treat it as the goal for this pass.

## 1. Orient (do this yourself; it takes a few tool calls)
- Read `ROADMAP.md`, `CLAUDE.md`, and the `docs/FINDINGS.md` sections relevant to the focus.
- Run `git status --short | head -40`, `git log --oneline -5`, and `squeue -u zimani`.
- Find what finished since the "Last pass" date in `ROADMAP.md`:
  - `sacct -u zimani -S <date> -X --format=JobID,JobName%30,State,Elapsed,Timelimit,MaxRSS`
  - `ls -lt --time-style=+%F studies/results | head`
  - new `.txt` reports under `studies/study_plots/`
  Don't `grep -r` or `find` inside `studies/results/`: it holds thousands of per-event files and the command will time out. List roots instead.
- If a study finished and FINDINGS has no entry for it, review it first, following `.claude/skills/infer-review/SKILL.md`. A result can change the goals.
- If the working tree has changes you didn't make in this session, don't commit around them. Ask whether to commit them first, since another session may be mid-edit. (As of 2026-11-29 about a month of work was uncommitted; see ROADMAP Housekeeping.)

## 2. Set goals
- From `ROADMAP.md`, propose the **1–3 goals** that move the paper most. Unblocked items on the critical path come first. Pillar 2 (final proton config) blocks most of pillar 3.
- For each goal, say what "done" means: a file, a figure, a FINDINGS entry tagged `[paper]`, or a number.
- If `ROADMAP.md` lists a decision only the user can make ("Decisions → Needed") that blocks a goal, ask it now with `AskUserQuestion`.
- Confirm the goals with the user before spending compute or making large edits.

## 3. Audit (parallel subagents, only if the goals touch code)
Launch `code-auditor` agents **in one message** so they run concurrently, one per relevant area:
- `protoninfer/` (optimizer, generator, losses, initial guess, config)
- `studies/` (runner, datasets, summary, `run_study.py`, `study_scripts/`)
- `submit_scripts` (`studies/submit_scripts/` + `renoise_sweep_lib.sh`)
- `paper_plots/` (figure scripts that will feed the paper)

Use at most four agents. If the focus names one area, audit only that area. Each prompt names the area and the current goals.

## 4. Verify (yourself; don't skip this)
Subagents can be confidently wrong. For every finding you'd act on:
- Open the cited lines and rerun the cited grep.
- Drop findings that don't hold. Downgrade "dead" to "unclear" if anything dynamic could reach the code: the `STUDIES` registry, `get_loss_fn` name strings, config keys, or `getattr`.
- Sort the survivors:
  - **Safe**: no numerical change (dead code, doc fixes, identical refactors).
  - **Numerical**: changes inference output. List the results roots and FINDINGS entries it invalidates.
  - **Perf**: same numbers, faster. Needs an equivalence check on a node (same seed, same events, diff the `summary.npz` arrays).

## 5. Plan and get approval
Present the verified list in plan mode (`EnterPlanMode`), grouped as above. Give the location, change, risk and check for each item. Wait for approval; the user may approve only some items.

## 6. Apply
- One commit per logical change, with the attribution line. Commit locally only; push only when the user says so.
- Run `python -m py_compile` on touched files.
- Anything that loads the LDM needs a compute node. Ask the user for an interactive job ID, check it with `squeue` / `scontrol show job`, and run with `srun --jobid=<ID> --overlap -n1 ...`. If no node is available, commit with "unverified: <check>" in the message and add the check to "Verification owed".
- Never move or delete anything under `studies/results/`, `archive/` or `paper_plots/*/results/` without asking.
- Update `README.md` (usage) and `docs/FINDINGS.md` (what a numerical change invalidates) in the same commit as the code.

## 7. Compute plan (subagent)
If the goals need runs, launch the `slurm-planner` agent. Give it the goal, the configs and overrides, the events (`n_events`, `event_offset`, seed), and any timings you already know. When it returns:
- Check its scripts: the sizing arithmetic, the `-o` path, the conda / `LD_LIBRARY_PATH` lines, the GPU count (≤ 3 at once across everything queued), and the resubmission behaviour.
- Commit the scripts if the user wants them committed.
- Give the user the exact `sbatch` commands. Never run `sbatch`, `scancel` or a submit script yourself.

## 8. Update the docs
- `ROADMAP.md`: tick or annotate finished items with the date and job ID or commit. Add new items and decisions. Keep "Running / waiting on" current, and set "Last pass" to today, with one line on what this pass did.
- `docs/FINDINGS.md`: one entry per reviewed result, with the tag `[paper]`, `[explore]` or `[superseded]`.
- `docs/PAPER.md`: update the figure status codes the pass changed.
- If you learned something that matters in future sessions and isn't in the repo (e.g. a user preference about framing), save it to auto-memory too.

## 9. Report
End with a short summary:
- what was done (commits, files)
- what's running, and what the user should submit (exact commands)
- what's waiting on the user (decisions, job IDs, verification owed)
- the suggested next `/infer-manage` focus
