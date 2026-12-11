# Paper roadmap

Living goal tracker, maintained by `/infer-manage` (`.claude/skills/infer-manage/SKILL.md`) and `/infer-review`. Findings and numbers live in `docs/FINDINGS.md`, and the paper outline in `docs/PAPER.md`. This file tracks what's done, what's next, and what's blocked. Pillar numbers match the `docs/PAPER.md` sections.

**Last pass:** 2026-11-29. Set up the roadmap and docs, restructured them around the user's paper plan (D1), and recorded D3, D5, D6 and D7. D2 is deferred and D4 is open. No code changes.

## Critical path
1. **Final proton config (P4)** → every proton result (P4–P7) is rerun on it.
2. **Multi-particle code (P8)** is the largest engineering item. It can be built in parallel with the P4–P7 runs.
3. **Photon LDM training** (outside this repo) blocks the photon parts of P2 and all of P9.

## Running / waiting on
- 2026-12-10 (late): **both are pending** (`squeue`): proton_joint **1259631** (est. start 2026-12-11 14:00) and dual_vs_single L2 arm **1259632** (est. 19:20). **1259631 must be cancelled and resubmitted:** it was submitted before `target_threshold: 0.05` became the proton default (commit 0849f2c), so its 6 completion runs and the repro would fit cut targets while the 20 finished runs did not. `submit_proton_joint.sh` now passes `inference.target_threshold=null` to every run (dry-run checked). Resubmit with the same command (under P4): `sbatch --array=0-1 -t 0-05:15 --mem=10G studies/submit_scripts/submit_proton_joint.sh`. 1259632 is unaffected (it passes `target_threshold=0.05` explicitly, like the finished dual_vs_single runs).
- 2026-12-10 (evening): two submissions handed to Zev for overnight, both written and dry-run checked: the joint-study completion + repro run (`submit_proton_joint.sh`, 2 GPUs, ~4.5 h) and the P3 L2 arm (`submit_dual_vs_single.sh`, 1 GPU, ~4.2 h). Commands are under P4 and P3.
- 2026-12-10: dual_vs_single is complete (duals job 892386, singles job 1104297, all 16 runs) and reviewed (FINDINGS §3, §5, §6).
- 2026-12-10: pe_vs_photon_ematched (job 829433) finished and reviewed (FINDINGS §5). Nothing of ours is queued.
- 2026-12-09: photon_first (job 767283, 9 runs + plot job 767340) finished and reviewed (FINDINGS §4). Nothing of ours is running.
- 2026-12-08: pe_vs_photon (job 42196) finished and reviewed.
- Nothing in the queue (`squeue` empty 2026-11-29). The last jobs reviewed were 60387188 (proton joint), 60387155 (electron power) and 60384557 (λ 2/4/5), on 2026-11-16/17.
- Photon LDM: training, job 65096616 (started 2026-11-30, 150 epochs, ~13 h; at epoch ~67 on 2026-12-01). Dataset `photons64` inspected 2026-11-29.

## Next up

### P2: LDM generates physically meaningful particles
- [ ] **Reuse the first paper's evaluation** (`paper/old_diffusion_paper/main.tex`, "Evaluating Quality" and "Results": SSNet, FID, physics comparisons of charge, length and width, mode-collapse checks with EMD/L2 nearest neighbours, W1 goodness of fit). Apply the same metrics to the LDM so the two papers are directly comparable, and cite the first paper for the method.
- [ ] **Observables, real vs generated**, per particle at matched momenta (generate from the val momenta):
  - protons: range vs KE, total deposited energy vs KE, dE/dx along the track (Bragg peak), width, projected angle;
  - electrons: shower extent and energy;
  - photons: conversion opening angle and energy split.
  Check what `Proton64_Analysis` already computes, and reuse it. Done = one figure per particle, plus a `.txt` of KS / ratio numbers. Needs a GPU node for generation.
- [ ] **Conditioning fidelity:** reco ResNet on generated vs real images (`paper_plots/pz_degeneracy/test_reco/`, Aug 2026; redo on the current checkpoints).
- [ ] Tail rates: kink fraction in generated vs real samples. This is the motivation for P5.
- [ ] Architecture/training table from the latent-diffusion configs, for all three particles.
- [ ] Photons once their LDM exists (blocked).

### P3: Inference loop and why OT
- [ ] **L2 vs OT loss landscape** on the current LDM: loss and gradient vs momentum offset for L2, SW, Sinkhorn and suw1. Redo `paper_plots/compare_losses/l2_vs_emd/` (Jun 2026, old LDM).
- [ ] **L2 in real inference:** one paired run with `loss.name=l2`, final config otherwise, ~128 val events. Done = a paired Δ table in FINDINGS §1.
  - **2026-12-10: added to `submit_dual_vs_single.sh`** as `single-l2-s10_e04-seed{0,1}` on `heldout_val256` / `heldout_kinked256` (4 runs; they pair with the finished single-view suw1/SW runs). `dual_vs_single_report.py` now prints an "OT loss − L2, single view" paired block. Submit: `sbatch --array=0 -t 0-04:50 studies/submit_scripts/submit_dual_vs_single.sh`. Then rerun the report and `/infer-review`.
- [ ] Backfill the SW vs Sinkhorn numbers (`/infer-review paper_plots/compare_losses/slicedW_vs_emd`).
- [ ] Update `paper_plots/pseudocode/pseudocode.tex` to the final config.

### P4: Single-proton inference (critical path)
- [ ] **Finish the joint study.** Resubmit `sbatch studies/submit_scripts/submit_proton_joint.sh`; finished runs are skipped. Six runs are missing: `suw1_l3-s10_e03`, `sw-s10_e01`, `suw1_l3-s10_e01` × {val256, kinked256}. The runs took 4–6 h against the 3–5 h estimate, so have slurm-planner check `-t` first.
  - **2026-12-10: sized and ready.** The 6 runs plus a reproducibility run (`val256_joint_repro/suw1_l3-s10_e04`: the 20 finished runs used the 2026-11-14 working tree, so compare the repro event by event with `val256_joint/suw1_l3-s10_e04` before pairing new runs with old). Submit: `sbatch --array=0-1 -t 0-05:15 --mem=10G studies/submit_scripts/submit_proton_joint.sh`.
- [ ] **Adopt the final config** (D2, deferred by the user). The lead is `suw1_l3-s10_e04`. Then:
  - set it in `configs/inference/default.yaml` and the README "Defaults" section;
  - calibrate `min_distance` for suw1, which inherits SW's uncalibrated 0.14.
- [ ] **Held-out headline:** the top 2–3 configs on unused events (val `event_offset ≥ 512`; kinked 256–511, though the kinked512 renoise sweeps saw those), 2 seeds, `min_distance=0`. Done = a `[paper]` table and recovered-vs-truth figures.
  - **2026-12-10: `suw1_l3-s10_e04` and `sw-s10_e04` done** as the single arm of dual_vs_single (job 1104297; FINDINGS §3): held-out val mean |Δp| 61.6 / 62.5 MeV/c vs 64.4 on the tuning events, so no selection-bias optimism. Per-run recovered-vs-truth plots are in each run's `summary/`. Left: decide whether a third config is needed (D2), and build the `[paper]` table.
- [ ] Resolution vs KE and vs dip angle (from the headline runs; no new GPU time).
- [ ] Baselines on the same events: hull init and reco ResNet (`run_reco_val.py`). Answers the old TODO question about NPML (D4).
- [ ] Robustness to the start for protons: angle/|p| jitter and random init (mirrors the electron weak-init study).
- [ ] `use_pmag`: val −13 MeV but kinked +25. Drop it, or improve the proton |p| guess (it starts 24% low, with 75% of tracks on the bound).

### P5: Renoising and kinked events
- [ ] **Renoise-level figure, val vs kinked**, from the joint study plus the held-out runs: |Δp| and s/event vs end fraction, and none vs step.
- [ ] **Mechanism figure:** kinked example events, generated image over the steps, from pure noise vs renoised. Backfill `rare_tail_events/` first and reuse its plots if they're current.
- [ ] Tie this to the P2 tail-rate measurement ("the LDM seldom draws kinks from noise").

### P6: Two-proton tracks, small opening angles
- [ ] Rerun the `angles` study on the final config: stratified opening angles including < 10°, ≥ 256 pairs. Use a permutation-matched metric. Backfill `angle_test_0to25deg` for comparison.
- [ ] **Renoise shared-latent check:** `z_clean` is encoded from the summed image and shared by both tracks (`protoninfer/optimize.py:386–421`). Run renoise on vs off, and a per-track-latent variant if it hurts. The per-track latent is also needed for P8.

### P7: Dual projection gets pz
- [x] **Proton two-projection study (paper V A; self-contained task, open for any session, added 2026-12-10).** **Done 2026-12-10 (jobs 892386 + 1104297; FINDINGS §5; `studies/study_plots/dual_proton/`).** Still owed from it: the xz-width caveat probe (below) and the `/paper` handoff for V A and `tab:single`. The draft's Single Proton section has a *Two projections* paragraph with no numbers, and `tab:single` should gain two-projection columns (paper/notes/DRAFT.md issue 21; docs/PAPER.md §7). No current-code result exists: `dual_proj128_default`, `dual_val128_threshold` and `dual_kinked64_*` are pre-refactor and on the FINDINGS backfill list (use them only as a sanity comparison).
  - **Question:** on the same events, how much does adding the xz view improve the proton fit over the xy view alone, and does it get the sign of pz right?
  - **Events (checked 2026-12-10):** `edep_protons64_xy_xz` (study `dual_proj`, `paths.datasets.dual_proj`) has 121 batches × 128 = 15 488 events, and its `batch_N` xy images and `batch_mom_N` are **bit-identical** to `edep_protons64_v2/edep_val` (study `val`) for batches 0–7 (events 0–1023). So `val` and `dual_proj` at the same `event_offset` are the same events and pair directly. Use held-out val `event_offset=512 n_events=256` (as the P4 headline). Kinked: `kinked` / `dual_kinked` share `kinked512{,_xz,_mom}.npy`; use events 256–511 (`event_offset=256 n_events=256`; the kinked512 renoise sweeps saw them, so say so).
  - **Arms (paired: same events, same seed; seeds 0 and 1):** single-view suw1 λ3 (`-c val` / `-c kinked`), two-projection suw1 λ3 (`-c dual_proj` / `-c dual_kinked`). Optional: the same two with SW, to show the energy term's role per view. Final proton config: `inference.loss.name=sliced_uw1 inference.loss.kwargs.lam=3 inference.renoise.schedule=step inference.renoise.frac=1.0 inference.renoise.min=0.4 inference.min_distance=0`, plus `inference.target_threshold=0.05` (confirmed by Zev 2026-12-10; now the proton default); keep it identical across arms either way. If P4 adopts a different final config, use that.
  - **Metrics:** paired Δ ± SEM (or paired-bootstrap P(win)) for |Δp|, |pz| error and 3D angle with pz folded (fair to single view); for the two-projection arm also signed pz error, pz-sign accuracy (fraction with sign(p̂z) = sign(pz), excluding |pz| < ~20 MeV/c), unfolded 3D angle and |p| bias. Medians alongside. Write a report script `studies/study_scripts/dual_vs_single_report.py` → `studies/study_plots/dual_proton/` (`dual_vs_single.txt` + `plot_dual_vs_single.png`).
  - **Compute:** GPU, long → a submit script, not an interactive job. Ask the `slurm-planner` agent to write `studies/submit_scripts/submit_dual_vs_single.sh` from `submit_dual_val256_renoise_sweep.sh` (sources `renoise_sweep_lib.sh`; `PACK_EVENTS=1`; 2 dual or 4 single runs per A100; old timing 1.22 s/step at 2 dual per GPU, but size from `sacct` of recent jobs). Check `df -h ~` first. Never sbatch; give the user the command.
  - **2026-12-10: script written,** `studies/submit_scripts/submit_dual_vs_single.sh` (not yet submitted). 16 runs: {single, dual} × {suw1 λ3, SW} × seeds {0, 1} × {val 512–767, kinked 256–511}, renoise step 1.0 → 0.4, `min_distance=0`, `target_threshold=0.05` (override with `TTHR`). Roots `heldout_val256/`, `heldout_kinked256/`. 2 GPUs, `-t 11h`; the dual timing is estimated (1.3× single, per Zev; photon job 767283 measured 1.6×), so log the measured proton dual s/event in FINDINGS §6. The single-view runs double as the P4 held-out headline for suw1_l3-s10_e04 and sw-s10_e04.
  - **2026-12-10: job 892386 ran the 8 duals only** (8.0–8.2 h each at 4/GPU, 2.0× single, not 1.3×). The time guard then had too little time left for the singles. Dual results are in FINDINGS §5: pz sign 100% on val and 97–98% on kinked; median 3D angle 2.4° on val and 3.6–4.0° on kinked; suw1 beats SW on val by 3.8 ± 1.6 MeV/c and ties on kinked. **Next:** resubmit for the singles (`sbatch --array=0-1 -t 0-04:45 studies/submit_scripts/submit_dual_vs_single.sh`; finished runs are skipped), then write `dual_vs_single_report.py` and run the paired comparison.
  - **2026-12-10: singles resubmitted (job 1104297). Report script written:** `studies/study_scripts/dual_vs_single_report.py` (login node, ~7 s). It skips unfinished runs, asserts every run has the same truth momenta (the pairing), lists any inference-config difference between arms, and reports per run, pz sign by |pz| bin, paired dual − single and suw1 − sw (per seed and seed average, ± SEM, bootstrap P(better); unfolded rows too for dual vs dual), and seed agreement. Tested on the 8 duals (it reproduces the FINDINGS §5 dual numbers) and with stand-in single runs. **When 1104297 ends:** `python studies/study_scripts/dual_vs_single_report.py studies/results/heldout_val256 studies/results/heldout_kinked256` → `studies/study_plots/dual_proton/`, then `/infer-review`.
  - **2026-12-10: job 1104297 finished the 8 singles; report run** (`studies/study_plots/dual_proton/dual_vs_single.txt`). Paired dual − single, suw1 λ3, folded: val |Δp| −32.9 ± 4.2 MeV/c, 3D −5.5 ± 0.8°; kinked −32.5 ± 3.0, −4.6 ± 0.5°. The pz sign is right 97–100% of the time. The energy term matters only for a single view (single-view SW flattens steep tracks into the plane). FINDINGS §5.
  - [ ] **Hand to a `/paper` session:** numbers for V A's *Two projections* paragraph and two-projection columns in `tab:single` (DRAFT issue 21).
  - [ ] **Caveat to check and state:** the simulated diffusion width depends on the depth coordinate, which differs between the xy and xz views (DRAFT issue 8), so the xz ↔ (px, pz, py) equivalence the fit assumes is approximate. A cheap probe: compare the xz images' track-width distribution with the xy images' at matched angles.
  - **Done when:** a FINDINGS §5 entry (date, job ID, results roots, report path; `[paper]` candidate if held out with 2 seeds), PAPER.md §7 status updated, this item ticked, and the numbers handed to a `/paper` session for V A and `tab:single`.
- [ ] Electron two-projection fit on the current code (`-c electron_dual`; only the 2026-11-04 first tests exist), for paper V D.
### P8: Proton + electron events (TBD; needs code)
- **2026-12-08:** p+e code verified on GPU (job 27803).
  - Single-particle and p+p fits are bit-identical to `639e775`.
  - Smoke test passed: both hypotheses on both event sets, then rescore and report.
  - The look-alike photons are matched (FINDINGS §5).
  - Preliminary results (job 45002, 16 p+e + 8 photons, SW1; FINDINGS §5):
    - shape-only AUC 0.77 on the co-linear set, and suw1 separates perfectly;
    - the p+e fit improves the electron 3D direction (42° → 15°) but not proton pz or electron |p|.
  - **Full runs done (2026-12-08, job 42196; FINDINGS §5):** p+e fit (128 overlays, pz folded) improves the 3D direction: proton 21.7° → 18.4° (SW) / 9.7° (suw1 λ10), electron 32.8° → 20.4° / 17.7°. suw1 λ10 beats SW on proton 3D by 8.9° ± 1.3° (paired). Electron |p| stays loose.
- [x] **Multi-particle fit** (2026-12-08, job 27803; design in `~/.claude/plans/tender-noodling-koala.md`): `inference.tracks=[proton,electron]` with one LDM per track, per-track mom_scale, KE bounds and renoise latent (each encoded by its own AE), and `init.method: pe`. Cost: 46–48 s/event, 16.1 GiB at batch 32 on a MIG slice (FINDINGS §6). The original requirements:
  - one `DifferentiableLDMGenerator` per track, with each track's own `Particle` constants, `mom_scale` and KE bounds;
  - per-track renoise latents, each encoded by that particle's own AE (the proton and electron AEs have different latent spaces, so a shared `z_clean` is wrong here);
  - a mixed initial guess (vertex for the electron, hull for the proton);
  - config: a per-track particle list.
  Two LDMs on one GPU need ~2× memory (check against FINDINGS §6). Write the design in plan mode before coding.
- [x] **Mixed dataset** (2026-12-08): `datasets/pe_dataset/build_pe_dataset.py` → `pe_val.npz`, 128 p+e overlays from val batches 100–139, 64 at a 3D angle < 10° and 64 at 10–90°. Checked: proton, electron and photon val images all share the vertex (31.5, 31.5), the axes and MeV units. Edep: p+e 73–149 MeV, photons < ~70 MeV (5–95%).
- [ ] Choose the shared λ (D7: one loss for all particles). Protons prefer suw1 λ=3, electrons λ=10. A λ scan on both particles with the same metric would settle it, and the loss-at-truth study (P7b) may decide it.

### P9: Particle-hypothesis comparison (TBD; needs P8 and the photon LDM)
- [ ] **Model-order study** (D6). Fit known 1-, 2- and 3-track events with 1, 2 and 3 tracks, and plot the loss drop from n to n+1 tracks. Calibrate the "elbow" threshold on these events and report a confusion matrix of chosen vs true order against opening angle. Start with protons (p+p data and code exist); this needs no new particle types.
- [ ] **Equal-order comparison** (γ vs e+p): compare against each type's calibrated loss distribution, since the floors differ.
  - 2026-12-08: set up with SW1 look-alike photons for the 64 co-linear p+e overlays.
  - Metric: fresh-sample rescoring of both hypotheses (`hypothesis_rescore.py`, which also scores at the truth for the per-type floors).
  - User decisions: SW1 (shape) is the headline, and suw1 is the energy-aware upper bound; the hypotheses are γ and p+e only.
  - **Full runs done (2026-12-08, job 42196; FINDINGS §5):**
    - Shape only (SW fit + SW score): AUC 0.70 [0.61, 0.79], co-linear p+e vs matched γ.
    - With energy (suw1 λ10 score): 0.997.
    - The suw1 λ10 *fit* arm drives the fits to their momentum bounds, so it isn't a shape test.
    - Owed before quoting: a second seed. The ΔL > 0 threshold misclassifies photons (p+e has 6 parameters against γ's 3), so a calibrated threshold is still needed.
- [ ] **Conventional dE/dx benchmark** for the γ vs p+e AUC: `studies/study_scripts/dedx_benchmark.py` (written 2026-12-09, CPU only), output `studies/study_plots/pe_vs_photon/dedx/`.
  - Trunk dE/dx, 4 cm × 1 cm box from the shower start, 2-view 3D correction, with an L scan. Ring ("whole-image") dE/dx profile, absolute and normalized. Likelihood ratios trained on `photons64/val_labeled` (Compton/pair labels) and electrons / p+e overlays. Scored on the same 64 + 128 events as ΔL.
  - A `--quick` smoke run passed on the login node (`studies/temp_plots/dedx_dev/quick/`; too few training events to quote).
  - [x] Full run (2026-12-09, job 823242; FINDINGS §5): matched co-linear AUC V1 0.90, V3 0.94, V4 0.998, V5 0.85, which beats SW ΔL 0.70. The summed p+e trunk is in the overflow because of the proton, and the original matched photons deposit about ⅓ of the p+e energy.
- [ ] **Energy-matched γ vs p+e** (Zev, 2026-12-09: do this first; a γ+p overlay alternative comes later; new high-energy photons are ruled out because they aren't contained in the crop).
  - [x] Data (2026-12-09, job 823242): `pe_val_ematched.npz` (p+e deposit ≤ 85 MeV, 69–84 MeV) and `pe_photon_matches_ematched.npz` (deposit ±5%, then SW1). dE/dx benchmark on it: V4 0.68, V3 0.79, V1 0.94, boosted rings ~0.98 (FINDINGS §5).
  - [x] LDM fits + rescore (2026-12-10, job 829433; FINDINGS §5): shape-only SW AUC **0.84 [0.77, 0.91]** (original set 0.70), above V3/V4/V5 (0.67–0.79), below V1 electron-alone trunk (0.94) and boosted rings (0.98). Energy-aware scoring fails here (0.60–0.73): the γ fit runs to the 110 MeV bound (45/64 photons in the suw1 arm) because the photon LDM is ~12% low in energy. Protons at the KE floor: ≤ 4 events, not a problem.
  - [x] `dedx_benchmark.py --tag ematched` with ΔL (2026-12-10, job 884623): paired, ΔL SW is below V1 electron-trunk dE/dx (−0.10 [−0.18, −0.01]) and boosted rings (−0.14), ties the summed trunk V3 (+0.06 [−0.05, +0.16]).
  - [ ] Second seed: only if a ΔL AUC is quoted as a number in the paper (CLAUDE.md rule). It can't change the ematched comparison to V1/V6. Needs a seed option in `submit_pe_vs_photon.sh` (the root name has no seed suffix). On hold pending the decision below.
  - [ ] **Decide (Zev):** keep γ vs p+e as a paper result? On equal energy, shape-only ΔL doesn't beat a standard electron-trunk dE/dx. Options: drop it, report it as a limitation, or keep only the model-order study (P9 first item).
  - [ ] Decide: is the energy-aware γ vs p+e test worth keeping? On equal energy it needs the photon LDM's energy deficit fixed (or `ke_max` raised past 110 with a per-type floor calibration).
- [ ] Hypothesis set: γ, e, p, p+e, p+p. The headline ambiguity is e + overlapping p vs γ, as a function of opening angle.
- [ ] Decide whether this replaces the planned `particle_identifier/` (empty folder; blob-based particle-type guess idea from 2026-11-11).

### P10: Cost, limitations, extras
- [ ] Remeasure s/step and memory on the final config, and vs the number of tracks / generators.
- [ ] Goodness-of-fit as a failure flag: does the final loss (or the spread over restarts) predict |Δp|?
- [ ] Optional: cross-simulator check on PILArNet (`datasets/pilarnet_hdf5`).

### P7b: Single electrons and photons (D3: own subsection)
- [ ] **Loss at truth vs loss at the fit.** This is the study that justifies the user's claim that, for electrons, the right momentum does not give the lowest-EMD image.
  - **2026-12-09 (job 827103, FINDINGS §4): truth / init / fit rescoring done for e and γ** (`paper_plots/loss_at_truth/`). Electrons: confirmed (suw1 fit < truth in 71%, log ratio −0.19 ± 0.03; SW1 −0.10 ± 0.03). Photons: no (the loss is flat across truth, init and fit). Still owed: the |p| scan at the true direction, and the proton control.
  - **2026-12-09 (job 837857):** proper scoring rule (`es_sw`, `es_suw1`) tested by rescoring: it doesn't put the truth ahead (electron es_suw1 fit vs truth −0.27 ± 0.04). Reframed: "fit < truth" is expected of any fit; the claim to make is "init ≈ truth under the loss". edep-sim benchmark (job 830189): the vertex guess is at the shower-randomness floor, and LDM samples are 4–9% less spread than Geant4. Geant4 truth/init/fit oracle **done** (2026-12-10, jobs 847084 + 861783, FINDINGS §4): Geant4 also ties init and truth and also prefers the fit's momenta (electron suw1 −0.24 ± 0.04), so the limit is the information the image loss extracts from one shower, not the LDM.
  - [ ] **Decision for Zev (D9):** for e/γ, (a) report the information limit and frame inference as recovery from weak starts + hypothesis testing, and/or (b) try a guess-anchored fit (prior on p from the vertex-guess resolution) and/or a near-vertex-weighted loss. The |p| scan and the proton control are less urgent now.
  - Score every event's loss with fresh LDM samples (same B, same seed) at three momenta: the true momentum, the initial guess, and the final fit.
  - Also scan |p|/|p_true| ∈ [0.5, 1.5] at the true direction.
  - If loss(fit) < loss(truth) in most electron events, and the scan's minimum sits away from 1, the optimizer is doing its job and the objective is what's biased. The bias lives in the LDM and loss, not in the inference.
  - Run the same on protons as the control (expected minimum near truth), and with SW vs suw1. This shows whether the mass term moves the minimum toward the truth, which feeds D7.
  - Existing hint (2026-11-04): best-of-32 SW1 at the true |p| has median 0.98, vs 0.78 at 1.3×|p|.
  - Code needed: an `init.method: truth` diagnostic, or `initial_momenta` passed in from a file, used with `init_only=true`. The |p| scan can reuse `init.fixed_pmag` / `pmag_scale` with `init_only`.
  - Candidate cause to check: showers above ~50 MeV leave the 19.2 cm crop.
- [ ] Constant renoise hadn't plateaued at 0.5. A short const 0.6–0.8 scan would settle it.
- [x] Photon inference code (2026-12-01): `particle: photon` (`particles.py`, `particles/photon.yaml`), studies `photon_val` / `photon_dual`, `models.photon` + `datasets.photon_val` in `paths.yaml`, and a calibrated vertex guess (FINDINGS §2). Also `studies/study_scripts/ldm_check.py` (any particle) and `submit_photon_first.sh`. `tuning_report.py` reports photons with and without the near-empty events.
- [ ] **Photons, once the LDM finishes** (in order):
  1. [x] Training finished 2026-12-01 (job 65096616, 150 epochs). The final `last.ckpt` was copied to `ldm_ckpts/photons64_cLDM/checkpoints/epoch=000150.ckpt` on 2026-12-02, and `paths.yaml` points there.
  2. [x] `ldm_check.py --particle photon` (2026-12-01, job 65274381; FINDINGS §4): direction right, energy ~12% low, |p| constraint one-sided. [x] `--particle electron` as the reference (2026-12-01, job 65274381): electron energy matches real, so the photon deficit is the photon LDM's; the one-sided |p| scan is shared by e and γ.
  3. [x] First fits, 12 events, suw1 λ10 (2026-12-01, `photon_val12_first`): they don't beat the vertex start, as for electrons.
  4. [x] `submit_photon_first.sh` (2026-12-09, job 767283; FINDINGS §4): 128 val events, loss / renoise / init / dual. **No config beats the vertex start** (λ10: +7.6 ± 2.1 MeV, +4.3 ± 2.3° 3D paired; dual +17.9 ± 2.4°). |p| runs up (19–35% at `ke_max`). `const05` is least bad and 2× cheaper; SW is worst. Random starts reach ~10° xy / ~20° 3D, the same floor as every other start. Same story as electrons. Move the script to `archive/`.
  4b. [ ] **Follow-up (decision for Zev):** before more photon tuning, run the P7b loss-at-truth / |p|-scan study on photons too (it reuses the same `init_only` code). It tells us whether to fix the objective (energy deficit, crop leakage) or stop at the "recovers from weak starts" framing. A const 0.6–0.8 scan is the cheap tuning option if wanted.
  5. Confirm the photon vertex-guess constants on the full 40 + 40 batches (CPU node, minutes).
  6. P2 photon observables (conversion opening angle, energy split) are not covered by `ldm_check.py` and still need their own script.
  7. **Labelled photon val set** (user generating it; saver fixed separately, D8). Once it exists: add it to `paths.yaml`, let the photon loaders carry the label, then break the LDM check (type mix vs E, energy deficit) and the fit errors down by type. The P2 conversion observables use only pair events.

### Paper draft (`paper/main.tex`)
- [x] Reconcile the template's section list with `docs/PAPER.md`. **2026-12-09 (Zev):** the draft follows Zev's outline (Intro; Datasets; LDM incl. renoising; Inference incl. EMD; Results: single proton, multiple proton, renoising; Discussion: multi-particle, improvements, applications; Conclusions). Target journal PRD. Still open: where LDM fidelity tests and two-projection results go; electrons "TBD".
- [ ] Fill sections as their evidence becomes `[paper]`. **2026-12-02:** Claude drafted Methods (LDM §, Inference §, with an LDM hyperparameter table and Algorithm 1), uncommitted. All of it is marked with `\cl{}`/`claudeblock` (teal); numbers are `\clnum` ([paper] candidate) or `\clexp` ([explore], superscript E), and open questions are `\clnote` (macros and a grep counter in the preamble). The user rewrites; open notes include AdamW's default weight decay 0.01 in `_run_sgd_core`, `--scale_lr`, checkpoint selection, LPIPS on 1-channel images, and the xz-view equivalence.
- [ ] Bring in `\bibliography` from the first paper's `mybib_v2.bib`. 2026-12-02: `\bibliography{mybib}` enabled, with 3 entries copied over (rombach2022high, thaler2019physicsemd, genevay2018learning). Missing references are marked `\clcite{}` (DDPM, DDIM, SDEdit, AdamW, FIRE, sliced W, KR/unbalanced OT). **2026-12-09:** all six `\clcite`s replaced with verified entries (7 added); the KR norm still needs a citation, and Paper 1 isn't cited yet. Paper writing now follows the `/paper` skill (notes in gitignored `paper/`).
- [ ] One script per paper figure under `paper_plots/<section>/`, writing into `paper/images/`.
- [ ] **2026-12-09: every section drafted** (Claude; committed in the paper repo as `95db953`, 2026-12-09) with 8 placeholder figures. Each placeholder names the figure script to write: `paper_plots/{datasets,ldm_fidelity,single_proton}/`, loss-landscape redo (`compare_losses/l2_vs_emd`), two-proton, renoise example (`rare_tail_events`), kinked fit with/without warm start, p+e. Results numbers are all `[explore]` (joint study 60387188, p+e 42196) until the held-out runs above exist.
- [x] **Pixel-cut mismatch (found 2026-12-09):** **Done 2026-12-10: Zev confirmed the 0.05 cut for the final proton config; `target_threshold: 0.05` is now the proton default (`default.yaml` + `InferenceConfig`), `null` for electron, photon and p+e.** simulated images are cut at 0.005 MeV, but `particles.py` zeroes generated proton pixels below 0.05 MeV and targets aren't cut at 0.05 (~20% of lit proton pixels lie between). **Measured 2026-12-09: 0.24% of proton energy, SW₁ shift 0.003 px (FINDINGS §7). The user is inclined to cut proton targets at 0.05.** **2026-12-10: `inference.target_threshold` added** (default null; refused for mixed-particle fits). **Checked on the LDM (job 849603, FINDINGS §7): the cut moves the |p| minimum by < 0.1 MeV/c.** Recommendation: use `inference.target_threshold=0.05` in every final proton run for consistency (user to confirm); no earlier result needs rerunning for this.
- [ ] **New Overleaf project from the paper repo (2026-12-09):** repo cleaned (template leftovers removed, `e6396fa`; `old_diffusion_paper/` kept, it fits Overleaf's GitHub-sync limits: ~0.55 MB editable text of 7 MB, ~12 MB total of the 100 MB recommended) and the draft committed (`95db953`). Owed (Zev): `git push` from the cluster's paper repo, then Overleaf New Project → Import from GitHub; unlink any old Overleaf project from this repo.
- [x] **2026-12-09 scope (user):** electrons and photons in the paper; LDM fidelity in the LDM section; two projections in every data and results section; abstract covers all results; `paper/` is the single paper folder (repo + `notes/`). Drafted the same day (paper/notes/LOG.md 2026-12-09 (4)).
- [ ] Compute owed by the new text: proton LDM fidelity figure (`paper_plots/ldm_fidelity/`, Paper 1 metrics); proton two-projection vs single-view paired study (**P7, written up as a self-contained task**); electron two-projection fit on current code (P7); held-out electron/photon runs.
- [ ] Log the dataset facts read on 2026-12-09 (diffusion kernel, kink-filter acceptance 734/198 038, kinked512 ranges) in FINDINGS §7.

## Decisions
- **Made:**
  - 2026-11-02: dual `min_distance` default doubled (per-view cut).
  - 2026-11-05: electron |p| init uses the log-linear fit clipped to KE 10–100.
  - Nov 2026: tighter early-stop thresholds reverted.
  - 2026-11-12: the pz sign doesn't matter for single-view fits; judge on folded metrics.
  - 2026-11-16: suw1 λ=3 for protons.
  - 2026-11-17: protons and kinked protons share inference settings; electrons may differ.
  - **2026-11-29 (D1) Scope**, in order: LDM fidelity (p, e, γ) → loop + why OT → single protons → renoising for kinked → two protons → dual projection for pz → p+e events (TBD) → hypothesis comparison (TBD).
  - **2026-11-29 (D3)** Single electrons get their own results subsection. **Photons are included** alongside them, since they share electron-like (EM shower) characteristics.
  - **2026-11-29 (D5)** The draft lives in `paper/`, a separate git repo (github.com/ZevImani/inference-loop-paper, synced to Overleaf). It is gitignored in inference_loop. It uses revtex4-2 (APS), with authors Imani, Wongjirad and Aeron, and the working title "Conditional Generation and Inference of Single Particle LArTPC Events Using Latent Diffusion Models". Figures go in its `images/` folder, so they're tracked there. The first paper (score-based diffusion, PRD) is in `old_diffusion_paper/`.
  - **2026-11-29 (D6)** Hypothesis testing is by comparing the EMD-type loss: **model order selection**. A 2-track image is fit much better by 2 tracks than by 1, while a 3rd track adds little, so the elbow sets the order. Implementation notes for P9:
    - calibrate what counts as "much improvement" on events of known order;
    - at equal order (e.g. γ vs e+p), loss floors differ by particle type (the electron SW floor at truth is ~10× the proton one), so compare against per-type calibrated loss distributions rather than raw values.
  - **2026-12-02 (D8)** Photon scattering type (Compton / pair / photoelectric): **keep the photon LDM conditioned on momentum only.** The type is an outcome of the physics rather than a property of the photon, so the unlabelled model is the right likelihood for fitting p. Types are not conditioned on and get no separate LDMs. The labels are used for diagnostics only: the old ROOT files are gone, so the user is generating a new labelled photon val set. Revisit type conditioning (with label dropout) only if the per-type checks show the LDM mis-modelling one type, or if identifying the type becomes a P9 result.
  - **2026-11-29 (D7)** One loss for all particles; it follows from D6. The shared λ still has to be chosen (P8): protons prefer λ=3 (λ=10 ties on val but is −14 MeV worse on kinked), electrons prefer λ=10.
- **Needed (user):**
  - **D2 Final proton config: deferred** (user, 2026-11-29: "momentum worse than the initial guess"). That symptom is electron-only. On protons, `suw1_l3-s10_e04` takes |Δp|/|p| from 0.52 (init) to 0.12 on val and from 0.41 to 0.15 on kinked, and the 3D angle from 31° to 6.5° on val (FINDINGS §3). Revisit once the electron loss-at-truth study is in, if it changes the loss choice through D7.
  - **D4 Baselines:** what to compare the inference against, so a reader can judge whether its accuracy is good. Candidates:
    - (a) the initial guess (hull or vertex): the trivial reference;
    - (b) a direct CNN regressor (the `Proton64_Reco_Model` ResNet, image → momentum in one pass): what referees will ask about;
    - (c) results already shown at NPML, if they used a different method or config.
    Recommendation: (a) + (b).

## Verification owed
- [ ] `tests/` is documented in the README but doesn't exist. Restore it or drop it from the README.
- [ ] `newton_pz` crashes at `optimize.py:298` (2026-10-23). Fix it or remove the option.
- [ ] `init.fixed_pmag` was never GPU-tested.
- [ ] `submit_renoise_mps_benchmark.sh` (MPS) was never run.

## Housekeeping
- [ ] **About a month of work is uncommitted** (last commit 34cd1de, 2026-10-27; mixed staged and unstaged changes). Commit it before the P8 code work starts.
- [ ] README layout table: `pz_degeneracy/`, `mcmc_inference/` and `loss_surface_probes/` have moved.
- [ ] Retire the root `TODO` (Oct 2026). Its live items are in P5 and P7.
- [ ] `studies/study_scripts/compare_options.py` docstring (lines 20–21) still shows the old `studies/options_study/` path.
- [ ] Work through the Backfill list at the end of `docs/FINDINGS.md`.
