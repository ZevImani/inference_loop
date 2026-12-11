# Paper roadmap

Living goal tracker, maintained by `/infer-manage` (`.claude/skills/infer-manage/SKILL.md`) and `/infer-review`. Findings and numbers live in `docs/FINDINGS.md`, and the paper outline in `docs/PAPER.md`. This file tracks what's done, what's next, and what's blocked. Pillar numbers match the `docs/PAPER.md` sections.

**Last pass:** 2026-11-29. Set up the roadmap and docs, restructured them around the user's paper plan (D1), and recorded D3, D5, D6 and D7. D2 is deferred and D4 is open. No code changes.

## Critical path
1. **Final proton config (P4)** → every proton result (P4–P7) is rerun on it.
2. **Multi-particle code (P8)** is the largest engineering item. It can be built in parallel with the P4–P7 runs.
3. **Photon LDM training** (outside this repo) blocks the photon parts of P2 and all of P9.

## Running / waiting on
- Nothing in the queue (`squeue` empty 2026-11-29). The last jobs reviewed were 60387188 (proton joint), 60387155 (electron power) and 60384557 (λ 2/4/5), on 2026-11-16/17.
- Photon LDM: training, job 65096616 (started 2026-11-30, 150 epochs, ~13 h; at epoch ~67 on 2026-12-01). Dataset `photons64` inspected 2026-11-29.

## Next up

### P2: LDM generates physically meaningful particles
- [ ] **Reuse the first paper's evaluation** (`overleaf/inference-loop-paper/old_diffusion_paper/main.tex`, "Evaluating Quality" and "Results": SSNet, FID, physics comparisons of charge, length and width, mode-collapse checks with EMD/L2 nearest neighbours, W1 goodness of fit). Apply the same metrics to the LDM so the two papers are directly comparable, and cite the first paper for the method.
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
- [ ] Backfill the SW vs Sinkhorn numbers (`/infer-review paper_plots/compare_losses/slicedW_vs_emd`).
- [ ] Update `paper_plots/pseudocode/pseudocode.tex` to the final config.

### P4: Single-proton inference (critical path)
- [ ] **Finish the joint study.** Resubmit `sbatch studies/submit_scripts/submit_proton_joint.sh`; finished runs are skipped. Six runs are missing: `suw1_l3-s10_e03`, `sw-s10_e01`, `suw1_l3-s10_e01` × {val256, kinked256}. The runs took 4–6 h against the 3–5 h estimate, so have slurm-planner check `-t` first.
- [ ] **Adopt the final config** (D2, deferred by the user). The lead is `suw1_l3-s10_e04`. Then:
  - set it in `configs/inference/default.yaml` and the README "Defaults" section;
  - calibrate `min_distance` for suw1, which inherits SW's uncalibrated 0.14.
- [ ] **Held-out headline:** the top 2–3 configs on unused events (val `event_offset ≥ 512`; kinked 256–511, though the kinked512 renoise sweeps saw those), 2 seeds, `min_distance=0`. Done = a `[paper]` table and recovered-vs-truth figures.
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
- [ ] **New study: dual vs single-view suw1 on the same events** (`edep_protons64_xy_xz`). Compare on |pz| error (fair to single view), sign accuracy, signed pz, and 3D angle. Arms: single SW, single suw1, dual SW, dual suw1. `submit_dual_val256_renoise_sweep.sh` is the starting point.
- [ ] Dual kinked: the config exists, but there's no submit script.

### P8: Proton + electron events (TBD; needs code)
- **2026-12-08:** p+e code verified on GPU (job 27803).
  - Single-particle and p+p fits are bit-identical to `639e775`.
  - Smoke test passed: both hypotheses on both event sets, then rescore and report.
  - The look-alike photons are matched (FINDINGS §5).
  - Next: the full runs, `studies/submit_scripts/submit_pe_vs_photon.sh`.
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
  - Waiting on the full runs.
- [ ] Hypothesis set: γ, e, p, p+e, p+p. The headline ambiguity is e + overlapping p vs γ, as a function of opening angle.
- [ ] Decide whether this replaces the planned `particle_identifier/` (empty folder; blob-based particle-type guess idea from 2026-11-11).

### P10: Cost, limitations, extras
- [ ] Remeasure s/step and memory on the final config, and vs the number of tracks / generators.
- [ ] Goodness-of-fit as a failure flag: does the final loss (or the spread over restarts) predict |Δp|?
- [ ] Optional: cross-simulator check on PILArNet (`datasets/pilarnet_hdf5`).

### P7b: Single electrons and photons (D3: own subsection)
- [ ] **Loss at truth vs loss at the fit.** This is the study that justifies the user's claim that, for electrons, the right momentum does not give the lowest-EMD image.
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
  4. `sbatch studies/submit_scripts/submit_photon_first.sh` (2 GPUs, ~3.5 h): loss (sw, suw1 λ3/λ10), renoise, init robustness, dual.
  5. Confirm the photon vertex-guess constants on the full 40 + 40 batches (CPU node, minutes).
  6. P2 photon observables (conversion opening angle, energy split) are not covered by `ldm_check.py` and still need their own script.
  7. **Labelled photon val set** (user generating it; saver fixed separately, D8). Once it exists: add it to `paths.yaml`, let the photon loaders carry the label, then break the LDM check (type mix vs E, energy deficit) and the fit errors down by type. The P2 conversion observables use only pair events.

### Paper draft (`overleaf/inference-loop-paper/main.tex`)
- [ ] Reconcile the template's section list with `docs/PAPER.md`. The template puts renoising under the LDM section, has "Proton Scatterings" (= kinked?) under Datasets, and has multi-particle under Discussion. The plan has p+e and hypothesis testing as results.
- [ ] Fill sections as their evidence becomes `[paper]`. **2026-12-02:** Claude drafted Methods (LDM §, Inference §, with an LDM hyperparameter table and Algorithm 1), uncommitted. All of it is marked with `\cl{}`/`claudeblock` (teal); numbers are `\clnum` ([paper] candidate) or `\clexp` ([explore], superscript E), and open questions are `\clnote` (macros and a grep counter in the preamble). The user rewrites; open notes include AdamW's default weight decay 0.01 in `_run_sgd_core`, `--scale_lr`, checkpoint selection, LPIPS on 1-channel images, and the xz-view equivalence.
- [ ] Bring in `\bibliography` from the first paper's `mybib_v2.bib`. 2026-12-02: `\bibliography{mybib}` enabled, with 3 entries copied over (rombach2022high, thaler2019physicsemd, genevay2018learning). Missing references are marked `\clcite{}` (DDPM, DDIM, SDEdit, AdamW, FIRE, sliced W, KR/unbalanced OT).
- [ ] One script per paper figure under `paper_plots/<section>/`, writing into `overleaf/inference-loop-paper/images/`.
- [x] **Pixel-cut mismatch (found 2026-12-09):** **Done 2026-12-10: Zev confirmed the 0.05 cut for the final proton config; `target_threshold: 0.05` is now the proton default (`default.yaml` + `InferenceConfig`), `null` for electron, photon and p+e.** simulated images are cut at 0.005 MeV, but `particles.py` zeroes generated proton pixels below 0.05 MeV and targets aren't cut at 0.05 (~20% of lit proton pixels lie between). **Measured 2026-12-09: 0.24% of proton energy, SW₁ shift 0.003 px (FINDINGS §7). The user is inclined to cut proton targets at 0.05.** **2026-12-10: `inference.target_threshold` added** (default null; refused for mixed-particle fits). **Checked on the LDM (job 849603, FINDINGS §7): the cut moves the |p| minimum by < 0.1 MeV/c.** Recommendation: use `inference.target_threshold=0.05` in every final proton run for consistency (user to confirm); no earlier result needs rerunning for this.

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
  - **2026-11-29 (D5)** The draft lives in `overleaf/inference-loop-paper/`, a separate git repo (github.com/ZevImani/inference-loop-paper, synced to Overleaf). It is gitignored in inference_loop. It uses revtex4-2 (APS), with authors Imani, Wongjirad and Aeron, and the working title "Conditional Generation and Inference of Single Particle LArTPC Events Using Latent Diffusion Models". Figures go in its `images/` folder, so they're tracked there. The first paper (score-based diffusion, PRD) is in `old_diffusion_paper/`.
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
