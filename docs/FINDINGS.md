# Findings log

Every reviewed result, newest first within each topic. Results folders and PNGs are gitignored, so this file is the durable record. Each entry gives the date, the result, the evidence (results root, report file, job ID), and a tag:
- `[paper]`: current code and final config, enough events, confirmed on held-out events. Can be quoted.
- `[explore]`: real, but exploratory: old code or config, best-of-many on the same events, or small N.
- `[superseded]`: kept for the record. Says what replaced it.

Metric conventions are in `CLAUDE.md` ("Analysis conventions"). Unless an entry says otherwise, |Δp| is in MeV/c and pz-folded for single-view fits.

First compiled 2026-11-29 from Claude's auto-memory notes and the README. Entries from before that date reflect what those notes recorded. The **Backfill** section at the end lists results that exist on disk but were never written up.

---

## 1. Losses

- **2026-11-16 · λ for `sliced_uw1` (suw1), protons.** Paired |Δp| vs SW: λ=2 −56±10, λ=3 −61±9, λ=4 −53±9, λ=5 −39±9. Flat over λ 1–4, worse from 5. λ=10 ≈ 0, λ=30 +35. **Keep λ=3.** `sw_mass` λ=3: −58±10. Early stopping at ~16–19 steps gains a little more. Evidence: `studies/results/val128_unbal_lam`, job 60384557 (λ 2/4/5), `studies/study_scripts/plot_lambda_sweep.py`. `[explore]` (128 events, best-of-scan).
- **2026-11-11 · Unbalanced losses in inference.** `swmass_l3` and `suw1_l3` tie on val128 and kinked64. Both cut val |p| error vs SW by ~11 MeV (~3σ, unfolded at the time) but have worse angles. On kinked both lose to SW at the default renoise (resolved by renoising: §3). The `comparison.txt` medians made swmass look better; that was misleading. Evidence: `val128_unbal_loss`, `kinked64_unbal_loss`, `submit_unbalanced_loss.sh`. `[superseded]` by the folded λ scan above and the joint study (§3).
- **2026-11-09 · Unbalanced loss study (no inference).** All sanity checks pass. suw1 λ 3–10 tracks exact Kantorovich–Rubinstein well (sweep Spearman 0.993 at λ=3) and sharpens the pz/|p| basins ~40–70% over SW. λ=30 gives bumpy curves. Cost per image as recorded: SW 0.11, suw1 0.59, uemd ~30 ms (units of the first two not stated in the note; check `plot_timing.png`). The 1D DP is launch-bound. Evidence: `paper_plots/compare_losses/unbalanced_sliced/` (`unbalanced_study.py`, `plot_ldm_sweeps*.png`, `plot_val_agreement.png`, `plot_timing.png`), job 59312897. `[paper]` candidate for the loss section (a method property, not a tuned result).
- **2026-11-09 · Loss definitions changed.** Added `sw_mass` = min(r,1)·SW1 + λ|r−1| with r = M_gen/M_tgt, and `sliced_uw1` = exact 1D KR per projection via a Viterbi DP over the dual. `uemd` params were renamed (`blur`/`reach`) and it is now divided by target mass, so earlier values are not comparable. The old default reach 0.5 px does almost no transport.
- **Oct 2026 · SW1 vs Sinkhorn EMD.** Default switched to SW1 (L = 64). Sinkhorn adds ~1.16 s/step (~2× slower per step). Evidence: `paper_plots/compare_losses/slicedW_vs_emd/` (agreement, exact, n_proj sweeps, timing). **Numbers not yet logged → Backfill.**
- **Nov 2026 · Early-stop thresholds.** Defaults are SW 0.14 and EMD 0.056, doubled for dual fits. The tighter ROC-derived cuts (SW 0.064, EMD 0.0165) almost never triggered and gave no |Δp| change (paired Wilcoxon p = 0.29–0.97). With EMD on val128, run time rose 33%. Reverted. Evidence: `dual_val128_threshold`, `dual_kinked64_threshold`, `val128_threshold`, `kinked64_threshold`; README "Defaults". `[explore]`. **suw1 thresholds are uncalibrated (inherit 0.14).**

## 2. Initial guess

- **2026-11-13 · Proton hull guess |p|.** The hull guess (`use_pmag=false`) starts 24% low in |p|, with 75% of tracks on the KE bound. Evidence: audit in the `submit_proton_joint.sh` header. `[explore]`.
- **2026-12-01 · Photon initial guess** (no LDM needed). photons64 crops are centred on the first interaction, so the electron vertex method carries over with the vertex at (31.5, 31.5).
  - Vertex guess: fit on val batches 0–7, tested on 100–107 (1024 events each, a probe-sized fit). The centroid within 3 px (pixels > 0.1 MeV) gives a median xy direction error of 3.4°, with 68% within 8.1° and the 90th percentile near 90° (the near-empty events). 3D: 13.4° from xy alone (pz folded), 4.9° from xy + xz. sinθ uses k = 1.22 MeV/px, about 2× the electron value, since a conversion puts two tracks at the vertex; median abs error 0.071. |p|: the log-linear fit has median |r−1| 0.26, against 0.30 for the power law and 0.20 for gradient boosting (the ceiling).
  - Hull (fallback): best at a 0.3 MeV cut, with a 13.4° xy error. It is 46° at 0.005 MeV because of the Compton halo, and it fails on 8% of events.
  - **Near-empty photons:** 8.0% of events deposit < 10% of E in the crop, and 23% deposit < 50% (median deposited fraction 0.71). The vertex guess returns `None` on 4 of the first 64 events (Σ < 0.5 MeV), and inference falls back to a random start for them.
  - Evidence: `paper_plots/photon_initial_guess/` (`photon_guess_constants.json`, PNGs); constants in `protoninfer/particles.py`. To confirm, rerun with the default 40 + 40 batches on a CPU node. `[explore]`.
- **2026-11-05 · Electron vertex guess** (`init.method=vertex`). The vertex is always the pixel corner (31.5, 31.5). The energy-weighted centroid within 4 px gives a median xy direction error of 0.97° (hull: 9.4°). sinθ = min(1, 0.58·2/E(r<2)) has a median abs error of 0.053. A 6-feature log-linear |p| fit (clipped to KE 10–100) has median |r−1| 0.28 (power law 0.35; the user prefers log-linear). Two-view 3D median error is 2.0°. Evidence: `paper_plots/electron_inital_guess/plot_electron_initial_guess.py` + PNGs. `[paper]` candidate.
- **Jul–Aug 2026 · Convex-hull guess and reco-model baseline.** Evidence: `paper_plots/initial_guess/convex_hull_guess/`, `paper_plots/initial_guess/reco_model_val/` (reco ResNet on truth vs LDM images; Aug 2026 runs). **Numbers not yet logged → Backfill.**

## 3. Renoising and hyperparameters (protons)

- **2026-12-10 · Held-out check of the lead config: single-view `suw1_l3-s10_e04` holds up on unused events, so the tuning numbers were not optimistic** (job 1104297, single arm of `submit_dual_vs_single.sh`; val events 512–767 and kinked 256–511, seeds 0 / 1, `target_threshold=0.05`; pz folded). Val: mean |Δp| 61.6 ± 4.6 / 62.5 ± 4.7 MeV/c (tuning events: 64.4), median |Δp|/|p| 0.094 / 0.098 (0.116), median 3D angle 5.4° / 5.5° (6.5°), |p| bias +0.4%. Kinked: mean 76.1 ± 3.9 / 77.8 ± 3.5 (75.3), median |Δp|/|p| 0.160 / 0.165 (0.154), 3D 9.1° / 9.5° (8.8°). `sw-s10_e04` on the same events: val 145.0 ± 7.0 / 143.6 ± 6.9, kinked 81.1 / 80.6; paired suw1 − SW val −82.3 ± 6.5, kinked −3.9 ± 2.9 (the joint study's "~75 on val, tie on kinked" reproduces). Tuning and held-out events differ, so the comparison in brackets is unpaired. Evidence: as in the §5 entry of the same date; `studies/study_plots/dual_proton/dual_vs_single.txt`. `[paper]` candidate for the P4 headline (2 seeds; the kinked events were seen by the kinked512 sweeps).

- **2026-11-29 · Proton fits beat the initial guess by about 4×** (read from `studies/results/{val256_joint,kinked256_joint}/proton_tuning.txt`; pz folded; final step).
  - `suw1_l3-s10_e04`: val |Δp|/|p| 0.521 → 0.116, 3D angle 31.0° → 6.5°, |p| bias −0.236 → +0.007, on-bound 75% → 3.1%. Kinked: 0.406 → 0.154, 21.2° → 8.8°.
  - SW runs end around 0.30–0.32 on val, so the unbalanced loss is what fixes |p|. xy angle 4.7° → 1.1°.
  - Contrast with electrons (§4), where no fit beats the vertex start.
  `[explore]` (same events as the selection).

- **2026-11-16 · Joint loss × renoise study** (256 val + 256 kinked, seed 0, `min_distance=0`). Only 20/26 runs finished: the slot guard skipped `suw1_l3-s10_e03`, `sw-s10_e01` and `suw1_l3-s10_e01` on both datasets (s10_e01 is the current default). Results:
  - suw1 beats SW by ~75 MeV on val at every renoise.
  - With step 1.0→0.4 (`s10_e04`), suw1_l3 ties SW on kinked (75.3 vs 75.6), so renoising fixes the unbalanced loss's kinked deficit.
  - The report's worst-of-two-regret pick is `suw1_l10-s10_e04`, but paired `suw1_l3-s10_e04` vs l10 is val +2±5 and kinked −14±3.5. **`suw1_l3-s10_e04` is the better choice** (val 64.4 / kinked 75.3 MeV mean; 3D angle 6.5° / 8.8°). The regret pick is distorted by pmag's val outlier.
  - `use_pmag` is dataset-dependent: val −13 MeV (4.9°), kinked +25.
  Evidence: `studies/results/{val256_joint,kinked256_joint}`, job 60387188, `studies/study_plots/joint_proton/joint_report.txt`. `[explore]` (best-of-grid, not held out).
- **2026-11-04 · Renoise sweeps with SW** (val512, kinked512). Rank xy fits on |Δp_xy| or folded |Δp|: pz is ~95% of |Δp| on val and moves the other way on kinked.
  - val512: nothing beats no renoise on p_xy. High fractions tie it, and the then-default step 1.0→0.1 is +12 MeV worse.
  - kinked512: the default is 12 MeV better and 2.5× faster.
  Evidence: `studies/study_plots/renoising/renoise_{val512,kinked512,across}.txt`, `val512_renoise_window*`, `kinked512_renoise_window*`, `kinked512_sub256_*`. `[superseded]` for config choice by the joint study. Still the evidence for "renoising speeds up the fit".
- **2026-11-04 · min_steps.** Reports in `studies/study_plots/min_steps/min_steps_{val512,kinked512}.txt` (job via `submit_min_steps512.sh`). Matters only when the end fraction is < 0.3. **Numbers not yet logged → Backfill.**
- **Oct 2026 · Early renoise studies** (constant / lr schedules, val128, kinked64, dual kinked64). Evidence: `studies/aggregate_renoise/*.png`. `[superseded]`.

## 4. Electrons

- **2026-12-10 · Geant4 oracle: physics showers rank truth, initial guess and fit the same way the LDM does** (CPU job 847084 for the simulation, GPU job 861783 for scoring; `studies/edep_bench/oracle_report.py`). 32 independent edep-sim showers at each event's true momentum, initial guess and best-fit momentum (the `suw1_l10-const05` runs; 126 e and 114 γ events with deposited fraction ≥ 0.1), each scored against the real event exactly as the LDM samples were. Mean log ratio ± SEM; "lower" = fraction of events where the first scores better.
  - **Electrons:** init vs truth ties under Geant4 too: SW1 −0.002 ± 0.021, suw1 +0.069 ± 0.033, es_sw −0.061 ± 0.033, es_suw1 +0.030 ± 0.044. Fit vs truth is more negative with Geant4 than with the LDM: SW1 −0.142 ± 0.027 (LDM −0.097), suw1 −0.236 ± 0.040 (LDM −0.189), es_suw1 −0.353 ± 0.049 (fit better in 79%; LDM −0.271).
  - **Photons:** flat under Geant4 as under the LDM: SW1 init vs truth −0.021 ± 0.026, fit vs truth −0.027 ± 0.026. Only the energy-aware losses prefer the truth to the init: suw1 +0.074 ± 0.030, es_suw1 +0.101 ± 0.043 (LDM +0.054 ± 0.020, +0.026 ± 0.031).
  - **Conclusion: the LDM is not what limits electron and photon fits.** Real physics, scored by the same image losses, can't tell a 38%-off initial guess from the truth either, and it confirms that the momenta the fit found match each individual shower better than the true momentum does. One shower image, summarized by SW1 / suw1 (plain or proper), carries too little information about p to refine the vertex guess. That is a property of the loss on stochastic showers, so no generator or optimizer change will fix it. The vertex guess does better because it reads the trunk near the vertex, which the whole-image loss dilutes. Ways forward: anchor the fit to the guess (prior), restrict or weight the loss toward the near-vertex trunk, or use a learned summary statistic.
  - Evidence: `studies/edep_bench/oracle_report.txt`, data `studies/edep_bench/data/{electron,photon}_{truth,init,fit}/` (~1 GB, gitignored), logs `studies/logs/log_edep_bench_initfit_847084.log`, `studies/logs/log_oracle_report_861783.log`. `[explore]` (one seed of fits, 32 showers per momentum).
- **2026-12-09 · Energy score (proper scoring rule) doesn't change the truth/init/fit ranking** (GPU job 837857; `paper_plots/loss_at_truth/loss_at_truth.py`, same events, seeds and 32 fresh LDM samples as the entry below, base scores reproduced exactly). New losses `es_sw` / `es_suw1` in `protoninfer/losses.py`: mean D(x, y) − ½ mean D(x, x′) over all sample pairs; value and gradient checked against a direct all-pairs computation (`studies/temp_plots/es_check.py`: values equal, gradient rel. err 2e-4 SW1, 7e-3 suw1).
  - **Electrons**, mean log ratio ± SEM: es_sw fit vs truth −0.116 ± 0.043 (fit lower in 55%; plain SW1 −0.098 ± 0.028), init vs truth −0.060 ± 0.036. es_suw1 fit vs truth −0.272 ± 0.043 (72%; plain suw1 −0.191 ± 0.034), init vs truth −0.025 ± 0.039. Fit samples are a little less spread than truth samples (log P(fit)/P(truth) −0.059 ± 0.021 SW1, −0.098 ± 0.031 suw1), but subtracting the spread doesn't move the truth ahead.
  - **Photons:** still flat. es_sw fit vs truth −0.009 ± 0.036, init vs truth −0.011 ± 0.032; es_suw1 −0.026 ± 0.034 and +0.027 ± 0.030.
  - **Reading:** the improper-score explanation is ruled out; it doesn't account for the electron results. Correction to the entry below: a fitted momentum always scores at least as well as the truth on the event it was fitted to, so "fit < truth" is not by itself evidence of a biased objective. The informative facts are that (a) the loss can't tell the initial guess (|Δp|/|p| ≈ 0.38) from the truth, with plain or proper scores, and (b) momenta far from the truth match the individual event better than the truth does. Both say one shower image carries little information about p under these losses. The Geant4 version of this test (`studies/edep_bench/oracle_report.py`) separates "the LDM is wrong" from "the information isn't in the image".
  - Evidence: `paper_plots/loss_at_truth/{plot_loss_at_truth_es_sw.png, plot_loss_at_truth_es_suw1_l10.png, loss_at_truth.txt, loss_at_truth_{electron,photon}.npz}` (the pre-energy-score files are kept as `*_v1_no_es.*`), log `studies/logs/log_loss_at_truth_es_837857.log`. `[explore]`.
- **2026-12-09 · edep-sim fixed-momentum benchmark: Geant4 showers at each event's true momentum** (CPU job 830189). For the 128 electron and 128 photon val events of the `suw1_l10-const05` runs, 32 independent showers each at the true momentum, with the photons64 / electrons64 settings and `event_saver.py` crop (`studies/edep_bench/`: `make_macros.py`, `run_bench.sh`, `in_container.sh`; 127 of 128 batches per particle). Validated first: the saved momentum equals the requested one (saver `[x,y,z]` = edep `(pz,py,px)`; electron gun energy = KE), and the showers start at the crop centre with centroids matching the real event's. Events with deposited fraction ≥ 0.1 (127 e, 115 γ).
  - **The vertex guess is at the shower-randomness floor:** median |Δp|/|p| and 3D angle on the real events 0.377 / 7.8° (e) and 0.359 / 10.0° (γ); on Geant4 showers at the same true momenta 0.380 / 9.0° and 0.364 / 12.0°, with matching distributions (`plot_edep_bench_report.png`). At one fixed momentum, the guess's |Δp|/|p| varies with std 0.19 (e) / 0.28 (γ) from shower to shower.
  - **Deposited fraction Σ/|p|:** e real 0.602 vs Geant4 0.620; γ real 0.756 vs Geant4 0.707 (within-event std 0.15 / 0.23; Geant4 photons include the near-empty ones the real-event cut removes). Against the LDM check's 0.64 for generated photons, the photon LDM is still ~10% low.
  - **LDM vs physics:** mean loss of fresh LDM samples at the truth vs the real event, against the same for Geant4 showers: log(LDM/Geant4) suw1 −0.093 ± 0.014 (e), −0.038 ± 0.019 (γ); SW1 −0.063 ± 0.011 (e), −0.089 ± 0.021 (γ). LDM samples are 4–9% closer to the event than independent physics showers: slightly less variable than Geant4 (the 10-step DDIM sampler), but not grossly wrong. Geant4 self-spread E D(X,X′) (SW1) 3.42 (e) / 5.38 (γ) vs 3.21 / 4.72 to the real event.
  - Not done yet: Geant4 showers at the initial-guess and fit momenta (the physics version of the truth/init/fit test); ~16k more events, ~45 min of saver on one core.
  - Evidence: `studies/edep_bench/{edep_bench_report.txt, plot_edep_bench_report.png}`, data `studies/edep_bench/data/{electron,photon}_truth/` (324 MB, gitignored), logs `studies/logs/log_edep_bench_truth_830189.log`, `studies/edep_bench/data/*.{sim,saver}.log`. `[explore]`.
- **2026-12-09 · Loss at truth vs initial guess vs fit, electrons and photons** (GPU job 827103; `paper_plots/loss_at_truth/loss_at_truth.py`). Runs: `electron_val128_renoise_unbal/suw1_l10-const05` and `photon_val128_renoise/suw1_l10-const05` (128 val events each, same fit settings). Each event's true momentum, initial guess (`mom_path[0]`) and best fit step (`mom_path[argmin dist_path]`) was rescored with 32 fresh pure-noise LDM samples, the same noise for all three (seed 1000 + event), against the target with SW1 and suw1 λ10. Mean-of-32 per momentum; paired over events with deposited fraction ≥ 0.1 (127 e, 115 γ). Mean log ratio ± SEM.
  - **Electrons: the objective prefers the fit to the truth** (see the 2026-12-09 energy-score entry above: this is expected of any fit and is not by itself a bias; the informative part is that init and truth tie). suw1 λ10: L(fit)/L(init) −0.229 ± 0.033 (fit lower in 72%), L(fit)/L(truth) −0.191 ± 0.034 (71%), and init ties truth (+0.038 ± 0.029; init lower in 46%). SW1 agrees at half the size: fit/init −0.102 ± 0.028 (66%), fit/truth −0.098 ± 0.028 (63%). The fit's |Δp|/|p| (median 0.376) is no better than the start's (0.381), so lower loss doesn't mean better momentum. This is the P7b claim, for the truth/init/fit part.
  - **Photons: the loss barely tells the three apart.** suw1 λ10: fit/init −0.038 ± 0.025 (62%; 1.5 SEM), fit/truth +0.016 ± 0.023 (52%), and the truth beats the start (init/truth +0.054 ± 0.020; init lower in 38%). SW1: every ratio within 1 SEM of 0 (fit < init 52%, fit < truth 50%). Photon fits wander on a near-flat loss rather than descending to a biased minimum. That is a different mechanism from electrons, so the electron sentence doesn't carry over to photons.
  - Per-event noise: the mean of 32 has a relative SEM of 8% (e) and 8–12% (γ), comparable to the differences between the three momenta. The example panels are therefore noisy, and the all-events column is the evidence. Electron example 106 goes the other way; the examples were picked by true |p| quantile before the outcome was known. Under suw1, 7% of photon samples (3% electron) sit at the λ = 10 ceiling (near-empty generated images).
  - Evidence: `paper_plots/loss_at_truth/` (`plot_loss_at_truth_{suw1_l10,sw}.png`, `loss_at_truth.txt`, `loss_at_truth_{electron,photon}.npz`), log `studies/logs/log_loss_at_truth_827103.log`. `[explore]` (one seed, val events also used for tuning); the |p| scan and the proton control are still owed.
- **2026-12-09 · First photon study: no config beats the vertex start** (job 767283, `submit_photon_first.sh`; first 128 `photons64` val events, seed 0, `min_distance=0`, 40 steps, photon LDM epoch 150; all 9 runs finished). One factor varied at a time from suw1 λ10, vertex start, default renoise (step 1→0.1). Paired, pz folded (dual unfolded), mean ± SEM, "better in" = fraction of events where the first is better.
  - **Final − vertex start, all 128:** suw1 λ10 Δ|Δp| +7.6 ± 2.1 MeV, Δ3D +4.3 ± 2.3°, Δxy +6.0 ± 2.7° (better in 32% / 31% / 22%). SW +21.8 ± 2.5 MeV, +9.0 ± 2.1°. λ3 +7.5 ± 2.1 MeV, +2.7 ± 2.2°. No renoise +2.8 ± 2.2 MeV, +4.1 ± 2.1°. `const05` +7.3 ± 1.7 MeV, −0.1 ± 1.9° (3D tie), xy +4.2 ± 2.7°. Without the 13 near-empty photons (Σ/|p| < 0.1, where the start is poor and any fit helps), every config is worse than the start: λ10 +11.3 ± 1.6 MeV / +6.6 ± 2.0°; `const05` +7.2 ± 1.7 MeV / +1.7 ± 1.5°. The threshold replay picks the loosest threshold (4) for every vertex-start run, which stops at ~4 steps, i.e. returns the start.
  - **Medians (folded), start → final:** |Δp|/|p| 0.384 → 0.558 (λ10), 0.545 (λ3), 0.740 (SW), 0.504 (none), 0.471 (`const05`); 3D 12.3° → 22.1 / 16.7 / 26.4 / 17.2 / 16.6°; xy 2.6° → 11.2 / 6.7 / 8.0 / 9.0 / 6.3°.
  - **|p| runs up:** median |p| bias +7% at the start, +11% to +36% at the end, and 19–35% of fits end on the 110 MeV `ke_max` bound (SW worst). This matches the one-sided |p| scan and the 12% energy deficit of the photon LDM (LDM check, below).
  - **Loss (vs λ10):** SW +14.3 ± 2.5 MeV, +4.8 ± 2.3° 3D (worse, as for electrons). λ3 ties on |p| (−0.0 ± 1.5 MeV) and on angle (−1.5 ± 1.5°), but has a larger |p| bias (+26% vs +12% median).
  - **Renoise (vs λ10 default):** `const05` −0.3 ± 2.0 MeV, −4.3 ± 1.8° 3D (−4.2 ± 1.7 MeV, −4.9 ± 1.6° without near-empty), at 24 s/event vs 43. No renoise −4.7 ± 1.6 MeV, −0.2 ± 2.2°, at 65 s/event. `const05` was the electron pick (2026-11-16), so this carries over rather than being a best-of-3 selection.
  - **Init robustness (vs the vertex start, same loss):** hull +2.8 ± 1.5 MeV / +0.5 ± 1.4°; ang30_pm05 +3.3 ± 1.5 / +3.0 ± 2.0; random +3.5 ± 1.8 / +3.5 ± 2.0. Random starts go from median xy 90° / 3D 77° to 10.3° / 18.3°, so the fit does find the direction from nothing, but only to a ~10° xy / ~20° 3D floor that every start reaches (`photon_val128_init/plot_photon_tuning.png`). Final directions from different starts differ from each other by a median 10.1° xy, about as much as from the truth (11.2°). That suggests a noise floor rather than one biased minimum (not tested).
  - **Dual xy + xz (unfolded):** the dual vertex start is already good (median 3D 4.4°, |Δp|/|p| 0.291). The fit takes it to 20.4° / 0.607: Δ3D +17.9 ± 2.4° (better in 13%), Δ|Δp| +12.0 ± 2.1 MeV, 24% at `ke_max`.
  - **Reading:** photons repeat the electron result. The vertex guess is the bar, and image-space inference doesn't beat it. The fit does recover the direction from a random start, to ~10° xy. The one-sided |p| constraint (plus the LDM's low energy) drives |p| up. `const05` is again the least bad, and the 2× cheapest. For the paper (D3) the honest framing is "recovers from weak starts; doesn't refine a good vertex guess". The P7b loss-at-truth study is what would show whether the objective or the optimizer is at fault.
  - Evidence: results `studies/results/photon_{val128_loss,val128_renoise,val128_init,dual128}/` (`photon_tuning.txt`, `comparison.txt`, `plot_photon_tuning.png`, `plot_photon_threshold.png`); paired stats `studies/temp_plots/photon_first_paired.{py,txt}`; logs `studies/logs/log_photon_first_767283_*.log`. `[explore]` (one seed, 128 events; inference loses to the start in every arm, so selection bias doesn't change the conclusion).
- **2026-12-01 · Photon SW vs suw1 λ10, paired** (first 6 photon val events, seed 0, vertex start, default renoise, `min_distance=0`; the configs differ only in the loss; GPU job 65274381). SW is new, and suw1 is the first 6 events of `photon_val12_first/suw1_l10`.
  - Folded medians, init / SW / suw1: |Δp|/|p| 0.47 / 0.45 / 0.49; 3D angle 24.8° / 11.6° / 22.3°; xy 3.9° / 5.4° / 8.5°; |p| bias −4% / +32% / +21%.
  - Paired Δ(suw1 − SW): 3D +11.6° ± 7.8° SEM (suw1 better in 1/6); |Δp|/|p| +0.42 ± 0.45 (3/6), dominated by event 5, a 12 MeV photon that suw1 drove to 42 MeV.
  - Each loss beats the init on |Δp|/|p| in 2/6 events. 2/6 SW fits and 1/6 suw1 fits end on the 110 MeV bound.
  - Reading: SW fixes the out-of-plane angle (the init's sinθ, hence pz, is the weak part) but runs |p| up. suw1 holds |p| a little better but keeps less of the direction. That is the electron λ trade-off (§4 2026-11-16) again. Nothing is significant at N = 6.
  - Evidence: `studies/results/photon_val12_first/{sw,suw1_l10}`, log `studies/logs/log_photon_val12_first_sw.log`. `[superseded]` by the 128-event photon study (job 767283, 2026-12-09).
- **2026-12-01 · Electron LDM check, the reference for photons** (`ldm_check.py --particle electron`, `electrons64_cLDM` epoch 150, GPU job 65274381, same settings as the photon check).
  - **Energy matches:** Σ/|p| is 0.625 generated vs 0.619 real (KS p = 0.24, event-matched r = 0.59), and the near-vertex energy matches. So the photon LDM's 12% energy deficit belongs to that model, not to the method. Generated electrons have 20% *more* lit pixels than real ones (photons: 15% fewer).
  - Direction: the vertex guess has median error 1.6° on generated images vs 0.95° on real ones.
  - **The one-sided |p| scan is shared, and stronger for electrons:** the loss is at or below its truth value above the true |p| (suw1 λ10 best-of-batch: 0.91× at 1.25, 0.86× at 1.5; median argmin 1.5), and the argmin sits at s = 1 in 12–25% of events. This matches the electron fits running up in |p| (§4 2026-11-16), so it is a property of the loss on showers that leak out of the crop, common to e and γ.
  - Rotations: 40° costs 1.7–2.5×, more than for photons (1.3–2.2×).
  - Evidence: `studies/study_plots/ldm_check/electron/` (`ldm_check.txt`, PNGs), log `studies/logs/log_ldm_check_electron.log`. `[explore]`.
- **2026-12-01 · First photon fits** (12 val events, seed 0, suw1 λ10, vertex start, default renoise, `min_distance=0`; GPU job 65274381). The fit does not beat the vertex start. Folded medians, init → final: |Δp|/|p| 0.423 → 0.451, 3D angle 15.8° → 18.9°, xy 2.3° → 6.8°, |p| bias +4% → +14%. 2 of 12 events end on the 110 MeV `ke_max` bound, consistent with the one-sided |p| scan below. 22.6 s/event alone on a MIG slice. Evidence: `studies/results/photon_val12_first/` (`photon_tuning.txt`, per-event `events/event_NNN/plots/`), log `studies/logs/log_photon_val12_first_suw1_l10.log`. `[superseded]` by the 128-event photon study (job 767283, 2026-12-09).
- **2026-12-01 · Photon LDM check** (final checkpoint `last.ckpt` = epoch 150 of training job 65096616; `ldm_check.py --particle photon`, interactive GPU job 65274381; 512 val events for fidelity, 16 for the scan).
  - **Direction is right:** the vertex guess has median xy error 4.1° on generated images vs 2.6° on real ones (77% vs 80% within 15°). Energy within 2 px of the vertex matches (KS p = 0.16).
  - **Energy is ~12% low:** median deposited fraction Σ/|p| is 0.64 generated vs 0.72 real, low by the same ratio in every |p| bin. Generated images also have 15% fewer lit pixels, and 10.5% are near-empty vs 8.8% real. A low-energy LDM biases suw1 fits toward higher |p|.
  - **|p| constraint is one-sided:** on the inference path (10 DDIM steps, 32 samples), the loss rises below the true |p| (suw1 λ10 mean-of-batch: 1.40× at 0.5|p|, 1.14× at 0.75) but is flat or slightly lower above it (0.95× at 1.25), for SW and both suw1 λ. The scan's argmin is at s = 1 in only 12–31% of events (median argmin 1–1.25). Expect over-estimated |p| and fits running to `ke_max`, as for electrons.
  - **Rotation:** 10–20° costs little (≤ 1.08× mean-of-batch), 40° costs 1.3–1.7×. L(truth) < L(vertex guess) in 56–81% of events, depending on loss and statistic.
  - Gradients are finite. A forward + backward with 32 samples and no renoise takes 1.1 s on a MIG 3g.20gb slice.
  - Evidence: `studies/study_plots/ldm_check/photon_final/` (`ldm_check.txt`, `plot_ldm_check_{samples,observables,scan}.png`), log `studies/logs/log_ldm_check_photon_final.log`. `[explore]` (one checkpoint, 16 scan events).

- **2026-11-16 · All 55 electron runs on the user's two metrics** (median folded |Δp|/|p|, median final SW re-scored from `eval.npz`). No run beats the vertex start (0.381); the best is `suw1_l10-const05` (0.411). Every suw1/sw_mass run beats every SW run on momentum. SW and momentum are weakly anti-correlated across runs (Spearman −0.24), so a lower image SW does not mean a better momentum. `init/pmag` is identical event for event to `init/default` (`use_pmag` does nothing for electrons). Evidence: `studies/study_plots/electron_all_runs/` (`electron_all_runs.txt`, `plot_electron_all_runs.png`). `[explore]`.
- **2026-11-16 · Electron power study** (job 60387155).
  - A (renoise × suw1 λ): every vertex-start fit still has mean |Δp| worse than the start. More renoise helps, and `const05` is best: `suw1_l10-const05` takes |p| err from 0.281 to 0.218 (bias 0) but the angle from 7.8° to 12.6°. The trend has not plateaued at const05.
  - B (weak starts): from `ang30` (20.7°), suw1_l3 recovers to 7.9°, which is vertex quality, but does not recover |p|. From random starts every loss improves (~−12 MeV) but ends far from the vertex start. SW is always the worst.
  - Framing this suggests: the power of inference here is robustness from weak starts, plus the option of taking the direction from the vertex and |p| from the fit.
  Evidence: `studies/study_plots/electron_power/electron_power.txt` + `plot_electron_{gain,tradeoff,weak_init}.png`, roots `electron_val128_renoise_unbal`, `electron_val128_weak_init`. `[explore]`.
- **2026-11-12 · Electron λ scan (folded).** Every final is worse than the init; λ=10 is best (+8.5±1.8 MeV). The dip below init in `plot_electron_threshold.png` was unfolded pz-sign flipping, not real. λ 2/4/5 sit between λ=3 and λ=10. Evidence: `electron_val128_unbal_lam`. `[explore]`.
- **2026-11-04 · First electron tests.** Direction is recovered well (xy 1–4°, dual 3D 2–6°), but SW1 barely constrains |p|: the best-of-32 SW1 at the true |p| (median 0.98) is no lower than at 1.3× |p| (0.78). Showers above ~50 MeV leave the crop, and those fits ran to `ke_max`. The SW floor at truth is ~10× the proton one, so `min_distance` 0.14 rarely triggers. Evidence: `studies/temp_plots/electron_dev/`, README "Electrons". `[explore]`.

## 5. Dual projection, pz degeneracy, multi-track

- **2026-12-10 · Proton two-projection vs single view, paired on held-out events: adding xz roughly halves the momentum error and the 3D angle, and gets the pz sign right 97–100% of the time** (jobs 892386 for the duals and 1104297 for the singles, `submit_dual_vs_single.sh`; all 16 runs: {single, dual} × {suw1 λ3, SW} × seeds {0, 1} × {val 512–767, kinked 256–511}, 256 events each; renoise step 1.0 → 0.4, `min_distance=0`, `target_threshold=0.05`, 40 steps; the report checks that every run has the same truth momenta and that the inference configs differ only in loss and seed). Paired Δ = dual − single, pz folded (fair to the single view), mean ± SEM of the seed average; P(dual better) = 1.000 in every row; the same sign on each seed.
  - **suw1 λ3, val:** |Δp| **−32.9 ± 4.2 MeV/c** (mean 62 → 29; median |Δp|/|p| 0.094–0.098 → 0.041–0.042), 3D angle **−5.5 ± 0.8°** (median 5.7° → 2.5°), |pz| error −39.9 ± 3.8 (median 30.6 → 8.3). **Kinked:** |Δp| −32.5 ± 3.0 (median |Δp|/|p| 0.160–0.165 → 0.063–0.071), 3D −4.6 ± 0.5° (median 9.0° → 4.0°), |pz| −39.8 ± 2.9. Dual is better on 80% (val) and 79% (kinked) of events by 3D angle.
  - **SW:** val |Δp| −112.0 ± 5.8, 3D −18.4 ± 1.0° (single-view SW median 17.9° → dual 2.3°); kinked −36.9 ± 3.2, −5.3 ± 0.5°.
  - **The energy term matters for a single view and hardly at all for two views.** suw1 − SW: single val |Δp| −82.3 ± 6.5 (3D −13.4 ± 1.1°); single kinked −3.9 ± 2.9 (|pz| error −7.5 ± 3.0); dual val −3.2 ± 1.5 folded (−3.8 ± 1.6 unfolded); dual kinked +0.5 ± 1.4 (a tie).
  - **Mechanism (login-node probe of `summary.npz`, seed 0, medians by true |pz|/|p|):** single-view SW puts steep tracks in the plane. For |pz|/|p| ≥ 0.5 (132 of 256 val events) it ends with |pz|/|p| 0.47 too low, p_xy 30% too high and |p| 11% low; suw1 on the same events is within 2% on all three. Kinked has only 6 such events, which is why suw1 and SW tie on kinked here and in the joint study (§3). **Suggests:** a steep track looks short in xy; SW, which normalizes mass, matches that shape with a slower, flatter track, and the deposited-energy term in suw1 rules that out. Both single-view losses also overshoot |pz|/|p| by +0.16–0.18 on nearly in-plane tracks (|pz|/|p| < 0.2): the projected length depends on the dip angle only to second order there, so single-view 3D medians are 12–14° in that bin against ~2° for dual (`plot_dual_vs_single.png`, middle column). Dual SW is unbiased (within 0.02) in every bin.
  - **pz sign (dual, |pz| > 20 MeV/c):** val suw1 100% on both seeds, val SW 98–99%; kinked 97–98% for both losses, with the misses at small |pz| (91–98% at 20–50 MeV/c). The single views get 44–48%, as expected for chance.
  - **Seeds:** the two seeds' fits agree to a median 1.4–1.6° (dual) and 1.8–2.9° (single, folded); dual gives the same sign on 96–100% of events.
  - Caveats: kinked events 256–511 were seen by the kinked512 renoise sweeps (not by the joint study's config choice). The xz view's diffusion width differs from xy's (DRAFT issue 8); not yet probed. Dual costs 2× single (§6).
  - Evidence: `studies/results/{heldout_val256,heldout_kinked256}/{single,dual}-{suw1_l3,sw}-s10_e04-seed{0,1}`, report `studies/study_plots/dual_proton/dual_vs_single.txt` + `plot_dual_vs_single.png` (`studies/study_scripts/dual_vs_single_report.py`, login node, 13 s). `[paper]` candidate (current code, lead config, held out, 2 seeds, 256 events; `target_threshold=0.05`, confirmed final and made the proton default 2026-12-10).

- **2026-12-10 · Proton two-projection fits on held-out events (dual arm only; the single-view arm hasn't run yet): the pz sign is right 97–100% of the time, and the 3D error is ~2× smaller than the single-view numbers on other events** (job 892386, `submit_dual_vs_single.sh`; 8 of 16 runs: dual × {suw1 λ3, SW} × seeds {0, 1} × {val 512–767, kinked 256–511}; renoise step 1.0 → 0.4, `min_distance=0`, `target_threshold=0.05`, 40 steps). The time guard stopped the singles, because the duals took 2× the single time (§6). Unfolded metrics, |pz| > 20 MeV/c for the sign.
  - **Held-out val, suw1 λ3 (seeds 0 / 1):** pz-sign accuracy **242/242 and 242/242** (all |pz| bins, including 20–50 MeV/c). Median |Δp| 16.2 / 15.0 MeV/c, mean 29.7 / 28.6; median |Δp|/|p| 0.042 / 0.041; median 3D angle 2.4° / 2.3° (mean 4.3 ± 0.3 / 4.1 ± 0.3); median |p| bias +0.2% / +0.1%; median signed Δpz +1.4 / +0.6. The two seeds agree to a median 1.4° and give the same pz sign on every event.
  - **Held-out kinked (events 256–511, which the kinked512 renoise sweeps saw), suw1 λ3:** pz sign 97.4 ± 1.0% / 98.3 ± 0.9% (by |pz|: 93% at 20–50, 97% at 50–100, 99% at 100–200 MeV/c). Median |Δp| 25.2 / 29.2, mean 43.8 / 45.0; median 3D angle 3.6° / 4.0° (mean 6.4 / 6.6 ± 0.4); |p| bias −0.4%.
  - **suw1 λ3 vs SW within dual, paired, mean of the two seeds:** val |Δp| −3.8 ± 1.6 MeV/c, 3D angle −0.53 ± 0.23° (P(suw1 better) 0.99 for both; same sign on each seed); kinked +0.8 ± 1.6, +0.13 ± 0.22° (a tie). SW gets the sign 98–99% on val (2–4 misses). Dual SW |p| bias is only −0.4 to −1.0%. **Suggests (unpaired):** with two views SW no longer underestimates |p| (single-view SW ended at |Δp|/|p| ≈ 0.30 on val, §3), so the energy term matters much less once xz is added.
  - **Context only, different events and unpaired:** single-view suw1_l3-s10_e04 on `val256_joint` / `kinked256_joint` (tuning events 0–255, pz folded) had mean |Δp| 64.4 / 75.3 and median |Δp|/|p| 0.116 (§3). **The paired comparison is the entry above (2026-12-10, job 1104297); its "Suggests" about SW |p| is confirmed there.**
  - Evidence: `studies/results/{heldout_val256,heldout_kinked256}/dual-*-s10_e04-seed{0,1}`, job 892386, ad hoc numbers from `studies/temp_plots/dual_only_partial.py` (superseded by `studies/study_scripts/dual_vs_single_report.py`, written 2026-12-10, which reproduces these numbers; the suw1 − sw Δ above are its unfolded rows). `[paper]` candidate for the dual-only numbers (current code, final config, held out, 2 seeds, 256 events); the dual-vs-single comparison is pending.

- **2026-12-10 · γ vs p+e on the energy-matched set, LDM fits** (job 829433, array 0 = SW arm, 1 = suw1 λ10 arm; same grid, seed and settings as job 42196: 128 `pe_val_ematched` overlays + 64 `pe_photon_matches_ematched` photons, each fitted under both hypotheses, rescored best-of-64). ΔL = L(γ) − L(p+e); AUC is co-linear p+e vs matched γ with a 95% bootstrap CI.
  - **Headline, shape only (SW fit, SW score): AUC 0.84 [0.77, 0.91]** (original set 0.70 [0.61, 0.79]). Paired ordering 0.84. Median ΔL: co-linear p+e +0.76, wide p+e +1.09, γ −0.01, so ΔL > 0 now calls p+e right 95% of the time and γ 53%. On the same events the conventional benchmarks give V3 trunk (p+e summed) 0.79, V4/V5 rings (NB) 0.68/0.67, V1 electron-alone trunk 0.94, boosted rings 0.98–0.99 (entry below). **SW ΔL beats the summed-image likelihoods but not the electron-alone trunk dE/dx (which assumes ideal p/e clustering) or the boosted ring classifiers.**
  - Why it rose vs the original set: the equal-energy photons (75–97 MeV) are diffuse showers with detached blobs that the p+e hypothesis can't draw (see `plot_pe_vs_photon_examples.png`). The shape match is looser here (match SW1 median 1.91 vs 0.90), but within this set AUC doesn't depend on it (0.835 for photons with match SW1 ≤ median, 0.848 above; rank correlation of match SW1 with ΔL −0.06). Both changed at once, so the rise can't be split between energy regime and match tightness.
  - **Energy-aware scoring no longer separates, because the γ hypothesis can't reach the energy.** SW fit, suw1 λ10 score: AUC 0.73 [0.65, 0.81], γ called right 11% (original set 0.997). suw1 λ10 fit arm: SW score 0.62 [0.52, 0.72], suw1 λ10 score 0.60 [0.50, 0.70]. Median ΔL on photons is +2.95 (SW arm, suw1 λ10 score): the photon LDM fits its own 75–97 MeV photons worse than p+e does. In the suw1 arm the γ fit sits at the 110 MeV `ke_max` bound in 45 of 64 photons (|p|/truth median 1.23) and 105 of 128 p+e. The γ floor at truth is high too (suw1 λ10 median 2.12 vs p+e 0.46; SW 1.35 vs 0.37). This is the photon LDM's ~12% energy deficit (photon LDM check, §4) at the top of its 10–100 MeV range, not physics. **Don't quote an energy-aware AUC on this set**; any energy-aware test needs the photon LDM's energy fixed or a per-type calibrated floor (D6).
  - **Proton KE floor (the roadmap worry) didn't bite:** p+e hypothesis on p+e has the proton at the 40 MeV floor in 3/128 (SW) and 0/128 (suw1); on photons 4/64 and 2/64. (Truth proton |p| 311–363 MeV/c, KE 50–68.)
  - **p+e fit accuracy on the 128 overlays (pz folded, medians, init → fit):**

    | Arm | p \| \|p\|/t − 1 \| | p xy | p 3D | e \| \|p\|/t − 1 \| | e xy | e 3D |
    |---|---|---|---|---|---|---|
    | SW | 0.06 → 0.10 | 1.7° → 1.9° | 35.8° → 24.6° | 0.37 → 0.51 | 4.5° → 5.3° | 37.9° → 20.2° |
    | suw1 λ10 | 0.06 → 0.02 | 1.7° → 2.9° | 35.8° → 10.1° | 0.37 → 0.38 | 4.5° → 9.6° | 37.9° → 22.1° |

    Paired, suw1 λ10 − SW, mean ± SEM over the same 128 events (P = fraction where suw1 is better): proton |p| −0.079 ± 0.009 (P 0.88), proton 3D −14.3° ± 1.4° (0.84), electron |p| −0.15 ± 0.05 (0.59), electron xy +6.6° ± 1.6° (0.31), proton xy +0.8° ± 1.8° and electron 3D +1.8° ± 1.6° n.s. Same pattern as the original set, with a larger proton gain: suw1 fixes proton |p| and pz, and loosens the electron's in-plane direction. The init 3D angles are worse than on the original set (35.8° vs 21.7° proton), as expected for shorter 50–68 MeV protons.
  - **Caveats:** one seed; the shared λ (D7) isn't chosen; the matched photons are high-energy pair conversions only (78% in the 2-MIP window), so this is one corner of the γ population.
  - **Cost:** same as job 42196 to the minute. Task 2 h 20 min (modelled 2 h 39 min); p+e 58.6 s/event (pe128), 77–79 s/event (g64); γ 38–44 s/event; rescore 12 min per arm. MaxRSS 8.0 / 8.4 GiB of 14 G (1.7×); TotalCPU / Elapsed 2.46 and 2.42 of 4 cores.
  - Evidence:
    - Results: `studies/results/pe_vs_photon_ematched/pe_{sw,suw1l10}_{pe128,g64}_{hpe,hg}/` (each with `rescore.npz`).
    - Reports: `studies/study_plots/pe_vs_photon/ematched_{sw,suw1l10}/` (`pe_vs_photon.txt`, `plot_pe_vs_photon_{delta,hist,examples,fit_accuracy,fit_examples}.png`).
    - Bootstrap CIs, bound counts, the match-SW1 split and the paired arm Δ: `studies/temp_plots/pe_dev/ematched_extra.py ematched` (login node, 45 s; prints only).
  - **ΔL vs dE/dx, paired on the same events** (`dedx_benchmark.py --tag ematched`, CPU interactive job 884623, 2 min 56 s on 1 core, 1.1 GB; paired bootstrap over the 64 co-linear p+e and 64 photons, 4000 resamples). AUC(ΔL SW) − AUC(benchmark), 95% CI, P(ΔL better):
    - V1 trunk 2-view, electron alone: −0.10 [−0.18, −0.01], P 0.014.
    - V2 trunk xy, electron alone (single view, like ΔL): −0.08 [−0.17, +0.01], P 0.044.
    - V3 trunk xy, p+e summed: +0.06 [−0.05, +0.16], P 0.85.
    - V6 rings boosted: −0.14 [−0.22, −0.07], P 0.000.
    - V1 at L = 1 cm (L chosen on the large set): 1.000.
    So SW ΔL is not better than the conventional electron-trunk dE/dx on equal-energy events, and is clearly worse than V1 at its best L and the boosted rings. It ties the summed-image trunk (V3). The paired comparison was computed inline; the report (`studies/study_plots/pe_vs_photon/dedx_ematched/dedx_benchmark.txt`, `plot_dedx_benchmark_vs_dl.png`) has the unpaired AUCs.
  - `[explore]`. A second seed would tighten the ΔL AUC, but its CI already sits below V1/V6, so it can't change the comparison.

- **2026-12-09 · Energy-matched p+e vs γ set, and the dE/dx benchmark on both sets** (CPU interactive job 823242; no LDM fits on the new set yet). `[explore]`
  - **Why:** in the 1e1p trunk histogram the summed p+e images all sit in the overflow (> 10 MeV/cm). Pixel units are not the cause: proton, electron and photon val images all store MeV per 0.3 cm pixel with the same 0.005 MeV threshold. The overflow is the proton: KE 50–100 MeV, fully contained (deposit = KE), pixels up to 33 MeV, lying inside the 4 cm trunk box when co-linear. The SW1-matched photons were not energy-matched (deposit 0.32× the p+e one, median), so every absolute-energy score saw the energy gap.
  - **Energy-matched set:** `build_pe_dataset.py --max-edep-sum 85 --tag ematched` → `pe_val_ematched.npz`: 128 overlays from the same val batches 100–139 and angle bins, proton + electron deposit 69–84 MeV (5–95%, median 79; proton 50–68 MeV, at the low edge of the proton LDM's 50–100 MeV KE range). `match_photons.py --tag ematched --edep-tol 0.05` → `pe_photon_matches_ematched.npz`: 64 photons with the same deposit to ±5% (ratio 0.96–1.04), then SW1-nearest among 173–377 candidates each. The shape match is looser than before (SW1 median 1.91 vs 0.90; random photon 9.7). The matched photons are 75–97 MeV and mostly pair-first (78% in the 2-MIP trunk window). By eye, the equal-energy photons are diffuse showers with detached blobs, the p+e compact.
  - **Matched-test AUC (co-linear p+e vs matched γ), original → energy-matched** (default 4 cm trunk; the classifiers are trained on all energies either way):

    | classifier | original | energy-matched |
    |---|---|---|
    | V1 trunk 2-view, electron alone | 0.903 | 0.938 [0.88, 0.98] |
    | V1 at L = 1 cm (L chosen on the large set) | 0.975 | 1.000 |
    | V3 trunk xy, p+e summed | 0.941 | 0.786 [0.70, 0.86] |
    | V4 rings, abs MeV (NB) | 0.998 | 0.680 [0.58, 0.77] |
    | V5 rings, normalized (NB) | 0.849 | 0.666 [0.56, 0.76] |
    | V6 / V7 rings, boosted (ceiling) | 1.000 / 0.981 | 0.983 / 0.989 |
    | ΔL SW / suw1 λ10 (LDM) | 0.70 / 1.00 | 0.84 [0.77, 0.91] / 0.73 (job 829433, entry above; suw1 not valid here) |

  - **Reading:** the original V3/V4/V6 and suw1 ≈ 1 came largely from total energy. With energy matched, the summed-image likelihoods drop to 0.67–0.79, while the electron-alone trunk dE/dx (ideal clustering, both views) stays at 0.94–1.0, because these photons are high-energy pair conversions. The boosted ring classifiers stay at ~0.98, so the equal-energy images still differ in their radial profile (compactness). The original-set SW ΔL (0.70) is below every conventional benchmark on that set.
  - Evidence: `studies/study_plots/pe_vs_photon/dedx/` (original) and `dedx_ematched/` (`dedx_benchmark.txt`, `dedx_benchmark_scores.npz`, `plot_dedx_benchmark_*.png`); `datasets/pe_dataset/build_pe_dataset_ematched.txt`; `studies/study_plots/pe_vs_photon/{match_photons_ematched.txt, plot_match_photons_ematched.png}`. Cost: the benchmark takes 3.5 min and 1.2 GB on 2 cores; the energy-windowed match takes 2.8 min on 2 CPU cores.
  - Done: the LDM fits on the new set (job 829433) and the benchmark rerun with ΔL (job 884623); see the 2026-12-10 entry above.

- **2026-12-08 · γ vs p+e hypothesis test and p+e fit accuracy, full runs** (job 42196, array 0 = SW arm, 1 = suw1 λ10 arm; seed 0, batch 32, 40 steps, `min_distance=0`, default renoise). Events: all 128 `pe_val` overlays (64 co-linear < 10°, 64 at 10–90°; held-out val batches) and all 64 SW1-matched photons. Each was fitted under both hypotheses, then rescored as the best of 64 fresh samples at each hypothesis's best momenta. ΔL = L(γ) − L(p+e). AUC is co-linear p+e vs matched γ, with a 95% bootstrap CI.
  - **Headline, shape only (SW fit, SW score): weak separation, AUC 0.70 [0.61, 0.79].** The best single threshold gets 70% right, and the paired ordering (each photon vs its own p+e partner) is right 72% of the time. ΔL grows with the opening angle (see the ΔL-vs-angle plot): wide-angle p+e reach ΔL +1 to +5, while the co-linear p+e and the photons overlap around 0 to +1. The γ score is 0.39 accurate at ΔL > 0 because the median ΔL on true photons is +0.16: with 6 parameters against 3, the p+e hypothesis fits a photon image about as well as the γ one. A threshold therefore needs per-type calibration (D6), and AUC is the threshold-free number.
  - **Energy-aware (suw1 λ10 score): AUC 0.997 [0.99, 1.0]** in either fit arm. This is the energy cue: photons deposit about ⅓ of the p+e energy. (On the energy-matched set it drops to 0.60–0.73: the γ hypothesis can't reach 75–97 MeV; job 829433, 2026-12-10.)
  - **The suw1 λ10 fit arm is not a shape test.** Scored with SW, it gives AUC 0.989 [0.97, 1.0], but only because the fits run into their momentum bounds to match the energy:
    - The γ hypothesis on p+e sits at the |p| = 110 MeV/c bound in 110 of 128 events (SW arm: 14 of 128).
    - The p+e hypothesis on photons leaves the proton at its KE floor (|p| = 277 MeV/c) in 51 of 64 events and pushes the electron down to 15 MeV/c.
    
    The bound-pinned images then also differ in shape. **Quote SW-fit + SW-score as the shape result.**
  - **p+e fit accuracy on the 128 overlays (pz folded, medians, init → fit):**

    | Arm | p \| \|p\|/t − 1 \| | p xy | p 3D | e \| \|p\|/t − 1 \| | e xy | e 3D |
    |---|---|---|---|---|---|---|
    | SW | 0.05 → 0.06 | 1.7° → 2.4° | 21.7° → 18.4° | 0.26 → 0.39 | 4.5° → 5.5° | 32.8° → 20.4° |
    | suw1 λ10 | 0.05 → 0.03 | 1.7° → 2.8° | 21.7° → 9.7° | 0.26 → 0.30 | 4.5° → 8.6° | 32.8° → 17.7° |

    Paired, suw1 λ10 − SW, mean ± SEM over the same 128 events:

    | Metric | suw1 λ10 − SW | P(suw1 better) |
    |---|---|---|
    | Proton 3D angle | −8.9° ± 1.3° | 0.71 |
    | Proton \| \|p\|/t − 1 \| | −0.039 ± 0.008 | 0.73 |
    | Electron xy angle | +3.7° ± 1.8° | 0.38 |
    | Electron 3D angle | −2.3° ± 1.8° | n.s. |
    | Electron \|p\| | −0.04 ± 0.035 | n.s. |
    | Proton xy angle | +1.6° ± 1.1° | n.s. |

    In both arms the fit's gain is the out-of-plane direction. It slightly loosens the in-plane directions that `init.method: pe` already gets, and electron |p| stays loose. Energy (suw1) mainly helps the proton (pz, |p|), consistent with protons preferring suw1.
  - **Caveats:**
    - One seed.
    - The matched photons are adversarial by construction: they are SW1 look-alikes of the co-linear p+e.
    - The shared λ (D7) isn't chosen yet, so the fit-accuracy numbers aren't for the final config.
    - Before quoting: a second seed (P9 AUC; the 0.61–0.79 CI is event noise only).
  - **Cost** (packed 4 per A100-80GB, as modelled within ~5%):
    - p+e: 59 s/event (pe128) and 80 s/event (g64, which includes the LDM loads of a short run).
    - γ: 39–45 s/event.
    - Rescore: 12 min per arm (modelled 20).
    - Task: 2 h 20 min (modelled 2 h 39 min).
    - MaxRSS: 8.3 / 7.4 GiB against 14 G requested (1.7×). TotalCPU / Elapsed is 2.45 of 4 cores.
    - The `%1` throttle didn't take effect: the two tasks overlapped from 04:10 to 05:40.
  - Evidence:
    - Results: `studies/results/pe_vs_photon/pe_{sw,suw1l10}_{pe128,g64}_{hpe,hg}/` (each with `rescore.npz`).
    - Reports: `studies/study_plots/pe_vs_photon/{sw,suw1l10}/` (`pe_vs_photon.txt`, `plot_pe_vs_photon_{delta,hist,examples,fit_accuracy,fit_examples}.png`).
    - The bootstrap CIs, bound counts and paired Δ were computed inline from `rescore.npz` / `mom_path.npy` and are not saved in the report.
  
  Supersedes the preliminary entry below. `[explore]` (`[paper]` candidate after a second seed and the λ decision).
- **2026-12-08 · Preliminary γ vs p+e and p+e fits** (interactive GPU job 45002; SW1 loss, batch 32, seed 0, `min_distance=0`, default renoise). Events: 16 p+e (`pe_val` indices 0, 8, …, 120: 8 co-linear < 10° and 8 at 10–90°), each fitted as p+e and as γ; the 8 SW1-matched photons of the co-linear ones, likewise. Scores are best-of-64 fresh samples at each hypothesis's best momenta (`hypothesis_rescore.py`).
  - **Shape only (SW1):** the 8 co-linear p+e vs their 8 look-alike photons separate only partly.

    | Metric | Value |
    |---|---|
    | AUC | 0.77 |
    | p+e called correctly (ΔL > 0) | 6/8 |
    | γ called correctly | 5/8 |
    | Paired ordering correct | 5/8 |

    Wide-angle p+e (> 30°) get the largest ΔL (+1.5 to +3.1), while co-linear p+e cluster at +0.4 to +1.1. The p+e hypothesis can't make a short, compact shower (the proton has KE ≥ 40 MeV, so it is a dense track at least ~5 px long), so on photons it draws a longer straight track. The γ hypothesis on p+e draws a shorter, broken track.
  - **With energy (suw1 λ3 and λ10): perfect separation** (AUC 1.0, all 16 correct), as expected, since the photons deposit ~⅓ of the p+e energy.
  - **p+e fit vs truth (16 events; medians, init → fit):** the fitted images reproduce both tracks at every angle.

    | Track | \| \|p\| ratio − 1 \| | xy angle | 3D angle (pz folded) |
    |---|---|---|---|
    | Proton | 0.06 → 0.08 | 1.2° → 3.8° | 35° → 31° |
    | Electron | 0.23 → 0.32 | 3.7° → 10.3° (co-linear 3.8° → 14.7°) | 42° → 15° |

    The fit's gain is the out-of-plane direction, mostly the electron's. It loosens the in-plane directions that `init.method: pe` already gets, and it does not constrain electron |p| (as for single electrons) or proton pz.
  - **Caveats:** N = 8 per class, one seed, the SW arm only, and selection by stride rather than at random. Not quotable.
  - Evidence: `studies/results/pe_vs_photon_prelim/pe_sw_{pe16,g8}_{hpe,hg}/` (each with `rescore.npz`), report `studies/study_plots/pe_vs_photon/prelim_sw/` (`pe_vs_photon.txt`, `plot_pe_vs_photon_{examples,fit_examples,fit_accuracy,delta,hist}.png`), script `studies/temp_plots/pe_dev/run_prelim.sh`. Cost: 49 s/event p+e, 25 s/event γ. `[superseded]` by the full runs (job 42196, above).
- **2026-12-08 · p+e overlays and SW1 look-alike photons** (no LDM fits yet; P8/P9). These are the inputs to the γ vs p+e hypothesis test.
  - **Dataset:** `datasets/pe_dataset/pe_val.npz` from `build_pe_dataset.py`. 128 proton + electron overlays from val batches 100–139 (held out), paired on the true 3D opening angle: 64 at < 10° (1° bins) and 64 at 10–90° (10° bins).
  - **Common conventions:** proton, electron and photon val images all start at the image centre (31.5, 31.5), share the (px→row, py→col) axes, and store MeV edep. So the summed image is a p+e event from one vertex.
  - **Energy:** edep 5–95% is p+e 73–149 MeV, photons < ~70 MeV (only 3% of photons exceed 70). A mass-aware loss therefore separates γ from p+e on energy alone; SW1 (normalised) tests shape only.
  - **Matching:** `studies/study_scripts/match_photons.py` (GPU job 27803) took, for each of the 64 co-linear overlays, the nearest of the 23,227 photons64 val events with edep ≥ 5 MeV by SW1, each photon used once. Median SW1, p10–p90:

    | Pair | Median SW1 (p10–p90) |
    |---|---|
    | p+e vs matched γ | 0.90 (0.64–1.27) |
    | p+e vs its own electron alone | 3.67 |
    | p+e vs a random photon | 9.2 |

    The normalised p+e image is dominated by the dense proton (~73 of ~105 MeV), and the matched photons follow it. They deposit a median 0.32× the p+e energy (E 27–89 MeV).
  - Evidence: `datasets/pe_dataset/{build_pe_dataset.txt, plot_build_pe_dataset.png, pe_photon_matches.npz}` and `studies/study_plots/pe_vs_photon/{match_photons.txt, plot_match_photons.png}`. `[explore]`.
- **2026-12-08 · Mixed-particle fit code verified** (`inference.tracks`, GPU job 27803).
  - **Regression:** 1-track proton (`val`), 1-track electron (`electron_val`) and p+p (`angles`, shared-latent path) were each run on 2 events (seed 0, 12 steps) with the old code (`639e775`, git worktree) and the new code. `mom_path` and `dist_path` are **bit-identical**, and peak GPU memory is unchanged.
  - **Smoke test:** 2 p+e and 2 matched-γ events, each under the γ and p+e hypotheses, then `hypothesis_rescore.py` and `pe_vs_photon_report.py` end to end. Outputs: `studies/temp_plots/pe_dev/results/smoke_*` (the report folder `studies/study_plots/pe_vs_photon/smoke/` was deleted 2026-12-10). N = 2, so there are no conclusions.
  - **`init.method: pe` on the 128 overlays** (CPU, no LDM), median errors:

    | Track | xy direction | 3D direction, folded | \| \|p\| ratio − 1 \| |
    |---|---|---|---|
    | Proton | 1.7° | 22° | 0.06 |
    | Electron | 4.5° (co-linear 6.0°, wide 3.4°) | 33° | 0.26 |

    For reference, the electron vertex guess on the unmasked sum gets 9.8° xy, and 0.8° on the electron image alone. `[explore]`.

- **2026-11-02 · Dual early stop.** The dual default `min_distance` was doubled (applied per view). Replay: dual val went from 33.8 to 20.2 steps at 0.28. Before that, dual fits stopped early in 59% of events vs 99% for single view.
- **Aug–Sep 2026 · pz degeneracy.** Evidence: `paper_plots/pz_degeneracy/` (dataset, loss surface/valley, reco tests), `pzdegen_default`, `pzdegen_newton`. **Not logged → Backfill.**
- **Two-track angle sweep 0–25°.** Evidence: `studies/results/angle_test_0to25deg` (pre-refactor era). **Not logged → Backfill.** Renoising caveat for multi-track: see `paper_plots/references/renoising_related_work.md`.

## 6. Cost

- **2026-12-10 · Proton dual fits packed 4 per A100-80GB take 2.0× single** (job 892386, 256 events, 40 steps, renoise step 1.0 → 0.4). Every dual run took 8.0–8.2 h (112–115 s/event including model load), against 4.0–4.1 h for single-view suw1_l3-s10_e04 at the same packing (job 60387188). SW and suw1 cost the same. The header assumed 1.3× (5.3 h); photons measured 1.6× (job 767283). GPU: peak 69.0 GB for 4 duals (≈ 17 GB each, as estimated), 99% mean utilization. MaxRSS 7.8 / 8.4 GiB against `--mem=10G`. CPU 3.9 of 4 cores. Proton dual at 4/GPU costs ≈ 2.05 GPU-h per 256 events. **The singles (job 1104297, same packing) took 4.1–4.2 h per GPU wave (57–58 s/event), matching the header's 4.0–4.1 h; MaxRSS 8.2 / 7.9 GiB against `--mem=10G`; CPU 3.9 of 4 cores.**

- **2026-12-09 · Photon fits packed 4 per A100-80GB** (job 767283, 128 events, 40 steps). Per-run wall time: suw1 1.48–1.57 h (42–44 s/event), SW 1.63 h, random start 1.76 h, no renoise 2.34 h (65.8 s/event), `const05` 0.86 h (23.7 s/event), dual 2.40 h (67.5 s/event). The header estimated these from electron runs and over-estimated the long ones: dual 3.05 h → 2.40 (−21%), none 2.9 → 2.34 (−19%), `const05` 1.28 → 0.86 (−33%). Job wall time 2.43–2.47 h against `-t 3.5 h`. MaxRSS 6.8 / 7.4 GB against `--mem=10G`. CPU 3.3 and 2.8 of 4 cores (`TotalCPU / Elapsed`), low because the last run on each GPU ran alone. Next photon sweep: `-t` ≈ 1.15 × the longest packed wave, `--mem=9G`.
- **2026-12-08 · p+e (two-LDM) fit cost** (A100 MIG 3g.20gb, batch 32, 40 steps, `min_distance=0`, job 27803).
  - **p+e (proton + electron LDMs):** 46 s/event (SW), 48 s/event (suw1 λ10), peak GPU allocated 16.1 GiB (17.1 reserved), about 2× a single fit.
  - **Single fits, same settings:** photon 22 s/event, 8.3 GiB; proton or electron 8.3 GiB; p+p (one shared LDM) 15.3 GiB.
  - **Fixed costs:** LDM load ~45–60 s per process. Outputs ~0.3 MB/event.
  - Logs: `studies/temp_plots/pe_dev/logs/{time_*,reg_*}.log`.

- **2026-11-02 · Packing.** Run 4 single fits per A100 (GPU ~95% busy, each run 1.8× slower → 2.2× throughput), or 2 dual fits. MaxRSS: 4 packed single fits 6.5–7.9 GiB, 2 dual 3.66 GiB. 512 events at 4/GPU: val 1.6–4.0 h/run, kinked ≈ 1.7× val, dual (2/GPU) 6.1 h. Jobs 55479972, 56459723.
- **2026-10-23 · Memory** (job 54933344, A100-80GB). Host RSS peaks at 3.13 GB in every config (checkpoint load), steady state 2.1–2.2 GB. GPU: default 9.8 GB; batch 8 → 3.5, 64 → 18.0; 2-track / dual 16.8. Evidence: `paper_plots/memory_tests/`.
- **2026-10-22 · Timing** (job 54461293). SW ~0.95 s/step without renoise. Scaled-DDIM renoise: 0.8 → 0.85 s, 0.5 → 0.56, 0.1 → 0.18. The then-default averaged 0.43 s/step (17 s per 40-step event). LDM load ~43 s. Evidence: `paper_plots/timing_tests/`. **Remeasure on the final config for the paper.**
- **Bug:** `newton_pz` crashed at `optimize.py:298` (autograd.grad on a grad without grad_fn) during the memory tests. Not fixed as of 2026-11-29.

## 7. Data and models (reference)

- **2026-12-10 · Pixel-cut check on the LDM: cutting proton targets at 0.05 MeV changes nothing that matters** (GPU job 849603, `studies/study_scripts/pixel_cut_check.py`). 256 val + 256 kinked protons (targets and truths of `val256_joint` / `kinked256_joint` `suw1_l3-s10_e04`); |p| scanned at s = 0.90, 0.95, 1, 1.05, 1.10 × |p_true| (direction fixed), B = 32 fresh 10-step DDIM samples per s with the same noise for every s and both targets; each sample scored against the raw and the 0.05-cut target. s* = minimum of a parabola through the mean-of-32 losses.
  - **|p| pull of the cut (s*_cut − s*_raw)·|p|, paired mean ± SEM:** suw1 λ3 val +0.01 ± 0.00, kinked +0.09 ± 0.01 MeV/c; SW1 val +0.03 ± 0.00, kinked +0.06 ± 0.00 MeV/c. 90% of events within 0.10 (val) / 0.19 (kinked) MeV/c. That is ~5× smaller than the 0.5 MeV/c estimated from the energy deficit, and ~1000× below the fits' |Δp| (~65–75 MeV/c mean).
  - **Loss at the truth:** suw1 λ3 is 1.0% lower against the cut target on val (mean log ratio −0.0102 ± 0.0006, lower in 93%) and 0.13% on kinked; SW1 −0.06% / −0.04%. The cut target matches the generator's output slightly better, as expected.
  - Energy below the cut on these events: median 0.25% (val), 0.31% (kinked).
  - **Side result (the owed proton control for loss-at-truth):** at the true direction, the mean-of-32 loss minimum in |p| sits slightly *below* the truth: suw1 λ3 (s*−1)·|p| −3.3 ± 0.3 MeV/c (val), −14.2 ± 0.8 (kinked); SW1 −3.6 ± 0.4, −9.1 ± 0.6. So for protons the objective's minimum is within ~1% of the truth on val and ~3–4% low on kinked tracks, unlike electrons (FINDINGS §4, fit < truth). Coarse 5-point scan; direction held at the truth.
  - Reading: adopt `inference.target_threshold=0.05` for protons for consistency (it costs nothing); no earlier proton result is affected at a level that matters.
  - **Adopted 2026-12-10 (Zev): `target_threshold: 0.05` is the proton default** (`configs/inference/default.yaml`, `InferenceConfig`); electron, photon and p+e configs set `null`. What this changes: proton runs from before 2026-12-10 (joint study, renoise sweeps, λ scans) fitted uncut targets, and new default runs will not pair exactly with them. By this check the difference is < 0.1 MeV/c in the |p| minimum, so nothing needs rerunning; pair new runs only with runs that used the same cut (`config.yaml` records it). The dual_vs_single runs (jobs 892386, 1104297) already used 0.05.
  - Evidence: `studies/study_plots/pixel_cut/` (`pixel_cut_check.txt`, `plot_pixel_cut_check.png`, `pixel_cut_check_{val,kinked}.npz`), log `studies/logs/log_pixel_cut_check_849603.log`. Cost: 2.3 s/event (5 × 32 samples, 4 scores), 593 s per 256 events plus ~4 min startup, 1 core, one MIG 3g.20gb slice. `[explore]` (one seed; a method check, not a tuned result).
- **2026-12-09 · Pixel-cut mismatch, size measured (no LDM).** The simulated images (all particles) keep pixels ≥ 0.005 MeV; the proton generator zeroes generated pixels < 0.05 MeV (`particles.py`, `model.py`); electron and photon generators cut at 0.005, so only protons are mismatched. Targets are never cut. CPU numpy probe on validation batches 0–3 (512 events per type; SW₁ on 128):
  - Lit pixels between 0.005 and 0.05 MeV: proton 20.1%, kinked 20.4%, electron 37%, photon 41%.
  - **Energy between the cuts, median per event: proton 0.24% (p90 0.37%, max 1.7%), kinked 0.32%,** electron 2.7%, photon 2.8%.
  - SW₁(raw target, target cut at 0.05), median: proton 0.0031 px (p90 0.0063), kinked 0.0046, electron 0.078, photon 0.13. The proton SW₁ at truth is ~0.1 px, so the cut shifts it ~3%.
  - Expected effect on proton fits: SW₁ shape only, tiny; SUW₁ λ3 |p| pull ≈ 0.5 MeV/c. Initial guesses already cut at 0.05 (hull) and are unaffected. Lowering the generator cut instead would let decoder background through (not checked).
  - Tested on the LDM 2026-12-10 (entry above): negligible. `inference.target_threshold` added 2026-12-10.
  - Evidence: computed inline by Claude (not saved). `[explore]`.
- Proton LDM: `ldm_ckpts/protons64_cLDM/epoch=000075.ckpt` on AE `protons64_ae16x16x3/epoch=000120.ckpt`. Trained on KE 50–100 MeV.
- Electron LDM: `ldm_ckpts/electrons64_cLDM/checkpoints/epoch=000150.ckpt`, AE epoch 145. KE 10–100 MeV, isotropic, mom_scale 100.
- Photons: dataset `datasets/photons64/{val,...}` (200 batches × 128, xy + xz; E 10–100 MeV, crop centred on the first interaction). Inspected 2026-11-29: mostly a V-shaped conversion from the image centre, with some disconnected secondaries.
- Photon LDM: `ldm_ckpts/photons64_cLDM/checkpoints/epoch=000150.ckpt`, AE `photons64_ae16x16x3/checkpoints/epoch=000113.ckpt`. It is the final `last.ckpt` of training job 65096616 (150 epochs, run `~/latent-diffusion/photons64_ldm/2026-11-30T18-38-05_photons64-ldm-kl/`), copied 2026-12-02 with its `configs/` and `testtube/`. It uses the electron LDM's architecture and `mom_scale` 100. `configs/paths.yaml` `models.photon` points at the copy, with config `latent-diffusion/configs/latent-diffusion/photons64-ldm-kl.yaml` in the submodule (its `model:` section matches the run's saved config).
- Data root: `/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/` (`edep_protons64_v2`, `edep_protons64_xy_xz`, `electrons64`, `photons64`, `edep_protons_cone`, `pilarnet_hdf5`). Kinked set: `datasets/kinked_tracks/kinked_tracks/kinked512*.npy`.

---

## Backfill (results on disk with no write-up)
Each of these should get an entry above, via `/infer-review <path>`. Tick each one when it's done.
- [ ] `paper_plots/compare_losses/slicedW_vs_emd/`: SW vs Sinkhorn agreement, n_proj, timing (Oct 2026)
- [ ] `studies/study_plots/min_steps/`: min_steps on val512 / kinked512
- [ ] `paper_plots/initial_guess/`: hull guess accuracy; reco-model baseline (`reco_model_val`)
- [ ] `paper_plots/pz_degeneracy/` + `pzdegen_default` / `pzdegen_newton`
- [ ] `studies/results/angle_test_0to25deg`: two-track
- [ ] `studies/results/dual_proj128_default`, `dual_val128_threshold`, `dual_kinked64_*`: dual-projection performance
- [ ] `rare_tail_events/`: kinked events vs renoise fraction, edep-sim comparison
- [ ] `studies/results/electron_val128_{init,options,renoise}`, `electron_dual128`, `electron_val64_events`
- [ ] `paper_plots/compare_losses/{l2_vs_emd,unbal_vs_bal_emd}` (Jun–Aug; the POT script uses squared, rescaled cost, so it is not comparable to `sliced_uw1`)
