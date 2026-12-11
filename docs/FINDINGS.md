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

- **2026-12-01 · Photon SW vs suw1 λ10, paired** (first 6 photon val events, seed 0, vertex start, default renoise, `min_distance=0`; the configs differ only in the loss; GPU job 65274381). SW is new, and suw1 is the first 6 events of `photon_val12_first/suw1_l10`.
  - Folded medians, init / SW / suw1: |Δp|/|p| 0.47 / 0.45 / 0.49; 3D angle 24.8° / 11.6° / 22.3°; xy 3.9° / 5.4° / 8.5°; |p| bias −4% / +32% / +21%.
  - Paired Δ(suw1 − SW): 3D +11.6° ± 7.8° SEM (suw1 better in 1/6); |Δp|/|p| +0.42 ± 0.45 (3/6), dominated by event 5, a 12 MeV photon that suw1 drove to 42 MeV.
  - Each loss beats the init on |Δp|/|p| in 2/6 events. 2/6 SW fits and 1/6 suw1 fits end on the 110 MeV bound.
  - Reading: SW fixes the out-of-plane angle (the init's sinθ, hence pz, is the weak part) but runs |p| up. suw1 holds |p| a little better but keeps less of the direction. That is the electron λ trade-off (§4 2026-11-16) again. Nothing is significant at N = 6.
  - Evidence: `studies/results/photon_val12_first/{sw,suw1_l10}`, log `studies/logs/log_photon_val12_first_sw.log`. `[explore]`.
- **2026-12-01 · Electron LDM check, the reference for photons** (`ldm_check.py --particle electron`, `electrons64_cLDM` epoch 150, GPU job 65274381, same settings as the photon check).
  - **Energy matches:** Σ/|p| is 0.625 generated vs 0.619 real (KS p = 0.24, event-matched r = 0.59), and the near-vertex energy matches. So the photon LDM's 12% energy deficit belongs to that model, not to the method. Generated electrons have 20% *more* lit pixels than real ones (photons: 15% fewer).
  - Direction: the vertex guess has median error 1.6° on generated images vs 0.95° on real ones.
  - **The one-sided |p| scan is shared, and stronger for electrons:** the loss is at or below its truth value above the true |p| (suw1 λ10 best-of-batch: 0.91× at 1.25, 0.86× at 1.5; median argmin 1.5), and the argmin sits at s = 1 in 12–25% of events. This matches the electron fits running up in |p| (§4 2026-11-16), so it is a property of the loss on showers that leak out of the crop, common to e and γ.
  - Rotations: 40° costs 1.7–2.5×, more than for photons (1.3–2.2×).
  - Evidence: `studies/study_plots/ldm_check/electron/` (`ldm_check.txt`, PNGs), log `studies/logs/log_ldm_check_electron.log`. `[explore]`.
- **2026-12-01 · First photon fits** (12 val events, seed 0, suw1 λ10, vertex start, default renoise, `min_distance=0`; GPU job 65274381). The fit does not beat the vertex start. Folded medians, init → final: |Δp|/|p| 0.423 → 0.451, 3D angle 15.8° → 18.9°, xy 2.3° → 6.8°, |p| bias +4% → +14%. 2 of 12 events end on the 110 MeV `ke_max` bound, consistent with the one-sided |p| scan below. 22.6 s/event alone on a MIG slice. Evidence: `studies/results/photon_val12_first/` (`photon_tuning.txt`, per-event `events/event_NNN/plots/`), log `studies/logs/log_photon_val12_first_suw1_l10.log`. `[explore]` (N = 12, one config).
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
  - **Smoke test:** 2 p+e and 2 matched-γ events, each under the γ and p+e hypotheses, then `hypothesis_rescore.py` and `pe_vs_photon_report.py` end to end. Outputs: `studies/temp_plots/pe_dev/results/smoke_*` and `studies/study_plots/pe_vs_photon/smoke/`. N = 2, so there are no conclusions.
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
