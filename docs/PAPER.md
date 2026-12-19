# Paper plan

Each section lists the claim it makes, the figure or table that shows it, the script that makes it, and whether the data behind it is paper-grade. Numbers come from `docs/FINDINGS.md`. Status and next actions are in `ROADMAP.md`.

**Scope set by the user 2026-11-29** (sections 2–9 follow that plan, in order). Sections marked **(TBD)** are wanted but depend on results not yet in hand. **[added]** marks material Claude proposed to fill gaps; the user can drop any of it.

**Draft:** `paper/main.tex` (separate git repo, synced to Overleaf; revtex4-2, APS). The title is "Conditional Generation and Inference of LArTPC Particle Images Using Latent Diffusion Models" (Zev, 2026-12-17), by Imani, Wongjirad and Aeron. As of 2026-11-29 it is a section skeleton with an abstract. On 2026-12-02 Claude drafted §3 (Methods) in it: Claude-written text is coloured (`\cl`, `claudeblock`), `[explore]` numbers carry a superscript E (`\clexp`), and open questions are `\clnote`. Figures go in its `images/` folder. The first paper (score-based diffusion for LArTPC images, PRD) is in `old_diffusion_paper/`. Its evaluation methods are reused in §2. `paper_plots/pseudocode/pseudocode.tex` predates the current defaults (it still says Sinkhorn EMD, SGD and tolerance 0.05); since 2026-12-09 it is kept for reference only (header lists the differences), and Algorithm 1 in the draft is checked against `optimize.py`.

**2026-12-14 (Zev): framing and structure.** D4 decided: the paper is a proof of principle; on simple single particles direct regression (the reco ResNet) is better, and the case for LDM inference is that it composes (one generator per particle, summed) and compares hypotheses, so it can scale to overlapping final states (1e1p, co-linear protons) where traditional reconstruction struggles (MicroBooNE as the example). Draft structure now: II E multi-particle images; IV C "Several Particles and Competing Hypotheses" (multi-track method, two-track example figure, rescoring statistic); V A single proton (held-out table with two projections and ResNet), V B warm starts, V C electrons and photons, V D two protons (no warm start, Zev), V E counting protons (§9 model order), V F proton+electron vs photon (§8–9, kept, Zev: improve it); VI A direct regression vs reconstruction by synthesis. Paper figure scripts (2026-12-14): `paper_plots/{datasets,ldm_fidelity,single_proton,multi_proton,electron_photon,pe_vs_photon}/*_paper.py` → `paper/images/plot_*_paper.pdf`.

**Placement decided 2026-12-09 (user):** §2 fidelity goes in the draft's LDM section (III D); §7 two-projection material appears in every data and results section (Datasets intro, V A, V D); §7b electrons and photons are in scope (II C–D, V D).

Figure status: **✓** paper-grade data exists · **~** a figure exists, but the data is exploratory or out of date · **✗** not made yet.

## Thesis
A momentum-conditioned latent diffusion model, trained per particle type on simulated detector images, produces physically meaningful single-particle images. Differentiating an optimal-transport image loss through its DDIM sampler inverts it, recovering particle momenta from images.
- Renoising warm starts make the fit work on rare topologies (kinked tracks) that the model seldom generates from pure noise.
- The fit extends to multiple tracks, including small opening angles, and to two projections (which fixes pz).
- Because each particle type has its own generator, the same machinery fits mixed-particle events and compares particle hypotheses.

## 1. Introduction
- LArTPC-style imaging; reconstruction of overlapping and rare topologies is hard. Generative models act as differentiable surrogate simulators (simulation-based inference).
- Related work: diffusion inversion and guided sampling, SDEdit-style partial noising (renoising; see `paper_plots/references/renoising_related_work.md`), OT losses in HEP, CNN regression baselines.
- Contributions, as a list matching sections 2–9.

## 2. Conditional LDM generates physically meaningful single particles
Use the same evaluation as the first paper (SSNet, FID, charge, length and width comparisons, nearest-neighbour mode-collapse checks, W1 goodness of fit), so the LDM can be compared directly with the score-based model.

| Claim | Figure / table | Script / source | Status |
|---|---|---|---|
| Architecture and training: per-particle AE (16×16×3) + momentum-conditioned LDM; training ranges (p: KE 50–100, e: KE 10–100, γ: ?) | Table | latent-diffusion configs | ✗ |
| Generated vs real images at matched momenta (p, e, γ) | Event-display grid: `fig:ldm_samples` top (6 protons, full 64×64 since 2026-12-18) and appendix `fig:ldm_gallery` (8 each of p, e, γ) | `paper_plots/ldm_fidelity/ldm_fidelity_paper.py`, `paper_plots/ldm_fidelity/ldm_samples_appendix_paper.py` (login node, from caches) | ✓ (2026-12-18) |
| [added 2026-12-18] Training curves of the three LDMs (Zev's read-through) | appendix `fig:ldm_training` | `paper_plots/ldm_training/ldm_training_paper.py` (W&B histories exported by `export_wandb_history.py`) | ✓ (FINDINGS §7 2026-12-18) |
| **Physics observables match**: track length vs KE (range–energy), total deposited energy vs KE, dE/dx profile (Bragg peak for protons), track width, projected angle; electron shower size; γ conversion opening angle | Real-vs-generated distributions + ratio panels, per particle | `paper_plots/ldm_fidelity/ldm_fidelity.py` (protons) | ~ (protons ✓ data 2026-12-13, job 2145433, FINDINGS §7: lengths match, energy 2.3% low, width 1.7% wider, Bragg peak in place; `plot_ldm_fidelity_{observables,dedx,vs_ke}.png`. Electrons, photons ✗) |
| **Conditioning is faithful**: an independent regressor (reco ResNet) on generated images recovers the conditioning momentum about as well as on real images | Scatter, residuals | `paper_plots/ldm_fidelity/plot_ldm_fidelity_reco.png` | ✓ data, protons (2026-12-13, FINDINGS §7). **Not "about as well":** 3D median 5.1° generated vs 1.6° real, |p| −1.2%. 2026-12-14 (job 2462777): rescaling generated images by 1/0.977 gives 3.0° and removes the |p| bias, so most of the gap is the 2.3% energy scale; claim reworded in III D and `fig:ldm_samples` (d) |
| [added] Tails: kink rate and other rare topologies in generated vs real samples. This motivates renoising in §5 | Rate table | `ldm_fidelity.py` §2 | ✓ data, protons (rates match: ≥ 30° 0.72% vs 0.73%; so §5 argues rarity, not under-production) |
| [added] Stochasticity: spread of samples at fixed p vs the spread of real events at the same p. This is what the gradient averaging relies on | Figure | ✗ | ✗ |
| Photons: LDM trained (epoch 150): direction right, energy ~12% low (`ldm_check.py`, FINDINGS §4 2026-12-01) | `studies/study_plots/ldm_check/photon_final/` | `ldm_check.py` | ~ (conversion observables still owed) |

## 3. Inference loop, and why an OT loss
| Claim | Figure / table | Script / source | Status |
|---|---|---|---|
| Algorithm: differentiable DDIM, gradient averaging over B samples, KE projection, initial guess | Algorithms 1–3 | `paper_plots/pseudocode/pseudocode.tex` | ~ (update to final config) |
| **L2 fails**: for thin tracks, pixel-wise L2 is flat once generated and target tracks stop overlapping, so its gradient vanishes or points the wrong way. OT moves mass across pixels and gives a smooth basin | Loss vs momentum offset (L2, SW, EMD) + gradient direction | `paper_plots/compare_losses/l2_vs_emd/` (Jun 2026, current proton checkpoint) | ✓ (Zev 2026-12-11: sufficient, no further L2 study; in the draft as `fig:l2_vs_emd`, FINDINGS §1; re-rendered 2026-12-11 by `l2_vs_emd_paper.py`; 2026-12-14: the draft uses the noise-averaged version, `l2_vs_emd_variants.py noiseavg`, Zev) |
| [added] L2 vs SW in actual inference, same events, final config otherwise | Paired table | `submit_dual_vs_single.sh` L2 arm; `dual_vs_single_report.py` "OT loss − L2" block | ✓ data (2026-12-11, job 1259632, held out, 2 seeds, FINDINGS §1: suw1 − L2 |Δp| −116.2 ± 7.1 val / −52.2 ± 5.5 kinked; SW − L2 −33.9 ± 3.8 / −48.3 ± 5.5; L2 \|p\| 8–15% low). Table/figure in `paper_plots/` owed |
| SW1 approximates EMD at a fraction of the cost | Agreement + timing | `paper_plots/compare_losses/slicedW_vs_emd/` | ~ |
| Normalised losses discard total energy (|p|); unbalanced sliced W1 restores it. **2026-12-18 (job 3604643):** SUW₁ is 1.5× sharper in |p|; at fixed projected length SW₁ is flat in p_z (0.5% of its |p| range) and SUW₁ rises 5× more through the deposited energy, for tracks out of the plane only | `fig:loss_landscape` (a) |p|, (b) p_z at fixed projected length, 16 events | `pz_fixed_length_scan.py` (GPU) → `loss_landscape_paper.py` (login) in `paper_plots/compare_losses/unbalanced_sliced/` | ✓ (FINDINGS §1 2026-12-18) |
| Initial guess: convex hull (protons), vertex (electrons) | Guess-vs-truth | `paper_plots/initial_guess/`, `paper_plots/electron_inital_guess/` | ~ / ✓ |

## 4. Single-proton inference
| Claim | Figure / table | Script / source | Status |
|---|---|---|---|
| Config selection: loss × renoise jointly on val + kinked, one config for both | Heatmap, Pareto | `studies/study_scripts/joint_proton_report.py` | ~ (all 26 runs done 2026-12-11, job 1259631; best-of-grid on tuning events) |
| **Headline**: recovered vs truth, residuals (px, py, \|pz\|, \|p\|, angle) on held-out val, final config, 2 seeds | Scatter + residuals + numbers table | `studies/common/summary.py` | ✗ |
| [added] Resolution vs KE and vs dip angle (large \|pz\| means a short projected track) | Binned resolution curves | `studies/study_scripts/proton_resolution_report.py` | ✓ data (2026-12-16, held out, 2 seeds, FINDINGS §3: flat in KE; one view is worst in plane, not at steep dips). Paper figure not made |
| [added] Baselines on the same events: initial guess and reco ResNet (direct regression) | Table | `studies/study_scripts/baselines_report.py` → `studies/study_plots/baselines/` | ✓ data (2026-12-13, job 2145433, held out, 2 seeds, FINDINGS §3: fit − reco +44.8 ± 4.5 MeV/c val, +32.0 ± 2.6 kinked; fit − hull −158 ± 7 val). Framing open (ROADMAP D4) |
| [added] Robustness to the start: random / perturbed initial guesses converge | Figure | `init.*_jitter`, `random_frac` options exist | ✗ for protons (done for electrons) |
| pz degeneracy of one view: loss valley in pz, sign unidentifiable (sets up §7) | Loss surface | `paper_plots/pz_degeneracy/pz_loss_surface/` | ~ |

## 5. Renoising and rare-tail (kinked) events
| Claim | Figure / table | Script / source | Status |
|---|---|---|---|
| Method: warm start from the previous image at a step-dependent noise level, with a shortened DDIM chain | Schematic | `renoising_related_work.md` | ✗ |
| **Kinked tracks need renoising**: from pure noise the LDM rarely draws the kink, so the fit is biased. Warm starts keep the kink and the fit converges | Example kinked events: generated image vs step, with and without renoise | `rare_tail_events/plots/kinked_{3,8}_*` | ~ |
| Quantitative: renoising lowers |Δp| on both sets and costs 0.69× the time. Held out, SUW₁: val −7.4 ± 2.2, kinked −9.0 ± 2.3 MeV/c; SW₁: −2.9 ± 1.4, −9.7 ± 2.3. Only SW₁ gains clearly more on kinked. On kinked the xy angle improves 6.6° → 2.2°, while |pz| gets worse | Table (`tab:renoise`) | `heldout_renoise_report.py` | ✓ data (2026-12-17, job 2927886, 2 seeds, FINDINGS §3); in the draft since 2026-12-17 |
| |Δp| vs renoise level (end fraction) | Curves | `joint_proton_report.py`, `studies/study_plots/renoising/` | ~ (tuning events, one seed) |
| ~~Renoising makes the unbalanced loss work on kinked~~ Dropped 2026-12-17: held out, SUW₁ beats SW₁ on kinked without renoising too (−4.7 ± 2.1) | — | `heldout_renoise_report.py` | — |
| Cost: s/step vs renoise fraction | Plot | `paper_plots/timing_tests/` | ~ |
| [added] Caveats: the stop-gradient through `z_clean`; bias toward the previous image | Text / ablation | — | ✗ |

## 6. Two-proton inference, including small opening angles
| Claim | Figure / table | Script / source | Status |
|---|---|---|---|
| Both momenta recovered vs opening angle, down to small angles | |Δp| and angle error vs opening angle (permutation-matched) | `studies/study_scripts/proton_pairs_report.py` → `studies/study_plots/proton_pairs/` | ✓ data (256 pairs, 2 seeds, FINDINGS §5 2026-12-16: headline is per-track renoising, 71.5 MeV/c per track, 64 below 2° and 76 at 30–90°; jobs 2296816, 2417123, with the other arms from 2145493); paper figure `fig:multi` done (`paper_plots/multi_proton/proton_pairs_paper.py`, 2026-12-17), in the draft |
| Initial guess for two tracks vs separation | Figure | `paper_plots/initial_guess/convex_hull_guess/plot_ang_error_vs_sep.png` | ~ |
| [added] Renoising with two tracks: today the shared `z_clean` comes from the summed image. Check that it doesn't pull each track toward the pair | Ablation renoise on/off | `proton_pairs_report.py` | ✓ data (2026-12-13, job 2145493: shared latent hurts, −17.3 ± 2.0 MeV/c for none; 2026-12-16, jobs 2296816 + 2417123, 2 seeds: per-track latent beats shared by 20.6 ± 2.2 and none by 3.3 ± 1.2; drawn in `fig:multi`) |

## 7. Dual projection recovers pz
| Claim | Figure / table | Script / source | Status |
|---|---|---|---|
| A single view gets |pz| at best (from energy, through the unbalanced loss), never its sign. Fitting xy + xz together gets the full 3D momentum | 3D residuals, sign accuracy, 3D angle | `dual_*` studies, `edep_protons64_xy_xz` | ✓ data on current code (2026-12-10, FINDINGS §5: single-view SW flattens steep tracks, with |pz|/|p| 0.47 low for |pz|/|p| ≥ 0.5; suw1 within 2%; dual unbiased in every bin) |
| **Dual (SW or suw1) vs single-view suw1 on the same events**: compare on |pz| error (fair to single view) and on signed pz / 3D angle | Paired table | `submit_dual_vs_single.sh` (`heldout_val256/`, `heldout_kinked256/`); report `dual_vs_single_report.py` → `studies/study_plots/dual_proton/` | ✓ data (2026-12-10, jobs 892386 + 1104297, held out, 2 seeds, FINDINGS §5: suw1 dual − single |Δp| −32.9 ± 4.2 val / −32.5 ± 3.0 kinked, pz sign 100% val / 97–98% kinked). Paper figure (`paper_plots/`) and `tab:single` columns owed |
| [added] **Two-projection fits of steep tracks get stuck** because the hull guess sees only xy (2026-12-16, FINDINGS §5): 41% of val tracks along z end > 10° off, against 3% along y. No fix planned (Zev, 2026-12-16): state it as a limitation | Text, from the finished runs | `studies/study_scripts/proton_resolution_report.py` part 4 | ✓ data |
| Dual on kinked | Same | `submit_dual_vs_single.sh` (`heldout_kinked256/`) | ✓ data (2026-12-10, same jobs; events seen by the kinked512 sweeps) |

## 7b. Single electrons and photons (D3)
| Claim | Figure / table | Script / source | Status |
|---|---|---|---|
| The vertex initial guess is already strong (median xy direction error 0.97°) | Guess-vs-truth | `paper_plots/electron_inital_guess/` | ✓ |
| **For electrons, the true momentum does not minimise the image loss.** The fit lowers the loss below its value at the truth while moving away from the true \|p\|. So the limit is in the objective (LDM + loss), not the optimizer | loss(truth) vs loss(fit) per event; loss vs \|p\|/\|p_true\| scan, with protons as the control, SW vs suw1 | `paper_plots/loss_at_truth/loss_at_truth.py` (truth/init/fit part); \|p\| scan ✗ | ~ (2026-12-09, job 827103: suw1 fit < truth in 71% for electrons, photons flat. **Reframe:** fit < truth is expected of any fit and survives a proper score (job 837857); the defensible claim is that the loss can't tell a 38%-off initial guess from the truth. Geant4 oracle (2026-12-10, `studies/edep_bench/oracle_report.txt`): physics showers also tie init and truth and also favor the fit, so the limit is the information per image under these losses, not the LDM. Candidate figure: LDM vs Geant4 log-ratio table / bars) |
| Inference recovers vertex-quality direction from weak (30°) starts | Weak-start plot | `electron_power_report.py`; held out: `studies/study_scripts/heldout_em_report.py` | ✓ data (2026-12-18, jobs 2928065 + 3243620, held out, 2 seeds, FINDINGS §4): e `ang30` λ3 3D 23° → 9.4–9.5° vs guess 7.9° (paired +1.4 ± 0.9°, but xy +4.1 ± 0.7°); λ10 → 11.7–11.9°. Figure panels (c, d) still use tuning-set `ang30_pm05` runs (decision for Zev, ROADMAP) |
| The unbalanced loss + renoise trade angle for \|p\| | Trade-off plot | `electron_power_report.py`, `electron_all_runs.py` | ~ |
| Photons: same metrics. Fits don't beat the vertex start (λ10 +4.3 ± 2.3° 3D paired; dual +17.9°); random starts reach ~10° xy / ~20° 3D; \|p\| runs to `ke_max` | Per-arm init→final table; weak-start plot (`photon_val128_init/plot_photon_tuning.png`) | `tuning_report.py`, `studies/temp_plots/photon_first_paired.py`; held out: `studies/study_scripts/heldout_em_report.py` | ✓ data (2026-12-18, held out, 2 seeds, FINDINGS §4 `[paper]`): const05 vertex start +6.3 ± 1.3 MeV/c, 3D tie (−0.1 ± 1.3°; +2.3 ± 1.0° without near-empty), median 12.4° → 16.2–16.3°; dual const05 4.6° → 10.2–11.2° (+4.3 ± 1.2°, better in 25%; the old +17.9° used default renoise); random → xy 9.5–11.8°, 3D ~21°. In the draft (V C) since 2026-12-18 |

## 8. Multi-particle inference: proton + electron (TBD)
Needs new code (see ROADMAP pillar 7): one generator per track, per-track particle constants and KE bounds, a per-track renoise latent (the two AEs have different latent spaces), mixed initial guesses, and a mixed p+e dataset.
| Claim | Figure / table | Script / source | Status |
|---|---|---|---|
| p + e from a common vertex: both momenta recovered vs opening angle | As §6 | `pe_vs_photon_report.py` (accuracy table) on `pe_*_pe128_hpe` | ~ (full runs done, job 42196, 2026-12-08; one seed; final λ pending D7) |
| One loss for both particles (protons prefer suw1 λ=3, electrons λ=10) | Ablation | ✗ | ✗ |

## 9. Particle-hypothesis comparison (TBD)
| Claim | Figure / table | Script / source | Status |
|---|---|---|---|
| **Model order from the loss** (D6): 1→2 tracks gives a large loss drop on a 2-track image, while 2→3 adds little. The elbow picks the number of tracks | Loss vs number of fitted tracks for known 1/2/3-track events; confusion matrix of chosen vs true order vs opening angle | `submit_proton_model_order.sh` → `hypothesis_rescore.py`, `model_order_report.py` | ~ (phase 1, 1 vs ≥ 2 protons, jobs 2145497 + 2264439, 2026-12-13: held-out balanced accuracy 0.995 with suw1, flat in angle down to 0–5°, SW 0.966; draft figure `studies/study_plots/model_order/plot_model_order.png`. Second seed done 2026-12-16 (job 2417124): SUW₁ 0.990, SW₁ 0.977, 95% of pairs < 10°. **2026-12-17, final config, two seeds (jobs 2925249, 2925252; FINDINGS §5): SUW₁ 0.995 / 0.992; shape only (SW₁ fit and score) 0.872 / 0.857, AUC 0.87, 68% / 73% of pairs < 10°. This replaces the SW₁ 0.966 / 0.977 and 94–95%, which came from SUW₁ fits. The draft figure, V E, abstract and conclusions use the new runs since 2026-12-17.** ~~Owed: 3-track hypotheses (phase 2).~~ **2026-12-18, 3-track hypotheses, one seed (job 3279534; FINDINGS §5): shape-only AUC 2 vs 3 0.940, three-way balanced accuracy 0.831; SUW₁ 0.989 is energy (deposit-cut AUC 0.999). In the draft since 2026-12-18: one sentence in V E and Appendix B, `fig:three_track` (`paper_plots/multi_proton/three_track_paper.py` → `paper/images/plot_three_track_paper.pdf`; two-fold three-way balanced accuracy 0.849).** 2026-12-14: a total-energy cut alone scores 1.000 on these sets, so the paper leads with shape-only SW₁ (~~fit 94% of pairs < 10°~~ 68–73% after the SW₁ refit, vs hull 7–15%); `paper_plots/multi_proton/model_order_paper.py` (a) SUW₁, (b) SW₁, (c) by angle with the hull baseline. ResNet on pairs: `resnet_pairs_report.py`, FINDINGS §5 12-14) |
| Particle type at equal order: does e + an overlapping p look like a γ (e⁺e⁻ V)? At which opening angles does it fail? | Example events + per-type loss distributions; ΔL = L(γ) − L(p+e) vs angle, AUC vs SW1-matched photons | `match_photons.py`, `hypothesis_rescore.py`, `pe_vs_photon_report.py` | ✓ data 2026-12-17 (256 new pairs, two seeds, jobs 2975836 + 2975849): SW AUC 0.775 [0.74, 0.81] vs dE/dx V3 0.815 / V1 0.958 / boosted rings 0.985. The figure, Sec. V F and II E use these numbers since 2026-12-17. Fit-only score (Zev, 2026-12-17). Superseded: (energy-matched set, job 829433, 2026-12-10: SW AUC 0.84 [0.77, 0.91] vs dE/dx V3 0.79 / V1 0.94 / boosted rings 0.98; energy-aware scoring invalid there (γ LDM energy-starved); figures `studies/study_plots/pe_vs_photon/ematched_sw/`. Original set, job 42196, 2026-12-08: SW AUC 0.70 [0.61, 0.79], suw1 0.997; figures `studies/study_plots/pe_vs_photon/sw/plot_pe_vs_photon_{delta,examples}.png`; second seed owed. Shape-only SW1 is the headline: photons deposit < ~70 MeV vs 73–149 for p+e, so energy alone separates them) |
| Calibration: the elbow threshold is set on events of known order. Type comparisons use per-type loss distributions, since the loss floor differs by particle (the electron SW floor at truth is ~10× the proton one). One loss for all particles (D7) | Method text | ✗ | ✗ |

## 10. Cost, limitations, outlook
- Cost: s/event, GPU memory, packing throughput, scaling with the number of tracks (`paper_plots/timing_tests/`, `memory_tests/`; remeasure on the final config).
- Limitations: KE projection, and extrapolation outside the training range; electron |p| weakly constrained; selection bias in tuning (handled by held-out runs); simulation only.
- [added] Uncertainty: the method gives point estimates. **2026-12-16: the final loss flags bad proton fits** (AUC 0.87–0.88 with two projections, 0.67–0.75 with one; FINDINGS §3); the spread over two restarts is weaker. Add it to the single-proton results or the discussion. Note that for electrons, SW and momentum error were weakly anti-correlated across runs.
- Outlook: [added] cross-simulator test on PILArNet (`datasets/pilarnet_hdf5` exists), real data, more particle types, posterior sampling.

## Figure conventions for the paper
- Each paper figure gets one script under `paper_plots/<section>/`. It reads results roots and writes `plot_<script>.png` (plus a PDF for the draft) and a `.txt` with the numbers shown.
- Record each figure's results roots and job IDs in its script header and in the matching `docs/FINDINGS.md` entry.
