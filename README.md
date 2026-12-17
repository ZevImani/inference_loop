# inference_loop

Recover the 3D momentum of proton tracks (or electron showers) from 2D detector images by running gradient descent through a momentum-conditioned latent diffusion model (LDM).

Given a target image, the loop starts from an initial guess of `(px, py, pz)` for each track. At each step it:

1. Generates images for the current guess with the LDM.
2. Measures how far they are from the target with an image-space loss (sliced unbalanced W1 for protons, sliced Wasserstein-1 for electrons and photons, by default).
3. Backpropagates through the diffusion sampler and updates the momenta.

For multi-track events, the image generated for each track is summed before the loss, so a single loss drives all the tracks.

The repo has two parts:

- **`protoninfer/`**: the inference library. Use it to run inference on your own images.
- **`studies/`**: scripts that run inference over whole datasets and write summary plots.

## Installation

Everything runs in the `ldm` conda environment defined in [`latent-diffusion/environment.yaml`](latent-diffusion/environment.yaml). That file pins every package the inference loop and the analysis scripts use. A GPU is strongly recommended.

1. **Clone with submodules:**

   ```bash
   git clone --recurse-submodules git@github.com:zevimani/inference_loop.git
   cd inference_loop
   ```

2. **Create the `ldm` environment** from the submodule:

   ```bash
   cd latent-diffusion
   conda env create -f environment.yaml
   conda activate ldm
   cd ..
   ```

   The environment file ends with `-e .`, which installs the latent-diffusion code in editable mode so that `ldm` can be imported. It has to be run from inside `latent-diffusion/` so that `.` points at that directory.

   The conda step installs `torchvision` 0.8.1, which brings in conda PyTorch 1.7. The pip step then replaces that with `torch` 2.4.1; the inference loop needs PyTorch ≥ 1.10. With this combination, the pure-Python parts of `torchvision` (transforms, models, `make_grid`) work, and those are the only parts this code uses. Its compiled ops, such as `torchvision.ops.nms`, don't work.

3. **Install this package** into the environment:

   ```bash
   pip install --no-deps -e .
   ```

   `--no-deps` stops pip from changing the PyTorch build that is already installed.

4. **Point `configs/paths.yaml` at your trained LDMs**: set `models.proton.ldm_checkpoint` and `ldm_config`, and `models.electron.*` for electrons (see [Configure paths](#configure-paths)). On the author's cluster, the trained edep LDM is `/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt` (see the [latent-diffusion README](latent-diffusion/README.md#trained-edep-checkpoints)).

### Tested versions

These are the main versions pinned in `environment.yaml`:

| Package | Version |
| --- | --- |
| python | 3.8.12 |
| torch | 2.4.1 (CUDA 12.1) |
| numpy | 1.24.4 |
| scipy | 1.9.3 |
| matplotlib | 3.7.5 |
| omegaconf | 2.1.1 |
| geomloss | 0.2.6 |
| pytorch-lightning | 1.5.0 |
| POT | 0.8.2 |

`geomloss` works without `pykeops`, using its plain-PyTorch backend, which is fast enough for 64×64 images.

### Configure paths

Every filesystem location is set in [`configs/paths.yaml`](configs/paths.yaml): one LDM config and checkpoint per particle (`models.proton`, `models.electron`, `models.photon`), the datasets, and the output root. An older paths file with top-level `ldm_config` / `ldm_checkpoint` still works as the proton model. Relative paths are resolved against the repo root, and `~` and `$VARS` are expanded.

> **Note:** the committed `paths.yaml` contains the absolute paths used on the author's cluster (`/n/holystore01/...`). They won't exist on your machine, so replace `latent_diffusion_dir`, the `models.*` entries and the `datasets.*` entries with your own locations before running anything.

To keep your own copy outside the repo, point an environment variable at it:

```bash
export PROTONINFER_PATHS=/path/to/my_paths.yaml
```

## Quick start

### Command line: one image

```bash
python -m protoninfer event.npy                              # 1 track, default settings
python -m protoninfer event.npy --truth 120 -80 200          # compare against a known momentum
python -m protoninfer pair.npy --n_tracks 2 optimizer.lr=0.05
python -m protoninfer xy.npy --xz_image xz.npy               # fit one track to both projections
python -m protoninfer shower.npy particle=electron           # electron LDM and electron settings
```

- **Input:** the image is a `(H, W)` `.npy` array. It can also be a 0-d object `.npy` holding a dict with `'image'` and, optionally, `'momentum'`.
- **Output:** results go to `inference_results/<run_name>/`, and the best-fit momentum is printed at the end.
- **Plots:** per-event plots need truth momenta, so without `--truth` only the data files are written.

After `pip install -e .`, the same interface is also available as the `protoninfer` command.

### Python

```python
import numpy as np
from protoninfer import infer, load_inference_config

cfg = load_inference_config('configs/inference/default.yaml',
                            overrides=['optimizer.lr=0.05', 'init.use_pmag=true'])

image = np.load('event.npy')
results = infer(image, true_momentum=None, cfg=cfg, n_tracks=1,
                output_dir='inference_results', run_name='my_event')

best = int(np.argmin(results['dist_path']))
print(results['mom_path'][best], results['dist_path'][best])
```

`infer()` loads the LDM from `paths.yaml` on every call unless you give it a generator. When processing many images, load the model once and pass it in:

```python
import torch
from protoninfer import DifferentiableLDMGenerator, load_ldm

device = torch.device('cuda')
generator = DifferentiableLDMGenerator(load_ldm(device), device='cuda')
for image in images:
    infer(image, cfg=cfg, generator=generator, device=device, run_name=...)
```

For electrons, set `particle` in the config and build the generator for the same particle (a mismatch raises an error):

```python
cfg = load_inference_config(overrides=['particle=electron'])
generator = DifferentiableLDMGenerator(load_ldm(device, particle='electron'), device='cuda', particle='electron')
```

`infer()` returns a dict with these keys:

| Key | Contents |
| --- | --- |
| `img_path` | Generated image at each step |
| `dist_path` | Loss at each step |
| `mom_path` | Momenta at each step |
| `lr_path` | Learning rate at each step |
| `data_dir` | Directory holding the saved `.npy`/`.pt` files |
| `plot_dir` | Directory holding the plots |
| `elapsed` | Wall-clock time |

## Configuration

Hyperparameters are defined as typed dataclasses in [`protoninfer/config.py`](protoninfer/config.py) and set with YAML. Unknown keys, wrong types and invalid choices raise an error rather than being silently ignored.

[`configs/inference/default.yaml`](configs/inference/default.yaml) lists every setting with a comment. The groups are:

| Group | Settings |
| --- | --- |
| top level | `particle` (proton / electron / photon), `n_iterations`, `min_distance` (early-stop threshold; `null` picks the loss's default, doubled for dual-projection fits), `init_only` (score the initial guess without optimizing; see [Initial guess only](#initial-guess-only)), `target_threshold` (zero target pixels below this many MeV, xy and xz, before the initial guess and the fit; default 0.05 for protons, `null` = no cut for electrons and photons) |
| `optimizer` | `name` (SGD / adam / adamw), `lr`, `lr_min`, `gradient_clip`, `reparam_pmag`, `newton_pz`, `fix_pz`, `ke_min`, `ke_max` |
| `sampling` | `avg_grad`, `batch_size`, `fixed_z`, `ddim_steps_standard`, `ddim_steps_gradient` |
| `loss` | `name` (sw, emd, unbal_emd, w2, energy, gaussian_mmd, laplacian_mmd, l2), `kwargs` |
| `init` | `method` (hull / random), `use_pmag`, `init_pz` |
| `renoise` | `frac`, `schedule`, `min`, `step_ref`, `truth_init`, `truth_every_step`, `scale_steps`, `min_steps`, `per_track_latent` |

### Defaults: loss, early stopping, renoising and energy bounds

- **Final proton config (2026-12-13):** `suw1_l3-s10_e04` from the joint study (docs/FINDINGS.md §3): loss `sliced_uw1` with `lam: 3`, renoise `schedule: step`, `frac: 1.0`, `min: 0.4`, `target_threshold: 0.05`, early stop at the suw1 default 0.14. Before 2026-12-13 the defaults were `loss.name: sw` and `renoise.min: 0.1`; `particles/electron.yaml` and `particles/photon.yaml` keep those, so electron and photon fits are unchanged. Mixed p+e fits (`particle: proton`) now get the proton defaults.
- **Loss:** protons use sliced unbalanced W1 (`loss.name: sliced_uw1`, `loss.kwargs: {lam: 3}`); electrons and photons use sliced Wasserstein-1 (`sw`). Both use L = 64 projection directions (`loss.kwargs.n_proj`). Switching the loss with `loss.name=sw` (or any loss without `lam`) drops the default `lam` silently, since OmegaConf can't clear a dict key from the command line; a key no loss takes raises an error.
- **Pixel cut:** the simulated images keep pixels ≥ 0.005 MeV, but the proton generator zeroes generated pixels below 0.05 MeV (electrons and photons: 0.005 on both sides). `target_threshold: 0.05` applies the generator's cut to proton targets too. **This is the proton default since 2026-12-10** (part of the final proton config); `particles/electron.yaml` and `particles/photon.yaml` set it to `null`, and `target_threshold=null` turns it off. It is refused for mixed-particle fits (`tracks=[proton,electron]`): the overlay's proton image is cut before summing, and `configs/studies/pe.yaml` / `pe_photons.yaml` set `null` (from the CLI, pass `target_threshold=null`). The cut removes ~0.24% of a proton's energy (docs/FINDINGS.md §7).
- **Early stopping:** `min_distance: null` uses a per-loss threshold: 0.14 for `sw` (L = 64), `sw_mass` and `sliced_uw1`, and 0.056 for `emd` (Sinkhorn EMD). Other losses fall back to 0.05. For suw1 λ = 3, an offline replay on the joint study puts 0.14 within 1 SEM of no early stopping, with ~28% fewer steps (FINDINGS §3). Setting `min_distance` to a number always overrides the per-loss value.
  - *Dual-projection fits double the default.* With `--xz_image`, `dual_proj` or `dual_kinked`, the loss is the xy loss plus the xz loss, so `min_distance: null` becomes 2 × the per-loss value (0.28 for `sw`, 0.112 for `emd`). This applies the same cut per view as a single-projection fit. An explicit `min_distance` is compared with the summed loss as given, so `min_distance=0.14` on a dual fit is twice as strict per view. Each run's `config.yaml` records the threshold it used. Until 2026-11-02 the dual default was not doubled (0.14 on the sum): `dual_val128_threshold` stopped early in 59% of events against 99% for single-projection `val128_threshold`, and dual runs took ~34 of 40 steps.
  - *Tighter thresholds were tried and reverted (Nov 2026).* The cuts 0.064 (`sw`) and 0.0165 (`emd`) are the loosest best-of-batch cuts that let fewer than 1% of momenta off by ≥ 5% of |p| pass. They come from the ROC in `paper_plots/compare_losses/slicedW_vs_emd/threshold/sw_threshold.py --offsets pct`. The `dual_val128_threshold` and `dual_kinked64_threshold` studies (`studies/submit_scripts/archive/submit_dual_threshold_compare.sh`) compared them with the current values. The tighter cuts almost never triggered early stopping, and a paired per-event comparison found no change in |Δp| (Wilcoxon p = 0.29–0.97). With `emd` on val128, the final loss went down in 80% of events but the momenta did not improve, and run time rose by 33%.
- **Renoising:** dynamic, on by default. Each DDIM run starts from the previous image noised to `frac × T_max`. With `schedule: step`, the fraction follows the size of the last momentum update: it is `frac = 1.0` for a step of `step_ref` (50 MeV) or more, and falls linearly to `min` as the step shrinks (0.4 for protons, 0.1 for electrons and photons). With `scale_steps: true`, the gradient DDIM chain gets shorter as the fraction drops, using about `ddim_steps_gradient × fraction` steps (at least `min_steps`), so the timestep spacing stays the same. In a multi-track fit with one LDM, each track gets its own renoise latent, encoded from its own best sample (`per_track_latent: true`, the default since 2026-12-16; mixed-particle fits always do this). `per_track_latent: false` shares one latent encoded from the summed image, which is ~21 MeV/c per track worse on proton pairs (FINDINGS §5). Sharing was the only behavior before 2026-12-13, so a multi-track run of one particle type whose `config.yaml` has no `per_track_latent` entry used the shared latent. Multi-track fits that use `truth_init` or `truth_every_step` need it set to `false`.
- **Energy bounds:** the LDM was trained on protons with kinetic energy 50–100 MeV (|p| ≈ 310–445 MeV/c). Outside that range it extrapolates and can still produce a plausible track, so the loss keeps falling while |p| drifts far out of range. The initial guess and every optimizer step are therefore projected radially back into `optimizer.ke_min`–`ke_max` (default 40–110 MeV, i.e. |p| = √(KE² + 2·KE·m_p) ≈ 277–467 MeV/c). The projection does nothing while |p| is inside the bounds. A fit that ends exactly on a bound means the image did not pin down the energy. Set a bound to `null` to remove it.

### Electrons

`particle: electron` switches to the electron LDM (`models.electron` in `paths.yaml`, trained on electrons64: KE 10–100 MeV, isotropic) and to the constants in [`protoninfer/particles.py`](protoninfer/particles.py):

| | Proton | Electron |
| --- | --- | --- |
| LDM momentum normalisation (`mom_scale`) | 500 MeV/c | 100 MeV/c |
| Pixel cut on generated images | 0.05 MeV | 0.005 MeV |
| Mass (for the KE bounds) | 938.272 MeV | 0.511 MeV |
| Hull pixel cut / scale | 0.05 MeV / 16.5 MeV/c per px | 0.1 MeV / 1.36 MeV/c per px |

The optimizer works in the LDM's normalised units, so `lr`, `lr_min` and `gradient_clip` carry over unchanged (`lr = 0.1` is ~10 MeV/c for electrons). The settings given in MeV are replaced by [`configs/inference/particles/electron.yaml`](configs/inference/particles/electron.yaml), which is merged automatically right after `default.yaml` whenever `particle=electron`, so later files and overrides still win: `ke_min`/`ke_max` 8–110 MeV, `renoise.step_ref` 10 MeV, and random inits with |p| from 20 to 100 MeV/c. The hull constants come from [`datasets/calibrate_initial_guess.py`](datasets/calibrate_initial_guess.py).

Known limitations (first tests, Nov 2026):

- **|p| is weakly constrained.** SW1 compares normalised images. For electrons, the best-of-32 SW1 of LDM samples at the true momentum (median 0.98) is no lower than at |p| × 1.3 (0.78), so the loss carries little energy information. Showers above ~50 MeV leave the 19.2 cm crop and look alike, and in 4-event tests those fits ran to the 110 MeV `ke_max` bound. The xy direction was recovered within 1–4°, and the dual-projection 3D direction within 2–6° (19° for a 12 MeV event).
- **The early-stop thresholds are proton values.** The SW1 floor at the true momentum is ~10× the proton one (best-of-32 median 0.98 vs 0.08), so `min_distance: null` (0.14) rarely triggers and electron fits usually run all `n_iterations`.

Override any setting on the command line with dotted `key=value` pairs:

```bash
optimizer.lr=0.05  loss.name=unbal_emd  loss.kwargs.reg_m=1.0  renoise.frac=0.3
loss.name=emd                                      # Sinkhorn EMD; min_distance becomes 0.056
loss.kwargs.n_proj=128  min_distance=0.12          # more SW projections, custom threshold
renoise.frac=0                                     # turn renoising off
renoise.schedule=constant  renoise.frac=0.4  renoise.scale_steps=false   # fixed renoise level
```

### Photons

`particle: photon` switches to the photon LDM (`models.photon` in `paths.yaml`, trained on photons64: E 10–100 MeV, isotropic, same generator settings as electrons64). It has the electron LDM's architecture and `mom_scale` (100 MeV/c), so [`configs/inference/particles/photon.yaml`](configs/inference/particles/photon.yaml) starts as a copy of the electron settings. Photons are massless, so |p| = E and `ke_min`/`ke_max` are energy bounds.

Two differences from electrons matter:
- **The crop is centred on the first interaction** (Compton scatter or pair conversion), not on the photon's origin. The vertex guess (`init.method: vertex`, the photon default) anchors there. A conversion leaves two tracks at the vertex, so its sinθ constant is about twice the electron one. Constants are in [`protoninfer/particles.py`](protoninfer/particles.py), from `paper_plots/electron_inital_guess/plot_electron_initial_guess.py --particle photon` (outputs in `paper_plots/photon_initial_guess/`).
- **About 8% of photons leave less than 10% of their energy in the crop** (a Compton scatter, then conversion outside it). Neither the guess nor the fit can recover them. The vertex guess returns no direction for the emptiest, which then start from a random init. `tuning_report.py` reports photon runs with and without these events.

Before running photon inference on a new checkpoint, check the LDM (GPU, ~10 min):

```bash
python studies/study_scripts/ldm_check.py --particle photon      # -> studies/study_plots/ldm_check/photon/
python studies/study_scripts/ldm_check.py --particle electron    # the same checks on the electron LDM, as a reference
```

It compares real and generated images at the same momenta (deposited energy / |p|, extent, near-vertex energy, and the initial guess's direction error on both). It scans the loss on the inference path over |p| × 0.5–1.5 and rotations of 10–40° around the truth, for SW1 and suw1 λ = 3, 10. It also times one gradient step.

### Mixed particles: proton + electron

`tracks: [proton, electron]` fits one track per listed particle to the same image. The image model is the sum of the tracks' generated images. Each track uses its own LDM (`models.<particle>`), its own momentum normalisation and its own KE bounds. The bounds come from `optimizer.ke_*` for tracks of `particle`, and from `configs/inference/particles/<p>.yaml` for the others (proton 40–110 MeV, electron 8–110 MeV). Every other setting (loss, lr in normalised units, renoise) comes from the config as usual.

- **Renoising:** each track keeps its own latent, encoded from its own best sample by its own autoencoder, because the AEs' latent spaces differ. Same-particle fits (e.g. p+p in the `angles` study) also keep one latent per track by default, encoded by the one shared autoencoder (`renoise.per_track_latent: true`; `false` shares one latent of the summed image).
- **Initial guess:** `init.method: pe` (only for `tracks: [proton, electron]`) splits the image at 1.5 MeV/pixel, a cut that keeps 86% of a proton's energy and almost none of an electron's. Proton: the energy-weighted direction of those pixels from the vertex, with |p| from their sum. Electron: the direction of the remaining pixels near the vertex, with sinθ and |p| from the electron vertex guess on the image clipped at 0.4 MeV. On the 128 `pe` overlays the median xy direction error is 1.7° (p) and 4.5° (e). `hull` and `vertex` reject mixed tracks.
- **One hypothesis per run:** `tracks` also sets the number of fitted tracks, so the same events can be fitted under different hypotheses. If the hypothesis doesn't match the event, the per-event truth plots are skipped and the truth is still kept in `summary.npz`.

```bash
python studies/run_study.py -c pe n_events=128 inference.tracks=[proton,electron] inference.init.method=pe   # p+e hypothesis
python studies/run_study.py -c pe n_events=128 inference.particle=photon inference.tracks=[photon]            # γ hypothesis
python studies/study_scripts/hypothesis_rescore.py studies/results/<run> ...   # fresh-sample scores per hypothesis (GPU)
python studies/study_scripts/pe_vs_photon_report.py --label sw --pe-hpe ... --pe-hg ... --g-hpe ... --g-hg ...
```

The p+e overlays come from `datasets/pe_dataset/build_pe_dataset.py`. Proton and electron val images share the vertex pixel, the axes and the MeV units, so their sum is a p+e event from one vertex. The look-alike photons are the SW1-nearest photons64 val events to the co-linear overlays (`studies/study_scripts/match_photons.py`). Photons deposit far less energy than p+e, so a mass-aware loss (suw1) separates the two on energy alone, while SW1 compares shape only.

Energy-matched variant: `build_pe_dataset.py --max-edep-sum 85 --tag ematched` keeps overlays that deposit ≤ 85 MeV (a p+e deposits at least ~62 MeV, a photon at most ~95). `match_photons.py --tag ematched --edep-tol 0.05` then picks, for each one, the SW1-nearest photon among those within ±5% of its deposit. Fit it with `sbatch -J pe_vs_photon_ematched --export=ALL,EVSET=ematched studies/submit_scripts/submit_pe_vs_photon.sh` (results `pe_vs_photon_ematched/`). The conventional baseline is `dedx_benchmark.py [--tag ematched]`.

Studies nest these settings under `inference.`, for example `inference.optimizer.lr=0.05`.

## Running studies

[`studies/run_study.py`](studies/run_study.py) runs inference over `n_events` events from a dataset. It writes each event's outputs and a summary of the whole run.

```bash
python studies/run_study.py -c val n_events=128 run_name=val128_default
python studies/run_study.py -c kinked n_events=64 inference.renoise.frac=0.3
python studies/run_study.py -c angles n_events=100 data.angle_max=25
python studies/run_study.py -c electron_val n_events=128 run_name=electron_val128
python studies/run_study.py -c photon_val n_events=4 run_name=photon_smoke                  # photon smoke test
python studies/run_study.py -c electron_val n_events=128 run_name=electron_val128_init inference.init_only=true   # initial guess only
python studies/run_study.py -c pzdeg data.which=pz0 --print_config   # show the merged config and exit
python studies/run_study.py --plot_only  run_name=val128_default      # redraw summary plots only
```

`-c` takes either a path to a YAML file or the name of a file in [`configs/studies/`](configs/studies/). Settings are applied in this order, with later ones winning:

1. `configs/paths.yaml`
2. `configs/inference/default.yaml`
3. `configs/inference/particles/<particle>.yaml`, for a non-proton `inference.particle`
4. each `-c` file
5. `key=value` overrides

### Available studies

| Study | Events |
| --- | --- |
| `val` | Single tracks from the validation set |
| `kinked` | Single kinked tracks (512 events, `datasets/kinked_tracks/kinked_tracks/kinked512*.npy`) |
| `pzdeg` | One subset of the pz-degeneracy set (`data.which: ref` or `pz0`) |
| `pzboth` | Both pz-degeneracy subsets, with two-colour summary plots |
| `angles` | Two-track pairs, stratified across `[data.angle_min, data.angle_max]` degrees of the **projected** (xy) angle; ~184 pairs, at most ~4 per degree, no source indices (`data.seed: null` draws fresh pairs each run). For new two-proton work use `multi_proton` |
| `dual_proj` | One track fit against both its xy and xz projections |
| `electron_val` | Single electrons from the electrons64 validation set (`study: val`, `inference.particle: electron`) |
| `electron_dual` | One electron fit against both its xy and xz projections (`study: dual_proj`, `inference.particle: electron`) |
| `photon_val` | Single photons from the photons64 validation set (`study: val`, `inference.particle: photon`) |
| `photon_dual` | One photon fit against both its xy and xz projections (`study: dual_proj`, `inference.particle: photon`) |
| `pe` | Proton + electron overlays from a common vertex, 128 events sorted by 3D opening angle (`data.angle_max` keeps the smaller angles); fit as p+e with `inference.tracks=[proton,electron]` |
| `pe_photons` | Photons matched by SW1 shape to the co-linear p+e overlays, for the γ vs p+e hypothesis test |
| `multi_proton` | 1-, 2- or 3-proton events from held-out val batches 140–199 (`datasets/multi_proton/build_multi_proton.py`; pick `p1_val` / `p2_val` / `p3_val.npz` with `data.path`). Pairs are stratified on the true 3D opening angle (16 per degree below 10°), triplets on their smallest pairwise angle; `data.angle_min` / `angle_max` filter. The hypothesis is `inference.tracks` (e.g. `[proton,proton,proton]`); the hull guess gives at most 2 tracks. For 3, set `data.init_from=<the 2-track run on the same file>`: each event starts from that fit plus a third track along the energy it leaves unexplained (`add_residual_track`); `init.method=random` also works but is a weak start. A 3-track fit needs ~20 GB of GPU memory at batch 32, so it doesn't fit on a 20 GB MIG slice |

Electron and photon runs are named `<particle>_<prefix>_<timestamp>` by default. Any study can switch particles with `inference.particle=electron` (or `photon`), but its dataset has to match.

### Run-level settings

These are defined in [`studies/common/config.py`](studies/common/config.py):

| Setting | Meaning |
| --- | --- |
| `n_events`, `event_offset` | How many events to run, and where in the dataset to start |
| `run_name` | Output folder name. Defaults to `<study>_<timestamp>` |
| `output_dir` | Output root. Defaults to `studies/results` |
| `seed` | Seeds torch and numpy for a reproducible run. Unseeded by default |
| `save_plots` | Whether to write per-event plots. Off by default (see below) |
| `keep_img_path` | Keep each event's `img_path.pt`, which is large (deleted by default) |
| `data.*` | Study-specific settings, such as the dataset path |

> **Note:** `save_plots` is `false` by default. Per-event plots take up most of a run's disk space, and the summary plots don't need them. Each event still writes its small `.npy` data files, so `--plot_only` works either way. To look closely at a few events, turn the plots on with `save_plots=true`. The per-event animated GIF (`sgd_evolution.gif`) is no longer written. To draw one for an event, run with `keep_img_path=true` and then `python -m protoninfer.plotting event_NNN --results-root <run_dir>/events`.
>
> To free space from older runs that saved per-event plots, delete their `events/*/plots/` folders. The data files and summaries are kept:
>
> ```bash
> python studies/clean_event_plots.py --dry_run                 # sizes per run, nothing deleted
> python studies/clean_event_plots.py                           # everything under output_dir (asks first)
> python studies/clean_event_plots.py studies/results/<run_name>
> ```

### Output layout

```
<output_dir>/<run_name>/
    config.yaml              # fully resolved config used for this run
    events/event_NNN/
        data_files/          # dist_path.npy, mom_path.npy, target_img.npy, truth_mom.npy, best_img.npy, ...
        plots/               # only with save_plots=true: sgd_images.png, initial_final.png, ...
    summary/
        summary.npz          # final_emds, final_momentum, truth_momentum, [angles]
        emd_ranking.txt
        plot_*.png           # loss distribution, recovered vs truth, residuals, EMD vs momentum/angle
        plot_example_events.png   # true vs best generated image for 6 random events
```

The summary files and plots say "EMD", but they hold the final value of whichever loss the run used. That is SW1 by default, unless you set `inference.loss.name=emd`.

For `pzboth`, the events are split into `events/ref/` and `events/pz0/`, and the summary keys carry `_ref` / `_pz0` suffixes.

`best_img.npy` is the generated image at the lowest-loss step (`argmin(dist_path)`; step 0 is the initial guess), not the last step's image. `summary.npz` `final_momentum` is the last step's momentum, `mom_path[-1]`. Runs made before 2026-11-13 call the same file `final_img.npy`, and the summary and comparison scripts read either name.

### Initial guess only

`inference.init_only=true` skips the optimizer. Each event's initial guess (from `inference.init`) is generated once, scored with the configured loss and saved as step 0, in the same file format as a full run. In the per-event files, `mom_path` and `dist_path` have one entry, and `best_img.npy` is the initial guess's image. In `summary.npz`, `final_momentum` is the initial guess and `n_steps` is 0. `run_study.py --plot_only` and `compare_options.py` treat it like any other run, so it can sit in a results folder next to the full runs as a baseline. The loss setting affects only the step-0 loss value, not the momenta. To compare that value with a run that used another loss, set the same `inference.loss`. It still needs a GPU, because the LDM generates the initial guess's image.

### SLURM

Example batch scripts are in [`studies/submit_scripts/`](studies/submit_scripts/). Scripts for studies that have already run are in [`studies/submit_scripts/archive/`](studies/submit_scripts/archive/). Each one changes into the repo root, sets a few variables, and calls `run_study.py`:

```bash
sbatch studies/submit_scripts/archive/submit_val128.sh
```

### Adding a study

1. Write a loader in [`studies/common/datasets.py`](studies/common/datasets.py) that returns a list of `Event(img, truth, n_tracks=..., ...)`.
2. Register it in `STUDIES` in [`studies/common/registry.py`](studies/common/registry.py). An entry gives a loader, a run-name prefix and, optionally, a custom summary function.
3. Add `configs/studies/<name>.yaml` with `study: <name>` and a `data:` section.

## Tests

```bash
python tests/test_config.py     # or: pytest tests/
```

These checks run on CPU:

- The YAML defaults match the dataclasses.
- Invalid overrides are rejected.
- Every study config resolves to an existing dataset.
- Every study loader returns events.

They load real data, so `configs/paths.yaml` has to point to your datasets.

## Repository layout

| Path | Contents |
| --- | --- |
| `protoninfer/optimize.py` | `infer()`, `run_inference()`, and the SGD core |
| `protoninfer/model.py` | `load_ldm()` and `DifferentiableLDMGenerator` (differentiable DDIM sampling) |
| `protoninfer/particles.py` | Per-particle constants: mass, momentum normalisation, pixel cut, init calibration |
| `protoninfer/losses.py` | SW1, EMD and the other image losses, plus `get_loss_fn()` and the per-loss `default_min_distance()` |
| `protoninfer/initial_guess.py` | Convex-hull direction guess, energy-based \|p\| estimate, random init |
| `protoninfer/plotting.py` | Per-event diagnostic plots |
| `protoninfer/config.py` | Config schema and YAML loading |
| `protoninfer/paths.py` | Reads `configs/paths.yaml` |
| `studies/` | Dataset-level studies and their results |
| `datasets/` | Dataset build scripts and the small datasets (kinked, angle pairs) |
| `pz_degeneracy/`, `rare_tail_events/`, `mcmc_inference/`, `loss_testing/`, `loss_surface_probes/`, `paper_plots/` | Standalone analyses |
| `archive/` | Superseded experiments |
| `latent-diffusion/`, `Proton64_Reco_Model/`, `Proton64_Analysis/` | Git submodules |

`run_inference.py` and `helper_inference.py` in the repo root are compatibility shims. They re-export from `protoninfer` so that older scripts using `from run_inference import ...` keep working. New code should import from `protoninfer`.
