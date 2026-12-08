# Renoising: method summary and related work

Notes for the paper's method and related-work sections. Compiled 2026-10-15.

## Method

Code: `protoninfer/optimize.py` (`_run_sgd_core`, `_renoise_fraction`) and `protoninfer/model.py` (`DifferentiableLDMGenerator._generate_with_gradients`). Config: the `renoise` group in `configs/inference/default.yaml`.

### Baseline (no renoising)

Each gradient step runs DDIM from pure noise at `t = T_max`. It takes `ddim_steps_gradient` steps conditioned on the current `(px, py, pz)`, decodes the latent, and computes the image loss (Sinkhorn EMD by default) against the target. The loss is then backpropagated through the sampler to the momenta.

### With renoising (`renoise.frac > 0`)

Each step starts from the image produced by the previous step instead of from pure noise:

1. **Clean latent.** After each step, the generated image is VAE-encoded under `no_grad` and stored as `z_clean`. With `avg_grad`, this is the lowest-loss sample in the batch.
2. **Partial forward noising.** On the next step, each batch sample gets independent noise added to `z_clean`, up to `t_renoise = frac · T_max`:

   `z = sqrt(ᾱ_t) · z_clean + sqrt(1 − ᾱ_t) · ε`

3. **Conditional denoising.** DDIM runs from `t_renoise` down to 0, conditioned on the updated momenta. Gradients reach the momenta only through this shortened chain. `z_clean` is detached and treated as a constant.
4. **Schedule.** `t_renoise` can be held fixed (`constant`/`fixed`). It can also decay from `frac` to `renoise.min` in three ways:
   - `lr`: maps the current learning rate linearly onto the renoise range.
   - `linear`
   - `cosine`

   Early steps use a lot of noise, which gives the new momentum room to reshape the track. Later steps use little noise, so the image stays close to the previous one and the gradient has lower variance.
5. **Oracle diagnostics.** Both of these use the answer, so they are diagnostics only:
   - `truth_init` seeds `z_clean` from the target image on the first step only.
   - `truth_every_step` always renoises from the target latent and never updates `z_clean`.

### Interpretation

The previous iterate acts as a prior on the sample, and the noise level `t_renoise` sets how much each momentum update can change the generated image. This lowers the variance of the loss from sample to sample. The cost is some bias: the gradient is computed relative to an image that the previous momenta produced.

### Caveats to state or check

- **Multi-track events.** `z_clean` is encoded from the summed multi-track image, and that same latent seeds every track's generator. At high noise this is likely harmless. At low `t_renoise`, each track's generator may be pulled toward reproducing all the tracks. Check this before reporting multi-track results that use renoising.
- **Stop-gradient on the warm start.** Because `z_clean` is detached, the gradient ignores how earlier momenta shaped the starting latent. This is a deliberate approximation and should be stated.
- **Off-distribution latents.** A VAE re-encoding of a generated image, noised to `t_renoise`, may not match the noise statistics the denoiser was trained on. FIRE (below) addresses the analogous problem.

## Related work

From a short web search on 2026-10-15. I did not find a published method that combines all three of these elements:

- gradient descent on physical conditioning parameters,
- backpropagation through a differentiable diffusion sampler,
- an SDEdit-style warm start from the previous iterate.

Each element has close precedents.

| Work | Relation to this method |
|---|---|
| **SDEdit** — Meng et al., 2021, [arXiv:2108.01073](https://arxiv.org/pdf/2108.01073) | The same noising mechanism: noise an existing image to an intermediate `t`, then denoise. The starting timestep trades faithfulness to the input against realism, as `renoise.frac` does here. Not used inside an optimization loop. |
| **TiNO-Edit** — [arXiv:2404.11120](https://arxiv.org/html/2404.11120v1) | Optimizes the SDEdit timestep and noise for image editing. Related to treating `t_renoise` as something to tune or schedule. |
| **Spin: Sparse Scheduled Diffusion Guidance** — [arXiv:2603.07860](https://arxiv.org/html/2603.07860) | Iterative warm-start posterior sampling that targets an intermediate time-marginal instead of pure noise, with corrections at scheduled timesteps. Conceptually the closest match to the renoise schedule. |
| **FIRE: Fast Iterative REnoising** — [arXiv:2501.17468](https://arxiv.org/abs/2501.17468) | Repeatedly re-estimates and renoises inside an inverse-problem solver, using colored noise so the denoiser always sees white noise. Relevant to the off-distribution caveat above. |
| **D-Flow** (summarized in [arXiv:2610.13812](https://arxiv.org/html/2610.13812)) | Backpropagates a data-fidelity loss through the whole deterministic sampler to optimize the *seed noise*. This method optimizes the *conditioning* (physical parameters) instead. |
| **Solving Inverse Problems via Diffusion Optimal Control** — Li et al., NeurIPS 2024, [arXiv:2412.16748](https://arxiv.org/html/2412.16748) | Frames diffusion-based inversion as optimal control through the sampler trajectory. A methodological neighbor for backpropagating through the sampler. |
| **Differentiable surrogate for detector simulation and design with diffusion models** — 2026, [arXiv:2601.07859](https://arxiv.org/pdf/2601.07859), [MLST](https://iopscience.iop.org/article/10.1088/2632-2153/ae5c56) | A DDIM calorimeter-shower surrogate, differentiable from the output back to the conditioning variables, used for gradient-based detector design. The nearest HEP analog of the differentiable LDM here. It is used for design rather than per-event reconstruction and does not use renoising. |
| **Inverting DDIM generation** — Zeng et al., WACV 2025, [arXiv:2606.03111](https://arxiv.org/html/2606.03111v1) | Recovers DDIM latents from images by gradient descent. Background for inverting diffusion models. |
| **Score Distillation Sampling (DreamFusion)** — Poole et al., 2022, arXiv:2209.14988 | Noises the current output to a random `t` and uses the denoiser to produce a gradient on upstream parameters. Similar in spirit, but SDS deliberately avoids backpropagating through the sampler, which this method does. *(Cited from memory; not found in the search, so verify the reference.)* |

## Suggested framing

- **Name.** Describe the method as *SDEdit-style warm-started differentiable sampling for conditioning inversion*.
- **Main contrast.** Set it against D-Flow and DOC: those optimize the noise or the trajectory, while this optimizes physical conditioning parameters.
- **Renoising schedules.** Cite Spin and FIRE as related work.
- **Learning-rate-coupled schedule.** The `lr` option ties the renoise level to the learning-rate schedule. No equivalent turned up in the search, so it may be a novel element.
- **Before claiming novelty.** The search behind these notes was limited to a handful of queries, so do a more thorough literature check first.
