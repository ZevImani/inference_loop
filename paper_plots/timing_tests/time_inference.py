"""
Timing benchmarks for gradient-guided inference steps (protoninfer._run_sgd_core).

Each step is split into the stages the real loop runs, with a CUDA sync between them:
  generate  - batched LDM sampling with gradients (DDIM chain + VAE decode)
  loss      - per-sample loss on the batch, as the loop computes it (forward only)
  backward  - backward through loss -> decoder -> DDIM chain -> conditioning
  encode    - VAE encode of the best sample into z_clean (renoise only)
  update    - best-sample bookkeeping, per-track grad clip, optimizer + LR scheduler step

Sections:
  presets  - full n_iterations runs of the study configurations (configs/inference/default.yaml
             + the overrides used in studies/submit_scripts), including the dynamic renoise
             schedules (step, lr). The renoise fraction and DDIM step count are recomputed every
             iteration with the loop's own schedule code, so dynamic schedules are timed as they
             actually evolve. Early stopping is disabled; the iteration where it would have
             fired is recorded.
  sweep    - constant renoise with scale_steps at several fractions (renoise DDIM steps sweep),
             short warm-up + repeat timing, for both losses
  loss     - loss forward+backward on a fixed batch: per-sample loop vs a batched SW call
  one-time - LDM load, initial no-grad 50-step generation per event

Usage (on a GPU node):
    python time_inference.py                                  # all presets, events 0 1 2
    python time_inference.py --presets default combined --events 0 --skip_sweep
Then plot with plot_timing_results.py.
"""

import os, sys, time, json, argparse
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, '/n/home11/zimani/inference_loop')

from protoninfer.config import load_inference_config
from protoninfer.model import DifferentiableLDMGenerator, load_ldm
from protoninfer.losses import get_loss_fn
from protoninfer.optimize import (_encode_latent, _initial_guess, _momentum_step,
                                  _renoise_ddim_steps, _renoise_fraction)
from protoninfer.paths import REPO_ROOT, load_paths, resolve_path

SCALE = 500.0
STAGES = ("generate", "loss", "backward", "encode", "update")
LOSS_LABELS = {"emd": "Sinkhorn EMD", "sw": "Sliced Wasserstein"}
DEFAULT_YAML = os.path.join(REPO_ROOT, "configs", "inference", "default.yaml")

# Study configurations (studies/submit_scripts/archive/submit_options.sh, submit_combined.sh,
# submit_kinked64_renoise.sh),
# as overrides on configs/inference/default.yaml
PRESETS = {
    "default":              [],
    "sw":                   ["loss.name=sw", "min_distance=0.20"],
    "renoise_const":        ["renoise.frac=0.4", "renoise.schedule=constant"],
    "renoise_const_scaled": ["renoise.frac=0.4", "renoise.schedule=constant",
                             "renoise.scale_steps=true", "renoise.min_steps=2"],
    "renoise_step":         ["renoise.frac=0.4", "renoise.schedule=step", "renoise.min=0.1",
                             "renoise.step_ref=50"],
    "renoise_lr":           ["renoise.frac=0.4", "renoise.schedule=lr", "renoise.min=0.1"],
    "renoise_step_scaled":  ["renoise.frac=1.0", "renoise.schedule=step", "renoise.min=0.1",
                             "renoise.step_ref=50", "renoise.scale_steps=true", "renoise.min_steps=2"],
    "combined":             ["loss.name=sw", "min_distance=0.20",
                             "renoise.frac=1.0", "renoise.schedule=step", "renoise.min=0.1",
                             "renoise.step_ref=50", "renoise.scale_steps=true", "renoise.min_steps=2"],
}

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Timing helpers ─────────────────────────────────────────────────────────────

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class StageTimer:
    """Accumulates synced wall-clock time per stage name."""

    def __init__(self):
        self.t = {}

    def __call__(self, name):
        timer = self

        class _Ctx:
            def __enter__(self):
                sync()
                self.t0 = time.perf_counter()

            def __exit__(self, *exc):
                sync()
                timer.t[name] = timer.t.get(name, 0.0) + time.perf_counter() - self.t0

        return _Ctx()


def summarize(vals) -> dict:
    vals = np.asarray(vals, dtype=float)
    if vals.size == 0:
        return {}
    return {"n": int(vals.size), "mean": float(vals.mean()), "std": float(vals.std()),
            "min": float(vals.min()), "max": float(vals.max())}


# ── One inference step (mirrors the avg_grad branch of _run_sgd_core, 1 track) ─

def make_state(init_mom, lr, lr_min, n_iterations, device):
    params = [torch.tensor(v / SCALE, dtype=torch.float32, requires_grad=True, device=device)
              for v in init_mom]
    opt = torch.optim.AdamW(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iterations, eta_min=lr_min)
    return params, opt, sched


def current_mom(params):
    return tuple(p.item() * SCALE for p in params)


def inference_step(generator, params, opt, sched, target, loss_fn, batch_size,
                   z_clean, t_renoise, renoise_steps, device, gradient_clip=1.0):
    """One SGD step. Returns (stage times, total time, best loss, new z_clean)."""
    st = StageTimer()
    sync()
    t0 = time.perf_counter()

    opt.zero_grad()
    with st("generate"):
        batch = generator(params[0] * SCALE, params[1] * SCALE, params[2] * SCALE,
                          batch_size=batch_size, z_clean=z_clean, t_renoise=t_renoise,
                          renoise_steps=renoise_steps)
    with st("loss"):
        losses = torch.stack([loss_fn(batch[i], target) for i in range(batch_size)])
    with st("backward"):
        losses.mean().backward()
    with st("update"):
        best_idx = losses.detach().argmin().item()
        combined = batch[best_idx].detach().cpu()
        best_loss = losses[best_idx].item()
    if t_renoise is not None:
        with st("encode"):
            z_clean = _encode_latent(generator, combined, device)
    with st("update"):
        grad_norm = torch.sqrt(sum(p.grad.norm() ** 2 for p in params)).item()
        if grad_norm > gradient_clip:
            for p in params:
                p.grad.mul_(gradient_clip / grad_norm)
        opt.step()
        sched.step()

    sync()
    total = time.perf_counter() - t0
    st.t.setdefault("encode", 0.0)
    return st.t, total, best_loss, z_clean


# ── Presets: full runs with the real (possibly dynamic) renoise schedule ───────

def preset_label(cfg):
    loss = "SW" if cfg.loss.name in ("sw", "sliced_w", "swd") else cfg.loss.name.upper()
    r = cfg.renoise
    if not r.frac:
        ren = "no renoise"
    elif r.schedule in ("constant", "fixed"):
        ren = f"renoise {r.frac:g}"
    else:
        ren = f"{r.schedule} renoise {r.frac:g}→{r.min:g}"
    return f"{loss}, {ren}" + (", scaled DDIM" if r.frac and r.scale_steps else "")


def run_preset(generator, target, init_mom, cfg, n_iterations, device):
    """One full run; returns per-iteration records."""
    o, r = cfg.optimizer, cfg.renoise
    if o.newton_pz or o.reparam_pmag or o.fix_pz or not cfg.sampling.avg_grad:
        raise NotImplementedError("timing covers the avg_grad, direct (px, py, pz) path only")
    if r.truth_init or r.truth_every_step:
        raise NotImplementedError("truth renoise is not timed")

    loss_fn = cfg.loss_fn()
    generator.ddim_steps_gradient = cfg.sampling.ddim_steps_gradient
    t_max = generator.model.num_timesteps - 1
    params, opt, sched = make_state(init_mom, o.lr, o.lr_min, n_iterations, device)

    z_clean = None
    mom_before = None
    records = []
    for it in range(n_iterations):
        for g in opt.param_groups:
            g["lr"] = max(g["lr"], o.lr_min)
        lr = opt.param_groups[0]["lr"]
        step = _momentum_step(mom_before, current_mom(params)) if it > 0 else None

        t_renoise, renoise_steps = None, None
        if r.frac:
            frac = _renoise_fraction(r.frac, r.min, r.schedule, it, n_iterations,
                                     lr, o.lr, o.lr_min, step, r.step_ref)
            t_renoise = max(1, int(frac * t_max))
            if r.scale_steps:
                renoise_steps = _renoise_ddim_steps(t_renoise, t_max, generator.ddim_steps_gradient,
                                                    r.min_steps)
        # The generator only renoises once z_clean exists (step 0 runs the full chain)
        renoised = t_renoise is not None and z_clean is not None
        ddim = (renoise_steps or generator.ddim_steps_gradient) if renoised else generator.ddim_steps_gradient

        mom_before = current_mom(params)
        st, total, loss, z_clean = inference_step(
            generator, params, opt, sched, target, loss_fn, cfg.sampling.batch_size,
            z_clean=z_clean, t_renoise=t_renoise, renoise_steps=renoise_steps,
            device=device, gradient_clip=o.gradient_clip)
        records.append(dict(iter=it, total=total, stages=st, loss=loss, lr=lr,
                            t_renoise=t_renoise if renoised else None, ddim_steps=ddim,
                            step_mev=step))
    return records


def bench_presets(generator, events, preset_names, n_iterations_override, device, warmup):
    print("\n=== Presets: full runs (study configurations) ===")
    out = []
    for name in preset_names:
        cfg = load_inference_config(DEFAULT_YAML, overrides=PRESETS[name])
        n_iter = n_iterations_override or cfg.n_iterations
        label = preset_label(cfg)
        print(f"\n--- {name}: {label}  ({n_iter} iterations × {len(events)} events)")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        # Warm up this loss / step-count combination before timing
        if warmup:
            run_preset(generator, events[0]["target"], events[0]["init"], cfg, warmup, device)

        runs = []
        for ev in events:
            recs = run_preset(generator, ev["target"], ev["init"], cfg, n_iter, device)
            totals = np.array([x["total"] for x in recs])
            below = [x["iter"] for x in recs if x["loss"] < cfg.resolved_min_distance()]
            # infer() stops after the first iteration whose best-so-far loss is below min_distance
            stop_iter = (below[0] + 1) if below else n_iter
            runs.append(dict(event=ev["index"], records=recs, run_s=float(totals.sum()),
                             early_stop_iter=stop_iter,
                             early_stop_s=float(totals[:stop_iter].sum()),
                             final_loss=recs[-1]["loss"]))
            ddims = [x["ddim_steps"] for x in recs]
            print(f"  event {ev['index']}: {totals.mean()*1e3:.0f} ms/step, run {totals.sum():.1f} s "
                  f"(early stop @ {stop_iter}: {totals[:stop_iter].sum():.1f} s), "
                  f"DDIM steps {min(ddims)}–{max(ddims)}, final loss {recs[-1]['loss']:.3f}")

        all_recs = [x for run in runs for x in run["records"]]
        peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
        out.append(dict(
            name=name, label=label, overrides=PRESETS[name], n_iterations=n_iter,
            min_distance=cfg.resolved_min_distance(),
            per_step=dict(total=summarize([x["total"] for x in all_recs]),
                          stages={s: summarize([x["stages"][s] for x in all_recs]) for s in STAGES},
                          ddim_steps=summarize([x["ddim_steps"] for x in all_recs])),
            per_run=dict(run_s=summarize([r_["run_s"] for r_ in runs]),
                         early_stop_s=summarize([r_["early_stop_s"] for r_ in runs]),
                         early_stop_iter=summarize([r_["early_stop_iter"] for r_ in runs])),
            runs=runs, peak_mem_gb=peak))
    return out


# ── Sweep: constant renoise, scaled DDIM steps ────────────────────────────────

def build_sweep(losses, renoise_fracs, full_chain_frac, ddim_steps, t_max):
    configs = []
    for loss in losses:
        configs.append(dict(loss=loss, renoise_frac=0.0, scale_steps=False))
        configs.append(dict(loss=loss, renoise_frac=full_chain_frac, scale_steps=False))
        for f in renoise_fracs:
            configs.append(dict(loss=loss, renoise_frac=f, scale_steps=True))

    for c in configs:
        if c["renoise_frac"] > 0:
            c["t_renoise"] = max(1, int(c["renoise_frac"] * t_max))
            c["renoise_steps"] = (_renoise_ddim_steps(c["t_renoise"], t_max, ddim_steps, 2)
                                  if c["scale_steps"] else None)
            c["ddim_steps"] = c["renoise_steps"] or ddim_steps
            how = "scaled" if c["scale_steps"] else "full chain"
            c["label"] = f"Renoise {c['renoise_frac']:.1f} · {c['ddim_steps']} DDIM ({how})"
        else:
            c["t_renoise"] = None
            c["renoise_steps"] = None
            c["ddim_steps"] = ddim_steps
            c["label"] = f"No renoise · {ddim_steps} DDIM"
        c["name"] = (f"{c['loss']}_renoise{c['renoise_frac']:.2f}"
                     f"{'_scaled' if c['scale_steps'] else ''}_{c['ddim_steps']}ddim")
    return configs


def bench_sweep(generator, target, init_mom, configs, args, device):
    print("\n=== Sweep: constant renoise × scaled DDIM steps ===")
    generator.ddim_steps_gradient = args.ddim_steps
    results = []
    for c in configs:
        loss_fn = get_loss_fn(c["loss"])
        params, opt, sched = make_state(init_mom, args.lr, 1e-3, args.warmup + args.n_repeats, device)

        # Step 0 has no z_clean, so the generator runs the full chain from pure noise;
        # warm-up steps seed z_clean so the timed steps are steady-state.
        z_clean = None
        stage_vals, totals = defaultdict(list), []
        for i in range(args.warmup + args.n_repeats):
            st, total, _, z_clean = inference_step(
                generator, params, opt, sched, target, loss_fn, args.batch_size,
                z_clean=z_clean, t_renoise=c["t_renoise"], renoise_steps=c["renoise_steps"],
                device=device)
            if i < args.warmup:
                continue
            totals.append(total)
            for s in STAGES:
                stage_vals[s].append(st[s])

        r = dict(c, total=summarize(totals), stages={s: summarize(stage_vals[s]) for s in STAGES})
        results.append(r)
        parts = "  ".join(f"{s}={r['stages'][s]['mean']*1e3:.0f}" for s in STAGES)
        print(f"  [{LOSS_LABELS.get(c['loss'], c['loss']):<18}] {c['label']:<38} "
              f"total={r['total']['mean']*1e3:7.0f} ± {r['total']['std']*1e3:4.0f} ms   ({parts} ms)")
    return results


# ── Loss-only and one-time costs ───────────────────────────────────────────────

def bench_loss_only(target, batch_size, n_repeats):
    """Loss forward+backward on a fixed batch: per-sample loop (as the loop does) vs batched SW."""
    print("\n=== Loss only (forward + backward on a fixed batch) ===")
    imgs = target.unsqueeze(0).repeat(batch_size, 1, 1)
    imgs = (imgs.roll(3, dims=-1) + 0.01 * torch.rand_like(imgs)).contiguous()
    variants = {
        "emd_loop":   lambda g: torch.stack([get_loss_fn("emd")(g[i], target) for i in range(batch_size)]),
        "sw_loop":    lambda g: torch.stack([get_loss_fn("sw")(g[i], target) for i in range(batch_size)]),
        "sw_batched": lambda g: get_loss_fn("sw")(g, target),
    }
    out = {}
    for name, fn in variants.items():
        vals = []
        for i in range(n_repeats + 1):
            g = imgs.clone().requires_grad_(True)
            sync(); t0 = time.perf_counter()
            fn(g).mean().backward()
            sync()
            if i > 0:
                vals.append(time.perf_counter() - t0)
        out[name] = summarize(vals)
        print(f"  [{name:<11}] {out[name]['mean']*1e3:8.1f} ± {out[name]['std']*1e3:.1f} ms  (bs={batch_size})")
    return out


def bench_initial_generation(generator, init_mom, n_repeats):
    """Per-event overhead: the loop's no-grad starting image (ddim_steps_standard)."""
    print(f"\n=== Initial no-grad generation ({generator.ddim_steps_standard} DDIM) ===")
    generator(*init_mom)  # warm-up
    vals = []
    for _ in range(n_repeats):
        sync(); t0 = time.perf_counter()
        generator(*init_mom)
        sync()
        vals.append(time.perf_counter() - t0)
    s = summarize(vals)
    print(f"  {s['mean']*1e3:.1f} ± {s['std']*1e3:.1f} ms")
    return s


# ── Main ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Timing breakdown of inference steps")
    p.add_argument("--presets", nargs="+", default=list(PRESETS), choices=list(PRESETS),
                   help="study configurations to time as full runs")
    p.add_argument("--events", type=int, nargs="+", default=[0, 1, 2],
                   help="event indices in val batch_0 (each preset runs on every event)")
    p.add_argument("--n_iterations", type=int, default=None,
                   help="override the config's n_iterations for the preset runs")
    p.add_argument("--skip_sweep", action="store_true", help="skip the scaled-DDIM-steps sweep")
    p.add_argument("--n_repeats", type=int, default=5, help="sweep / microbenchmark repeats")
    p.add_argument("--warmup", type=int, default=2, help="untimed steps per config")
    p.add_argument("--batch_size", type=int, default=32, help="sweep batch size")
    p.add_argument("--ddim_steps", type=int, default=10, help="sweep ddim_steps_gradient")
    p.add_argument("--lr", type=float, default=0.1, help="sweep learning rate")
    p.add_argument("--losses", nargs="+", default=["emd", "sw"], help="sweep losses")
    p.add_argument("--renoise_fracs", type=float, nargs="+", default=[0.8, 0.5, 0.3, 0.1],
                   help="sweep: renoise fractions run with scale_steps=True")
    p.add_argument("--full_chain_frac", type=float, default=0.5,
                   help="sweep: renoise fraction run with scale_steps=False (full DDIM chain)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=str, default=None,
                   help="JSON path (default: results/timings_<timestamp>.json)")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print(f"Device: {device}" + (f"  ({gpu_name})" if gpu_name else ""))

    sync(); t0 = time.perf_counter()
    ldm = load_ldm(device)
    sync(); load_ldm_s = time.perf_counter() - t0
    print(f"  [load_ldm] {load_ldm_s:.1f} s")

    default_cfg = load_inference_config(DEFAULT_YAML)
    generator = DifferentiableLDMGenerator(ldm, device=str(device),
                                           ddim_steps_standard=default_cfg.sampling.ddim_steps_standard,
                                           ddim_steps_gradient=default_cfg.sampling.ddim_steps_gradient)
    t_max = ldm.num_timesteps - 1

    # Events with the same initial guess infer() would use (hull on the default init config)
    val_dir = resolve_path(load_paths().datasets.val)
    imgs = np.load(os.path.join(val_dir, "batch_0.npy"), mmap_mode="r")
    moms = np.load(os.path.join(val_dir, "batch_mom_0.npy"), mmap_mode="r")
    events = []
    for idx in args.events:
        img = np.array(imgs[idx])
        init = _initial_guess(img, default_cfg.init, 1, None, verbose=False,
                              true_momentum=np.array(moms[idx]))[0]
        events.append(dict(index=idx, init=init,
                           target=torch.tensor(img, dtype=torch.float32, device=device)))
        print(f"Event {idx}: truth={np.round(np.array(moms[idx]), 1)}  init={np.round(init, 1)}")

    init_gen = bench_initial_generation(generator, events[0]["init"], args.n_repeats)
    loss_only = bench_loss_only(events[0]["target"], args.batch_size, args.n_repeats)
    presets = bench_presets(generator, events, args.presets, args.n_iterations, device, args.warmup)
    sweep = []
    if not args.skip_sweep:
        sweep = bench_sweep(generator, events[0]["target"], events[0]["init"],
                            build_sweep(args.losses, args.renoise_fracs, args.full_chain_frac,
                                        args.ddim_steps, t_max),
                            args, device)

    # ── Report ─────────────────────────────────────────────────────────────────
    w = 52
    print("\n" + "=" * (w + 92))
    print(f"{'Preset':<{w}} {'ms/step':>8} " + " ".join(f"{s:>9}" for s in STAGES)
          + f" {'DDIM':>5} {'run s':>7} {'stop s':>7} {'mem GB':>7}")
    print("=" * (w + 92))
    for r in presets:
        ps, pr = r["per_step"], r["per_run"]
        print(f"{r['name'] + ' (' + r['label'] + ')':<{w}} {ps['total']['mean']*1e3:8.0f} "
              + " ".join(f"{ps['stages'][s]['mean']*1e3:9.0f}" for s in STAGES)
              + f" {ps['ddim_steps']['mean']:5.1f} {pr['run_s']['mean']:7.1f} {pr['early_stop_s']['mean']:7.1f}"
              + (f" {r['peak_mem_gb']:7.1f}" if r['peak_mem_gb'] is not None else ""))
    print("(stage times in ms per step, mean over all iterations and events; run s = full "
          "n_iterations run, stop s = up to where early stopping would fire)")

    output_path = args.output or os.path.join(
        RESULTS_DIR, f"timings_{time.strftime('%Y%m%d_%H%M%S')}.json")
    results = {
        "device": str(device),
        "gpu_name": gpu_name,
        "settings": {k: v for k, v in vars(args).items() if k != "output"},
        "batch_size_default": default_cfg.sampling.batch_size,
        "t_max": t_max,
        "stages": list(STAGES),
        "one_time": {"load_ldm_s": load_ldm_s, "init_generation": init_gen},
        "loss_only": loss_only,
        "presets": presets,
        "sweep": sweep,
    }
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
