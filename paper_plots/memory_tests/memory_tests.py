"""
Memory benchmarks for inference studies (studies/run_study.py), to size SLURM requests.

Each configuration runs the study code path (load LDM -> load events -> infer() per event ->
summary) in its own subprocess, so every peak is measured from a clean process. Inside it a
sampler thread records, every --interval seconds:
  host  - RSS split into anonymous (heap: tensors, numpy, Python) and file-backed (shared
          libraries, mmapped files). Slurm's --mem limit is enforced on the job's cgroup,
          so the peak RSS is what has to fit under it; file-backed pages can be reclaimed
          under pressure, anonymous ones cannot.
  gpu   - torch allocated / reserved bytes. The driver additionally holds the CUDA context,
          estimated once per run from cudaMemGetInfo.
The run is split into phases (import, cuda_init, load_ldm, load_data, per-event sgd and plots,
summary). Each phase records its exact host peak (VmHWM, reset between phases via
/proc/self/clear_refs) and GPU peak (torch.cuda.max_memory_*, reset between phases), so short
spikes between samples are not missed.

Configurations (CONFIGS below) vary what is most likely to move memory:
  plots       save_plots off, or everything except the animated GIF
  batch size  sampling.batch_size 8 / 16 / 64 (default 32)
  sampler     renoise off (full DDIM chain every step), 20 gradient DDIM steps, newton_pz, EMD loss
  study       2-track (angles), dual projection (dual_proj)
  code tweaks memory-mapped checkpoint load, malloc_trim after the LDM load and each event
              (not config options; patched in here to see whether they are worth adding)
  many events a longer run with plots on, to check that memory does not creep up per event

Early stopping is disabled by default so every event runs all n_iterations (the largest
img_path, so the worst case for plotting).

Usage (on a GPU node):
    python memory_tests.py                                   # all configurations
    python memory_tests.py --configs baseline no_plots batch_64 --n_events 2
Then plot with plot_memory_results.py.
"""

import os, sys, re, json, math, time, argparse, threading, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = '/n/home11/zimani/inference_loop'
RESULTS_DIR = os.path.join(HERE, 'results')

# name -> group (for the plot), label, study config, run-config overrides, code tweaks
CONFIGS = {
    # default.yaml = the val128_combined study settings (SW, step renoise 1.0->0.1, scaled DDIM)
    'baseline':     dict(group='Baseline', label='Default = val128_combined (plots on)', study='val'),
    'no_plots':     dict(group='Plots', label='save_plots=false', study='val',
                         overrides=['save_plots=false']),
    'no_gif':       dict(group='Plots', label='Plots without GIF', study='val',
                         tweaks=['skip_gif']),
    'batch_8':      dict(group='Batch size', label='batch_size=8', study='val',
                         overrides=['inference.sampling.batch_size=8']),
    'batch_16':     dict(group='Batch size', label='batch_size=16', study='val',
                         overrides=['inference.sampling.batch_size=16']),
    'batch_64':     dict(group='Batch size', label='batch_size=64', study='val',
                         overrides=['inference.sampling.batch_size=64']),
    'no_renoise':   dict(group='Sampler / loss', label='No renoise (10 DDIM every step)', study='val',
                         overrides=['inference.renoise.frac=0']),
    'ddim_20':      dict(group='Sampler / loss', label='20 gradient DDIM steps, no renoise', study='val',
                         overrides=['inference.renoise.frac=0',
                                    'inference.sampling.ddim_steps_gradient=20']),
    'newton_pz':    dict(group='Sampler / loss', label='newton_pz=true', study='val',
                         overrides=['inference.optimizer.newton_pz=true']),
    'emd':          dict(group='Sampler / loss', label='Sinkhorn EMD loss', study='val',
                         overrides=['inference.loss.name=emd']),
    'two_track':    dict(group='Study', label='2 tracks (angles)', study='angles'),
    'dual_proj':    dict(group='Study', label='Dual projection (xy + xz)', study='dual_proj'),
    'mmap_ckpt':    dict(group='Code tweak', label='Checkpoint loaded with mmap', study='val',
                         tweaks=['mmap_ckpt']),
    'malloc_trim':  dict(group='Code tweak', label='malloc_trim after load / events', study='val',
                         tweaks=['malloc_trim']),
    'many_events':  dict(group='Many events', label='Many events (leak check)', study='val',
                         many_events=True),
}


def parse_args():
    p = argparse.ArgumentParser(description='Host / GPU memory of inference studies per configuration')
    p.add_argument('--configs', nargs='+', default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument('--n_events', type=int, default=3, help='events per configuration')
    p.add_argument('--leak_events', type=int, default=15, help='events for many_events')
    p.add_argument('--n_iterations', type=int, default=None, help='override inference.n_iterations')
    p.add_argument('--allow_early_stop', action='store_true',
                   help='keep the per-loss early-stop threshold (default: run every iteration)')
    p.add_argument('--interval', type=float, default=0.1, help='sampling interval (s)')
    p.add_argument('--margin', type=float, default=1.25,
                   help='recommended --mem = ceil(margin x peak host RSS)')
    p.add_argument('--keep_outputs', action='store_true',
                   help='keep each configuration\'s study outputs under results/scratch/')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', type=str, default=None,
                   help='JSON path (default: results/memory_<timestamp>.json)')
    p.add_argument('--child', type=str, default=None, help=argparse.SUPPRESS)
    return p.parse_args()


# ── Sampling (runs in the child) ───────────────────────────────────────────────

MB = 1024 ** 2
_STATUS_RE = {k: re.compile(rf'^{k}:\s+(\d+) kB', re.M)
              for k in ('VmRSS', 'VmHWM', 'RssAnon', 'RssFile', 'RssShmem')}


def read_status():
    """Host memory of this process from /proc/self/status, in MB."""
    with open('/proc/self/status') as f:
        s = f.read()
    return {k: int(r.search(s).group(1)) / 1024 for k, r in _STATUS_RE.items()}


def reset_host_peak():
    """Reset VmHWM to the current RSS (Linux >= 4.0). Returns False if not permitted."""
    try:
        with open('/proc/self/clear_refs', 'w') as f:
            f.write('5')
        return True
    except OSError:
        return False


def _torch_cuda():
    """torch.cuda if torch is imported and CUDA is initialised, else None (never initialises it)."""
    torch = sys.modules.get('torch')
    try:   # torch may be half-imported while the main thread is still importing it
        if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return None
    except AttributeError:
        return None
    return torch.cuda


class MemorySampler(threading.Thread):
    """Samples host / GPU memory in the background and records per-phase peaks via mark()."""

    def __init__(self, interval):
        super().__init__(daemon=True)
        self.interval = interval
        self.t0 = time.perf_counter()
        self.samples = []
        self.phases = []
        self._phase = None
        self._done = threading.Event()
        self.can_reset_host_peak = reset_host_peak()

    def now(self):
        return time.perf_counter() - self.t0

    def sample(self):
        st = read_status()
        cuda = _torch_cuda()
        self.samples.append(dict(
            t=self.now(), rss=st['VmRSS'], anon=st['RssAnon'], file=st['RssFile'] + st['RssShmem'],
            gpu_alloc=cuda.memory_allocated() / MB if cuda else 0.0,
            gpu_reserved=cuda.memory_reserved() / MB if cuda else 0.0,
        ))

    def run(self):
        while not self._done.is_set():
            self.sample()
            self._done.wait(self.interval)

    def mark(self, name, kind=None, event=None):
        """End the current phase (recording its peaks) and start `name`; name=None just ends it."""
        self.sample()
        st = read_status()
        cuda = _torch_cuda()
        if self._phase is not None:
            p = self._phase
            p['t_end'] = self.now()
            p['host_peak'] = st['VmHWM']
            p['rss_end'] = st['VmRSS']
            p['anon_end'] = st['RssAnon']
            p['gpu_peak_alloc'] = cuda.max_memory_allocated() / MB if cuda else 0.0
            p['gpu_peak_reserved'] = cuda.max_memory_reserved() / MB if cuda else 0.0
            self.phases.append(p)
        if cuda:
            cuda.reset_peak_memory_stats()
        reset_host_peak()
        self._phase = None if name is None else dict(name=name, kind=kind or name, event=event,
                                                     t_start=self.now(), rss_start=read_status()['VmRSS'])

    def stop(self):
        self.mark(None)
        self._done.set()
        self.join()


# ── One configuration (child process) ──────────────────────────────────────────

def apply_tweaks(tweaks):
    """Patch in candidate code changes that are not config options. Returns a trim() or None."""
    import ctypes
    import torch
    import protoninfer.plotting

    trim = None
    if 'mmap_ckpt' in tweaks:
        # load_ldm calls torch.load(ckpt, map_location='cpu'); mmap leaves the tensors in the
        # page cache (reclaimable, file-backed) instead of copying them onto the heap
        orig_load = torch.load

        def load_mmap(*a, **k):
            k.setdefault('mmap', True)
            return orig_load(*a, **k)
        torch.load = load_mmap
    if 'skip_gif' in tweaks:
        # save_event_plots looks create_sgd_gif up in the plotting module's namespace
        protoninfer.plotting.create_sgd_gif = lambda *a, **k: None
    if 'malloc_trim' in tweaks:
        libc = ctypes.CDLL('libc.so.6')

        def trim():
            import gc
            gc.collect()
            libc.malloc_trim(0)
    return trim


def run_child(spec):
    sampler = MemorySampler(spec['interval'])
    sampler.start()
    sampler.mark('import')

    sys.path.insert(0, REPO)
    sys.path.insert(0, os.path.join(REPO, 'studies'))
    import numpy as np
    import torch
    from common import runner
    from common.config import load_run_config
    from common.registry import STUDIES
    import protoninfer.optimize as optimize
    from protoninfer import DifferentiableLDMGenerator, load_ldm

    trim = apply_tweaks(spec['tweaks'])

    cfg = load_run_config([spec['study']], spec['overrides'])
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    study = STUDIES[cfg.study]

    sampler.mark('cuda_init')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    context_mb, gpu_name, gpu_total_mb = None, None, None
    if device.type == 'cuda':
        torch.zeros(1, device=device)
        free, total = torch.cuda.mem_get_info()
        # Driver-side use right after init: CUDA context + the one tiny tensor's block
        context_mb = (total - free) / MB - torch.cuda.memory_reserved() / MB
        gpu_name, gpu_total_mb = torch.cuda.get_device_name(0), total / MB

    sampler.mark('load_ldm')
    generator = DifferentiableLDMGenerator(
        load_ldm(device), device=str(device),
        ddim_steps_standard=cfg.inference.sampling.ddim_steps_standard,
        ddim_steps_gradient=cfg.inference.sampling.ddim_steps_gradient,
    )
    if trim:
        trim()

    sampler.mark('load_data')
    subsets = study.load(cfg.data, cfg.n_events, cfg.event_offset)

    # Phase markers around each event's inference and its plots
    counter = {'event': 0}
    orig_infer, orig_plots = runner.infer, optimize.save_event_plots

    def infer_marked(*a, **k):
        i = counter['event']
        sampler.mark(f'event {i} sgd', kind='sgd', event=i)
        out = orig_infer(*a, **k)
        counter['event'] += 1
        if trim:
            trim()
        return out

    def plots_marked(*a, **k):
        sampler.mark(f'event {counter["event"]} plots', kind='plots', event=counter['event'])
        return orig_plots(*a, **k)

    runner.infer, optimize.save_event_plots = infer_marked, plots_marked

    run_root = os.path.join(spec['scratch_dir'], cfg.run_name)
    results = {}
    for name, events in subsets.items():
        events_dir = os.path.join(run_root, 'events', name) if name else os.path.join(run_root, 'events')
        results[name] = runner.run_events(events, cfg, generator, device, events_dir)

    sampler.mark('summary')
    summary_dir = os.path.join(run_root, 'summary')
    os.makedirs(summary_dir, exist_ok=True)
    study.summarize(results, runner.resolve_min_distance(cfg, subsets), summary_dir)
    sampler.stop()

    phases = sampler.phases
    out = dict(
        name=spec['name'], device=str(device), gpu_name=gpu_name, gpu_total_mb=gpu_total_mb,
        cuda_context_mb=context_mb, n_events=counter['event'],
        n_iterations=cfg.inference.n_iterations, batch_size=cfg.inference.sampling.batch_size,
        host_peak_exact=sampler.can_reset_host_peak,
        peak_host_mb=max(p['host_peak'] for p in phases),
        peak_anon_mb=max(s['anon'] for s in sampler.samples),
        peak_gpu_alloc_mb=max(p['gpu_peak_alloc'] for p in phases),
        peak_gpu_reserved_mb=max(p['gpu_peak_reserved'] for p in phases),
        phases=phases, samples=sampler.samples,
    )
    with open(spec['out_path'], 'w') as f:
        json.dump(out, f)


# ── Driver ─────────────────────────────────────────────────────────────────────

def build_spec(name, args, scratch_dir, out_path):
    c = CONFIGS[name]
    n_events = args.leak_events if c.get('many_events') else args.n_events
    overrides = [f'n_events={n_events}', f'seed={args.seed}', f'run_name={name}',
                 'keep_img_path=false', *c.get('overrides', [])]
    if args.n_iterations is not None:
        overrides.append(f'inference.n_iterations={args.n_iterations}')
    if not args.allow_early_stop:
        overrides.append('inference.min_distance=0.0')
    return dict(name=name, study=c['study'], overrides=overrides, tweaks=c.get('tweaks', []),
                interval=args.interval, scratch_dir=scratch_dir, out_path=out_path)


def fmt_gb(mb):
    return f'{mb / 1024:6.2f}'


def main():
    args = parse_args()
    if args.child:
        run_child(json.loads(args.child))
        return

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    scratch_dir = os.path.join(RESULTS_DIR, 'scratch', stamp)
    output_path = args.output or os.path.join(RESULTS_DIR, f'memory_{stamp}.json')

    runs = []
    for name in args.configs:
        part = os.path.join(scratch_dir, f'{name}.json')
        os.makedirs(scratch_dir, exist_ok=True)
        spec = build_spec(name, args, scratch_dir, part)
        print(f"\n{'=' * 80}\n[{name}] {CONFIGS[name]['label']}\n  study={spec['study']}  "
              f"overrides={' '.join(spec['overrides'])}  tweaks={spec['tweaks']}\n{'=' * 80}", flush=True)
        t0 = time.time()
        proc = subprocess.run([sys.executable, '-u', os.path.abspath(__file__), '--child', json.dumps(spec)])
        wall = time.time() - t0
        meta = dict(name=name, **{k: CONFIGS[name][k] for k in ('group', 'label', 'study')},
                    overrides=spec['overrides'], tweaks=spec['tweaks'], wall_s=wall,
                    returncode=proc.returncode)
        if proc.returncode == 0 and os.path.exists(part):
            with open(part) as f:
                r = json.load(f)
            r.update(meta)
            r['recommended_mem_gb'] = math.ceil(args.margin * r['peak_host_mb'] / 1024)
            print(f"[{name}] peak host RSS {fmt_gb(r['peak_host_mb'])} GB (anon {fmt_gb(r['peak_anon_mb'])}), "
                  f"peak GPU reserved {fmt_gb(r['peak_gpu_reserved_mb'])} GB, {wall:.0f} s", flush=True)
        else:
            r = dict(meta, error=f'child exited with code {proc.returncode}')
            print(f'[{name}] FAILED (exit code {proc.returncode})', flush=True)
        runs.append(r)

        # Save after every configuration so a timeout still leaves results
        with open(output_path, 'w') as f:
            json.dump(dict(settings={k: v for k, v in vars(args).items() if k not in ('child', 'output')},
                           hostname=os.uname().nodename, runs=runs), f)

    # ── Report ─────────────────────────────────────────────────────────────────
    w = 40
    print('\n' + '=' * (w + 78))
    print(f"{'Configuration':<{w}} {'host GB':>8} {'anon GB':>8} {'GPU alloc':>10} {'GPU resv':>9} "
          f"{'+ctx GB':>8} {'--mem':>6} {'time':>7}")
    print('=' * (w + 78))
    for r in runs:
        if 'error' in r:
            print(f"{r['label']:<{w}} {r['error']}")
            continue
        ctx = r['cuda_context_mb'] or 0.0
        print(f"{r['label']:<{w}} {fmt_gb(r['peak_host_mb']):>8} {fmt_gb(r['peak_anon_mb']):>8} "
              f"{fmt_gb(r['peak_gpu_alloc_mb']):>10} {fmt_gb(r['peak_gpu_reserved_mb']):>9} "
              f"{fmt_gb(r['peak_gpu_reserved_mb'] + ctx):>8} {r['recommended_mem_gb']:>5}G "
              f"{r['wall_s']:6.0f}s")
    print(f"(host = peak RSS of the inference process; --mem = ceil({args.margin:g} x host); "
          f"+ctx = GPU reserved + CUDA context, i.e. what nvidia-smi shows)")

    ok = [r for r in runs if 'error' not in r]
    if ok:
        worst = max(ok, key=lambda r: r['peak_host_mb'])
        print(f"\nLargest host peak: {worst['label']} at {worst['peak_host_mb'] / 1024:.2f} GB "
              f"-> #SBATCH --mem={worst['recommended_mem_gb']}G covers every configuration tested.")
    print(f'\nResults saved to: {output_path}')

    if not args.keep_outputs:
        import shutil
        for r in runs:
            shutil.rmtree(os.path.join(scratch_dir, r['name']), ignore_errors=True)


if __name__ == '__main__':
    main()
