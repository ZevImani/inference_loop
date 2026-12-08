"""
Shared loader for the renoising comparison plots (plot_renoise_dataset.py, plot_renoise_across.py).

Collects every finished run of one dataset across its results roots
    <prefix>_renoise_window[_msN]/   step schedule (start > end), constant (start == end), norenoise
    <prefix>_renoise_lr[_msN]/       lr schedule (start > end); constant + norenoise are links
    <prefix>_min_steps/              links only (submit_min_steps512.sh views)
and files each one under (schedule, start, end, min_steps) read from its config.yaml. Links are
followed and de-duplicated by real path, so a run that several roots link to counts once, under the
min_steps it was actually run with (renoise_sweep_lib.sh files it under its canonical min_steps).
Roots of a subset study, <prefix>_subN_* (e.g. kinked512_sub256_renoise_window from
submit_kinked256_renoise_targeted.sh: the first N events of the same files), belong to <prefix>.
When a dataset's runs cover different numbers of events, every run is cut to the first n events they
all share, so all configs are compared on the same events (the loaders take events in file order).

Only the current-config sweeps are read (sw loss, min_distance 0.14, scaled DDIM steps, KE bounds).
The older kinked64_renoise / dual_kinked64_renoise / val128_sweep runs used the EMD loss with
min_distance 0.05 and unscaled DDIM steps, and kinked64/val128_renoise_window had no KE bounds, so
they are not mixed in.

Every run of a dataset uses the same events in the same order (seed 0), so runs are compared per
event (paired), which removes the event-to-event spread from the differences. paired() checks that
the truth momenta match before pairing.
"""
import glob
import os
import re

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.normpath(os.path.join(HERE, '..', '..', 'results'))

# prefix -> label, current-config datasets. dual is read from the runs' config.yaml (study dual_proj /
# dual_kinked). LEGACY roots also match the naming but ran without the KE bounds; they are only loaded
# when named explicitly.
DATASETS = {
    'val512':         'val (512, xy)',
    'kinked512':      'kinked (512, xy)',
    'dual_val256':    'dual val (256, xy+xz)',
    'dual_kinked512': 'dual kinked (512, xy+xz)',
}
LEGACY = {
    'val128':   'val (128, xy, no KE bounds)',
    'kinked64': 'kinked (64, xy, no KE bounds)',
}
DUAL_STUDIES = ('dual_proj', 'dual_kinked')

SUBSET_RE = re.compile(r'^(?P<parent>.+)_sub\d+$')
ROOT_RE = re.compile(r'^(?P<prefix>.+)_(?:renoise_window|renoise_lr|min_steps)(?:_ms\d+)?$')
TAG_RE = re.compile(r'^s(\d\d)_e(\d\d)(?:_ms\d\d)?$')

# Color follows the schedule family (reference categorical palette, slots 1-3, same as
# study_scripts/plot_min_steps.py); markers differ too, so identity is not color alone.
FAMILY_STYLE = {
    'constant': ('#2a78d6', 'o'),
    'step':     ('#eb6834', 's'),
    'lr':       ('#1baf7a', '^'),
}
REF_COLOR = '#6b6b66'
SURFACE = 'white'

# key -> (per-event array from a run, short label, axis label)
METRICS = {
    'dpxy':    (lambda r: np.linalg.norm(r['resid'][:, :2], axis=1), '|Δp_xy|', '|p_xy,reco − p_xy,true| (MeV)'),
    'dp':      (lambda r: np.linalg.norm(r['resid'], axis=1),        '|Δp|',    '|p_reco − p_true| (MeV)'),
    'dpz':     (lambda r: np.abs(r['resid'][:, 2]),                  '|Δpz|',   '|Δpz| (MeV)'),
    'n_steps': (lambda r: r['n_steps'].astype(float),                'steps',   'Optimizer steps per event'),
    'elapsed': (lambda r: r['elapsed'],                              's/event', 'Inference time per event (s)'),
    'emd':     (lambda r: r['emd'],                                  'EMD',     'Re-scored Sinkhorn EMD of best image'),
}


def primary_metric(dual):
    """Accuracy metric used to rank configs. A single xy projection barely constrains pz (|Δpz| is
    ~95% of |Δp| on val512, and moves in the opposite direction to |Δp_xy| on kinked512), so xy fits
    are ranked on the transverse residual; dual fits see pz and are ranked on the full |Δp|."""
    return 'dp' if dual else 'dpxy'


def available_datasets(legacy=False):
    """Dataset prefixes with at least one results root, in DATASETS order, then any others
    (LEGACY ones only with legacy=True)."""
    found = []
    for d in sorted(glob.glob(os.path.join(RESULTS, '*'))):
        m = ROOT_RE.match(os.path.basename(d))
        if m and _parent(m.group('prefix')) not in found:
            found.append(_parent(m.group('prefix')))
    return [p for p in DATASETS if p in found] + [p for p in found if p not in DATASETS and
                                                  (legacy or p not in LEGACY)]


def _parent(prefix):
    """Dataset a root prefix belongs to: <p>_subN -> <p>."""
    m = SUBSET_RE.match(prefix)
    return m.group('parent') if m else prefix


N_COMMON = {}   # prefix -> n events the runs were cut to (set by load_dataset when they differ)


def dataset_label(prefix):
    lab = DATASETS.get(prefix) or LEGACY.get(prefix) or prefix
    return f'{lab}, first {N_COMMON[prefix]} events' if prefix in N_COMMON else lab


def label(cfg):
    sched, s, e, ms = cfg
    if sched == 'none':
        return 'no renoise'
    base = f'constant {s:.1f}' if sched == 'constant' else f'{sched} {s:.1f}→{e:.1f}'
    return base if ms == 2 else f'{base} ms{ms}'


def _load_run(run_dir):
    z = np.load(os.path.join(run_dir, 'summary', 'summary.npz'))
    n = len(z['elapsed'])
    with open(os.path.join(run_dir, 'config.yaml')) as f:
        cfg = yaml.safe_load(f)
    rn = cfg['inference']['renoise']
    r = dict(
        path    = run_dir,
        truth   = z['truth_momentum'].reshape(n, 3),
        resid   = (z['final_momentum'] - z['truth_momentum']).reshape(n, 3),
        n_steps = z['n_steps'],
        elapsed = z['elapsed'],
        dual    = cfg.get('study') in DUAL_STUDIES,
    )
    ev = os.path.join(run_dir, 'summary', 'eval.npz')
    r['emd'] = np.load(ev)['emd'] if os.path.exists(ev) else np.full(n, np.nan)
    if not rn['frac']:
        r['cfg'] = ('none', 0.0, 0.0, 0)
    else:
        s, e = round(float(rn['frac']), 2), round(float(rn['min']), 2)
        sched = 'constant' if rn['schedule'] in ('constant', 'fixed') or s == e else rn['schedule']
        r['cfg'] = (sched, s, s if sched == 'constant' else e, int(rn.get('min_steps', 2)))
    return r


def load_dataset(prefix):
    """{(schedule, start, end, min_steps): run} for every finished run of this dataset;
    norenoise is ('none', 0, 0, 0)."""
    runs, seen = {}, set()
    roots = [d for d in sorted(glob.glob(os.path.join(RESULTS, prefix + '_*')))
             if (m := ROOT_RE.match(os.path.basename(d))) and _parent(m.group('prefix')) == prefix]
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, '*'))):
            name = os.path.basename(d)
            if not (TAG_RE.match(name) or name == 'norenoise'):
                continue
            if not os.path.exists(os.path.join(d, 'summary', 'summary.npz')):
                continue   # unfinished, or a link whose target has not finished
            real = os.path.realpath(d)
            if real in seen:
                continue
            seen.add(real)
            r = _load_run(real)
            old = runs.get(r['cfg'])
            if old is not None:
                keep = old if len(old['truth']) >= len(r['truth']) else r
                print(f"[{prefix}] {label(r['cfg'])}: two runs ({old['path']}, {real}); keeping {keep['path']}")
                r = keep
            runs[r['cfg']] = r
    return _cut_to_common(prefix, runs)


PER_EVENT = ('truth', 'resid', 'n_steps', 'elapsed', 'emd')


def _cut_to_common(prefix, runs):
    """Cut every run to the first n events all of them have, after checking they are the same events."""
    N_COMMON.pop(prefix, None)
    if not runs:
        return runs
    n = min(len(r['truth']) for r in runs.values())
    if all(len(r['truth']) == n for r in runs.values()):
        return runs
    first = next(iter(runs.values()))['truth'][:n]
    for c, r in list(runs.items()):
        if not np.allclose(r['truth'][:n], first):
            print(f"[{prefix}] {label(c)}: first {n} events differ from the other runs; dropped ({r['path']})")
            del runs[c]
            continue
        for k in PER_EVENT:
            r[k] = r[k][:n]
    N_COMMON[prefix] = n
    print(f"[{prefix}] runs cover different event counts; comparing all of them on the first {n} events")
    return runs


def ref_of(runs):
    return runs.get(('none', 0.0, 0.0, 0))


def mean_sem(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan
    return v.mean(), (v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)


def paired(r, base, metric):
    """Mean and SEM of the per-event difference metric(r) − metric(base), or (nan, nan) when the two
    runs are not the same events."""
    if base is None or r['truth'].shape != base['truth'].shape or not np.allclose(r['truth'], base['truth']):
        return np.nan, np.nan
    fn = METRICS[metric][0]
    return mean_sem(fn(r) - fn(base))


def style_ax(ax):
    ax.grid(color='#e4e4e0', linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def diverging_cmap():
    """Blue (better, negative Δ) -> neutral gray -> red (worse), reference diverging pair."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('renoise_div', ['#184f95', '#86b6ef', '#f0efec', '#f19a99', '#a8302f'])
