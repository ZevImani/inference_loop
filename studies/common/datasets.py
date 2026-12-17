"""Event loaders for each study; see registry.py for which study uses which loader."""
import os
from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np


@dataclass
class Event:
    img: np.ndarray                     # (H, W) target image (xy projection for dual_proj)
    truth: Any                          # (px, py, pz), or a list of them for multi-track events
    n_tracks: int = 1
    angle: Optional[float] = None       # track separation in degrees (angles study)
    xz_img: Optional[np.ndarray] = None # xz projection (dual_proj study)
    particles: Optional[List[str]] = None  # true particle per track for mixed events (e.g. ['proton', 'electron'])
    init: Optional[List[tuple]] = None  # starting momenta, one (px, py, pz) per fitted track; replaces init.method


# ── Loaders returning (raw_img, true_momentum) lists ────────────────────────────

def load_pz_degeneracy_events(npz_path, n_events, which='ref', event_offset=0):
    """
    Load events from the pz_degeneracy dataset .npz file.

    which='ref'  → ref_imgs / ref_moms  (real events with |pz| > 100 MeV/c)
    which='pz0'  → pz0_imgs / pz0_moms (MCMC-found pz=0 counterparts)
    """
    data = np.load(npz_path)
    if which == 'pz0':
        imgs = data['pz0_imgs']
        moms = data['pz0_moms']
    else:
        imgs = data['ref_imgs']
        moms = data['ref_moms']

    total = len(imgs)
    end   = min(event_offset + n_events, total)
    if event_offset >= total:
        raise RuntimeError(
            f"event_offset={event_offset} >= dataset size={total}"
        )
    if event_offset + n_events > total:
        print(f"[info] only {total - event_offset} events available after offset "
              f"(requested {n_events}) — using all.")

    events = []
    for i in range(event_offset, end):
        raw_img       = imgs[i].astype(np.float32)
        true_momentum = tuple(float(v) for v in moms[i])
        events.append((raw_img, true_momentum))
    return events


def _load_kinked_arrays(path):
    """
    Kinked-track arrays as a dict with 'images', 'momenta' and, if present, 'images_xz'.

    path is either a directory of <stem>.npy / <stem>_mom.npy / <stem>_xz.npy
    (e.g. datasets/kinked_tracks/kinked_tracks/kinked512*.npy), or a legacy .npz
    with keys 'images', 'momenta' (and 'images_xz').
    """
    if not os.path.isdir(path):
        return np.load(path)
    stems = [f[:-len('_mom.npy')] for f in os.listdir(path) if f.endswith('_mom.npy')]
    if len(stems) != 1:
        raise RuntimeError(f"expected one <stem>_mom.npy in {path}, found {len(stems)}")
    base = os.path.join(path, stems[0])
    arrays = {'images': np.load(f'{base}.npy'), 'momenta': np.load(f'{base}_mom.npy')}
    if os.path.exists(f'{base}_xz.npy'):
        arrays['images_xz'] = np.load(f'{base}_xz.npy')
    return arrays


def load_kinked_events(path, n_events, event_offset=0):
    """
    Load events from a kinked-tracks dataset (directory of .npy files or legacy .npz;
    see _load_kinked_arrays).

    images  : (N, 64, 64) float array
    momenta : (N, 3) float array in MeV  (stored un-normalised, same convention as
              the standard single-track dataset)
    """
    data  = _load_kinked_arrays(path)
    imgs  = data['images']    # (N, H, W)
    moms  = data['momenta']   # (N, 3)  MeV

    total = len(imgs)
    end   = min(event_offset + n_events, total)
    if event_offset >= total:
        raise RuntimeError(
            f"event_offset={event_offset} >= kinked dataset size={total}"
        )
    if event_offset + n_events > total:
        print(f"[info] only {total - event_offset} kinked events available after offset "
              f"(requested {n_events}) — using all.")

    events = []
    for i in range(event_offset, end):
        raw_img       = imgs[i].astype(np.float32)
        true_momentum = tuple(float(v) for v in moms[i])
        events.append((raw_img, true_momentum))
    return events


def load_dual_kinked_events(path, n_events, event_offset=0):
    """Kinked tracks with both projections ('images' = xy, 'images_xz', 'momenta')."""
    xz     = _load_kinked_arrays(path)['images_xz']
    pairs  = load_kinked_events(path, n_events, event_offset)
    return [Event(img=img, truth=truth, xz_img=xz[event_offset + i].astype(np.float32))
            for i, (img, truth) in enumerate(pairs)]


def load_single_track_events(dataset_dir, n_events, event_offset=0):
    """Return list of (raw_img, true_momentum) from a batch dataset directory."""
    events = []
    loaded_batch_idx = None
    img_batch = mom_batch = None

    for ev_i in range(n_events):
        global_event = event_offset + ev_i
        b_idx = 0 if img_batch is None else global_event // len(img_batch)
        e_idx = global_event if img_batch is None else global_event % len(img_batch)

        if b_idx != loaded_batch_idx:
            img_batch = np.load(os.path.join(dataset_dir, f'batch_{b_idx}.npy'))
            mom_batch = np.load(os.path.join(dataset_dir, f'batch_mom_{b_idx}.npy'))
            loaded_batch_idx = b_idx
            b_idx = global_event // len(img_batch)
            e_idx = global_event % len(img_batch)
            if b_idx != loaded_batch_idx:
                img_batch = np.load(os.path.join(dataset_dir, f'batch_{b_idx}.npy'))
                mom_batch = np.load(os.path.join(dataset_dir, f'batch_mom_{b_idx}.npy'))
                loaded_batch_idx = b_idx

        raw_img       = img_batch[e_idx].astype(np.float32)
        true_momentum = tuple(float(v) for v in mom_batch[e_idx])
        events.append((raw_img, true_momentum))

    return events


def sample_angle_pairs(pairs_path, n_events, angle_min, angle_max, seed=None):
    """
    Load angle pairs, filter to [angle_min, angle_max] deg, and return n_events
    pairs sampled uniformly across the range via stratified bin sampling.
    """
    all_pairs = np.load(pairs_path, allow_pickle=True)
    in_range  = [p for p in all_pairs
                 if angle_min <= float(p['separation']) <= angle_max]

    if not in_range:
        raise RuntimeError(
            f"No pairs found in [{angle_min}, {angle_max}] deg in {pairs_path}"
        )

    if n_events >= len(in_range):
        print(f"[info] {n_events} events requested but only {len(in_range)} "
              f"available in range — using all.")
        return sorted(in_range, key=lambda p: float(p['separation']))

    rng       = np.random.default_rng(seed)
    bin_edges = np.linspace(angle_min, angle_max, n_events + 1)
    sampled   = []

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        # Include the upper edge in the last bin
        if hi == angle_max:
            bucket = [p for p in in_range if lo <= float(p['separation']) <= hi]
        else:
            bucket = [p for p in in_range if lo <= float(p['separation']) < hi]
        if bucket:
            sampled.append(bucket[rng.integers(len(bucket))])

    # Fill any gap caused by empty bins by drawing from unselected pairs
    if len(sampled) < n_events:
        used      = {id(p) for p in sampled}
        remaining = [p for p in in_range if id(p) not in used]
        n_extra   = min(n_events - len(sampled), len(remaining))
        idxs      = rng.choice(len(remaining), size=n_extra, replace=False)
        sampled.extend(remaining[i] for i in idxs)

    return sorted(sampled, key=lambda p: float(p['separation']))


# ── Loaders returning Event lists ───────────────────────────────────────────────

def load_angle_events(pairs_path, n_events, angle_min, angle_max, seed=None):
    """Two-track events: angle pairs stratified across [angle_min, angle_max] degrees."""
    pairs = sample_angle_pairs(pairs_path, n_events, angle_min, angle_max, seed)
    selected_angles = [f'{float(p["separation"]):.1f}°' for p in pairs]
    print(f"Selected {len(pairs)} pairs at angles: {selected_angles}\n")
    return [
        Event(
            img=np.array(p['sum_image'], dtype=np.float32),
            truth=[p['event1']['momentum'], p['event2']['momentum']],
            n_tracks=2,
            angle=float(p['separation']),
        )
        for p in pairs
    ]


def load_dual_proj_events(dataset_dir, n_events, event_offset=0):
    """xy + xz projections of one track, from equal-size batch_N / batch_xz_N / batch_mom_N files."""
    batch_len = len(np.load(os.path.join(dataset_dir, 'batch_mom_0.npy')))
    events, loaded = [], {}
    for global_event in range(event_offset, event_offset + n_events):
        b_idx, e_idx = divmod(global_event, batch_len)
        if b_idx not in loaded:
            loaded = {b_idx: [np.load(os.path.join(dataset_dir, f'{prefix}_{b_idx}.npy'))
                              for prefix in ('batch', 'batch_xz', 'batch_mom')]}
        xy, xz, mom = loaded[b_idx]
        events.append(Event(
            img=xy[e_idx].astype(np.float32),
            truth=tuple(float(v) for v in mom[e_idx]),
            xz_img=xz[e_idx].astype(np.float32),
        ))
    return events


def _slice(total, n_events, event_offset, label):
    if event_offset >= total:
        raise RuntimeError(f"event_offset={event_offset} >= {label} size={total}")
    end = min(event_offset + n_events, total)
    if end - event_offset < n_events:
        print(f"[info] only {end - event_offset} {label} events after offset (requested {n_events}) — using all.")
    return range(event_offset, end)


def load_pe_events(path, n_events, event_offset=0, angle_max=None, indices=None):
    """
    Proton + electron overlays (datasets/pe_dataset/build_pe_dataset.py; sorted by 3D opening angle).
    truth = [proton (px,py,pz), electron (px,py,pz)]; angle = 3D opening angle (deg).
    angle_max (deg) keeps only events with a smaller 3D opening angle, before the offset is applied.
    indices (dataset indices) selects events explicitly, in that order, instead of angle_max.
    """
    d = np.load(path)
    if indices is not None:
        keep = np.asarray(list(indices), dtype=int)
    elif angle_max is not None:
        keep = np.flatnonzero(d['angle3d'] < angle_max)
    else:
        keep = np.arange(len(d['angle3d']))
    return [
        Event(img=d['images'][k].astype(np.float32),
              truth=[tuple(float(v) for v in d['mom_p'][k]), tuple(float(v) for v in d['mom_e'][k])],
              n_tracks=2, angle=float(d['angle3d'][k]), particles=['proton', 'electron'])
        for k in keep[list(_slice(len(keep), n_events, event_offset, 'p+e'))]
    ]


def _nested_start(run_dir, j, img):
    """
    Start for one more track than run_dir fitted: event j's best-step momenta plus a track along its residual
    (protoninfer.initial_guess.add_residual_track). Raises if event j of that run isn't this image.
    """
    from protoninfer.initial_guess import add_residual_track
    dd = os.path.join(run_dir, 'events', f'event_{j:03d}', 'data_files')
    target, fitted = (np.load(os.path.join(dd, f)).squeeze() for f in ('target_img.npy', 'best_img.npy'))
    lit = target > 0                     # the run's target is cut (inference.target_threshold); img isn't
    if not np.allclose(img[lit], target[lit], rtol=1e-4) or target.sum() < 0.9 * img.sum():
        raise RuntimeError(f"{dd}: not the same event as the one being loaded")
    path = np.load(os.path.join(dd, 'mom_path.npy'))
    best = path[int(np.argmin(np.load(os.path.join(dd, 'dist_path.npy'))))]
    return add_residual_track(target, fitted, best)


def load_multi_proton_events(path, n_events, event_offset=0, angle_min=None, angle_max=None, init_from=None):
    """
    1-, 2- or 3-proton events (datasets/multi_proton/build_multi_proton.py; held-out val batches 140-199,
    sorted by angle). truth = (px,py,pz) for 1 track, else a list per track; angle = the pair's 3D
    opening angle, or a triplet's smallest pairwise 3D angle (deg; None for 1 track).
    angle_min / angle_max (deg) filter before the offset is applied.
    init_from: a finished run on this whole file (no filter or offset) with one track fewer than the fit;
    each event then starts from that run's fit plus a track along its residual image (_nested_start).
    """
    d = np.load(path)
    mom = d['mom']
    k = mom.shape[1]
    keep = np.arange(len(mom))
    if k > 1 and angle_min is not None:
        keep = keep[d['angle3d'][keep] >= angle_min]
    if k > 1 and angle_max is not None:
        keep = keep[d['angle3d'][keep] < angle_max]
    out = []
    for i in keep[list(_slice(len(keep), n_events, event_offset, f'{k}-proton'))]:
        tracks = [tuple(float(v) for v in m) for m in mom[i]]
        img = d['images'][i].astype(np.float32)
        out.append(Event(img=img, truth=tracks[0] if k == 1 else tracks,
                         n_tracks=k, angle=None if k == 1 else float(d['angle3d'][i]),
                         init=_nested_start(init_from, i, img) if init_from else None))
    return out


def load_pe_photon_events(path, n_events, event_offset=0, indices=None):
    """
    Photons matched by SW1 to the co-linear p+e overlays (studies/study_scripts/match_photons.py).
    angle = the matched p+e event's 3D opening angle, so the two sets line up in angle plots.
    indices (photon indices in the matches file) selects events explicitly, in that order.
    """
    d = np.load(path)
    keep = np.asarray(list(indices), dtype=int) if indices is not None else np.arange(len(d['mom']))
    return [
        Event(img=d['images'][k].astype(np.float32), truth=tuple(float(v) for v in d['mom'][k]),
              n_tracks=1, angle=float(d['pe_angle3d'][k]), particles=['photon'])
        for k in keep[list(_slice(len(keep), n_events, event_offset, 'matched-photon'))]
    ]
