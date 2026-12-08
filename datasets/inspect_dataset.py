"""
Inspect a dataset: print stored variables and plot a 4x4 grid of events.

Supported formats:
  .npz         — arrays: images (N,64,64), momenta (N,3), optional emd_scores,
                 kink_angles / kink_scores, track_lengths (kinked_tracks_topN.npz),
                 optional images_xz (dual_kinked_tracks_topN.npz)
  .npy (array) — array-of-dicts (angle-pair format): event1/event2/sum_image
  directory    — edep_protons64 batch format: batch_N.npy + batch_mom_N.npy,
                 optional batch_xz_N.npy (edep_protons64_xy_xz);
                 or stem format: <stem>.npy + <stem>_mom.npy, optional
                 <stem>_xz.npy (kinked_tracks/kinked_tracks/kinked512*.npy)

Dual-projection datasets (images_xz / batch_xz_N.npy present) are shown as the
combined xy + xz image.

Usage:
    python inspect_dataset.py [path] [--random | --last] [--sum] [--xy] [--batches N]

Flags:
    --random       randomly sample 16 events instead of taking the first 16
    --last         show the final 16 events in the dataset
    --offset N     start display at event index N (default: 0)
    --sum          (angle-pair .npy only) show sum_image instead of event1 image
    --xy           (dual-projection only) show the xy projection alone instead of xy + xz
    --batches N    (directory only) number of batches to load (default: 1)
    --sort KEY     (needs <stem>_info.npy) show events sorted by an info field,
                   descending, e.g. angle, line, frac1; or the derived frac0
                   (kink fraction measured from the origin end at the image
                   centre), sorted ascending so kinks nearest the origin come first
                   --offset then counts positions in the sorted order

Default path: kinked_tracks/kinked_tracks/
Default val:  /n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_v2/edep_val
"""

import sys
import os
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── args ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(SCRIPT_DIR, 'kinked_tracks', 'kinked_tracks')

raw_args = sys.argv[1:]
random_sample = '--random' in raw_args
show_last     = '--last'   in raw_args
show_sum      = '--sum'    in raw_args
show_xy_only  = '--xy'     in raw_args

n_batches = 1
offset    = 0
sort_key  = None
positional = []
skip_next = None
for a in raw_args:
    if skip_next:
        if skip_next == 'batches':
            n_batches = int(a)
        elif skip_next == 'offset':
            offset = int(a)
        elif skip_next == 'sort':
            sort_key = a
        skip_next = None
        continue
    if a == '--batches':
        skip_next = 'batches'
        continue
    if a == '--offset':
        skip_next = 'offset'
        continue
    if a == '--sort':
        skip_next = 'sort'
        continue
    if not a.startswith('--'):
        positional.append(a)

input_path = positional[0] if positional else DEFAULT_PATH
print(f'Loading: {input_path}')

# ── load ──────────────────────────────────────────────────────────────────────
if os.path.isdir(input_path):
    # directory of batch_N.npy + batch_mom_N.npy files
    files = os.listdir(input_path)
    img_files = sorted(
        [f for f in files if re.match(r'^batch_\d+\.npy$', f)],
        key=lambda f: int(re.search(r'\d+', f).group())
    )
    if img_files:
        def _companions(fname):
            idx = re.search(r'\d+', fname).group()
            return f'batch_mom_{idx}.npy', f'batch_xz_{idx}.npy'
    else:
        # stem format: <stem>.npy + <stem>_mom.npy, optional <stem>_xz.npy
        img_files = sorted(
            f for f in files
            if f.endswith('.npy') and not re.search(r'_(mom|xz)\.npy$', f)
            and f'{f[:-4]}_mom.npy' in files
        )
        def _companions(fname):
            stem = fname[:-4]
            return f'{stem}_mom.npy', f'{stem}_xz.npy'
    if not img_files:
        raise ValueError(f'No recognized image/momentum files in {input_path}')

    selected = img_files[:n_batches]
    imgs_list, mom_list, xz_list, info_list = [], [], [], []
    for fname in selected:
        mom_name, xz_name = _companions(fname)
        imgs_list.append(np.load(os.path.join(input_path, fname)))
        mom_list.append(np.load(os.path.join(input_path, mom_name)))
        xz_path = os.path.join(input_path, xz_name)
        if os.path.exists(xz_path):
            xz_list.append(np.load(xz_path))
        # stem format only: <stem>_info.npy structured array of kink-fit stats
        info_path = os.path.join(input_path, f'{fname[:-4]}_info.npy')
        if os.path.exists(info_path):
            info_list.append(np.load(info_path))

    images  = np.concatenate(imgs_list,  axis=0)
    momenta = np.concatenate(mom_list,   axis=0)
    images_xz = np.concatenate(xz_list, axis=0) if xz_list else None
    info = np.concatenate(info_list) if len(info_list) == len(selected) else None
    if info is not None:
        # every track passes through the image centre; segment 1 starts there for
        # ~60% of events and at the far end otherwise (start ends ≤1.5 px or >10 px away)
        start_at_origin = np.hypot(info['srow'] - 31.5, info['scol'] - 31.5) < 3.0
        frac0 = np.where(start_at_origin, info['frac1'], 1.0 - info['frac1'])
    n_events = images.shape[0]
    emd_scores = None
    dataset_name = os.path.basename(os.path.normpath(input_path))
    if dataset_name in ('train', 'val', 'test'):
        # generic split name: prefix the parent dataset dir (e.g. photons64_val)
        parent = os.path.basename(os.path.dirname(os.path.normpath(input_path)))
        dataset_name = f'{parent}_{dataset_name}'

    print(f'\n{"Variable":<22}  {"Shape":<20}  {"DType":<10}  {"Min":>10}  {"Max":>10}')
    print('-' * 80)
    arrays = [('images', images), ('momenta', momenta)]
    if images_xz is not None:
        arrays.insert(1, ('images_xz', images_xz))
    for name, arr in arrays:
        print(f'{name:<22}  {str(arr.shape):<20}  {str(arr.dtype):<10}  '
              f'{arr.min():>10.4g}  {arr.max():>10.4g}')
    if info is not None:
        for name in info.dtype.names:
            arr = info[name]
            print(f'{"info." + name:<22}  {str(arr.shape):<20}  {str(arr.dtype):<10}  '
                  f'{arr.min():>10.4g}  {arr.max():>10.4g}')
    print(f'  ({len(selected)} of {len(img_files)} batches loaded)\n')

    def make_title(_, idx):
        px, py, pz = momenta[idx]
        title = f'[{idx}]  p=({px:.0f},{py:.0f},{pz:.0f}) MeV/c'
        if info is not None:
            title += (f'\nkink={info["angle"][idx]:.1f}°  L={info["length"][idx]:.1f}px'
                      f'\nfrac0={frac0[idx]:.2f}  line={info["line"][idx]:.3f}')
        return title

    title_fontsize = 6.5

elif input_path.endswith('.npy'):
    pairs = np.load(input_path, allow_pickle=True)

    # angle-pair format: array of dicts
    if pairs.dtype == object and isinstance(pairs.flat[0], dict):
        n_events = len(pairs)
        images   = np.stack([p['sum_image'] if show_sum else p['event1']['image'] for p in pairs])
        momenta1 = np.stack([p['event1']['momentum'] for p in pairs])
        momenta2 = np.stack([p['event2']['momentum'] for p in pairs])
        angles   = np.array([p['event1']['angle'] for p in pairs])
        seps     = np.array([p['separation'] for p in pairs])
        dataset_name = os.path.splitext(os.path.basename(input_path))[0]

        print(f'\n{"Variable":<22}  {"Shape":<20}  {"DType":<10}  {"Min":>10}  {"Max":>10}')
        print('-' * 80)
        for name, arr in [('images', images), ('momenta (event1)', momenta1),
                          ('momenta (event2)', momenta2), ('angles', angles),
                          ('separations', seps)]:
            print(f'{name:<22}  {str(arr.shape):<20}  {str(arr.dtype):<10}  '
                  f'{arr.min():>10.4g}  {arr.max():>10.4g}')
        print()

        def make_title(_, idx):
            px1, py1, pz1 = momenta1[idx]
            px2, py2, pz2 = momenta2[idx]
            label = 'sum' if show_sum else 'ev1'
            return (f'[{idx}] {label}  sep={seps[idx]:.2f}\n'
                    f'p1=({px1:.0f},{py1:.0f},{pz1:.0f})\n'
                    f'p2=({px2:.0f},{py2:.0f},{pz2:.0f})\n'
                    f'angle={angles[idx]:.1f}°')

        title_fontsize = 5.5
    else:
        raise ValueError(f'Unrecognized .npy structure in {input_path}')

else:
    # .npz
    data = np.load(input_path)
    dataset_name = os.path.splitext(os.path.basename(input_path))[0]

    print(f'\n{"Variable":<22}  {"Shape":<20}  {"DType":<10}  {"Min":>10}  {"Max":>10}')
    print('-' * 80)
    for key in data.files:
        arr = data[key]
        if arr.dtype.kind in ('f', 'i', 'u'):
            print(f'{key:<22}  {str(arr.shape):<20}  {str(arr.dtype):<10}  '
                  f'{arr.min():>10.4g}  {arr.max():>10.4g}')
        else:
            print(f'{key:<22}  {str(arr.shape):<20}  {str(arr.dtype):<10}')
    print()

    images     = data['images']
    images_xz  = data['images_xz'] if 'images_xz' in data.files else None
    momenta    = data['momenta']
    emd_scores = data['emd_scores'] if 'emd_scores' in data.files else None
    kink_angles   = data['kink_angles']   if 'kink_angles'   in data.files else None
    kink_scores   = data['kink_scores']   if 'kink_scores'   in data.files else None
    track_lengths = data['track_lengths'] if 'track_lengths' in data.files else None
    n_events   = images.shape[0]

    def make_title(_, idx):
        px, py, pz = momenta[idx]
        lines = [f'[{idx}]  p=({px:.0f},{py:.0f},{pz:.0f}) MeV/c']
        if emd_scores is not None:
            lines.append(f'EMD={emd_scores[idx]:.3f}')
        if kink_angles is not None or kink_scores is not None:
            kink = (f'kink={kink_angles[idx]:.1f}°' if kink_angles is not None
                    else f'kink={kink_scores[idx]:.3f}')
            if track_lengths is not None:
                kink += f'  L={track_lengths[idx]:.1f}px'
            lines.append(kink)
        return '\n'.join(lines)

    title_fontsize = 6.5

# ── dual projection: show xy + xz ─────────────────────────────────────────────
if globals().get('images_xz') is not None and sort_key is not None:
    print('Sorting by xy kink-fit field: showing xy projection only\n')
elif globals().get('images_xz') is not None and show_xy_only:
    dataset_name += ' (xy)'
    print('Dual projection: showing xy projection only (--xy)\n')
elif globals().get('images_xz') is not None:
    images = images + images_xz
    dataset_name += ' (xy + xz)'
    print('Dual projection: showing combined xy + xz images\n')

# ── dataset size ──────────────────────────────────────────────────────────────
def _disk_size(path):
    if os.path.isdir(path):
        return sum(e.stat().st_size for e in os.scandir(path))
    return os.path.getsize(path)

disk_bytes = _disk_size(input_path)
if disk_bytes >= 1 << 30:
    disk_str = f'{disk_bytes / (1 << 30):.2f} GB'
elif disk_bytes >= 1 << 20:
    disk_str = f'{disk_bytes / (1 << 20):.2f} MB'
else:
    disk_str = f'{disk_bytes / (1 << 10):.2f} KB'

print(f'Total events: {n_events:,}')
print(f'Disk size:    {disk_str}')
print()

# ── sample indices ─────────────────────────────────────────────────────────────
N_ROWS, N_COLS = 4, 4
n_show = N_ROWS * N_COLS

if random_sample:
    rng = np.random.default_rng()
    indices = np.sort(rng.choice(n_events, size=min(n_show, n_events), replace=False))
    sample_label = 'random sample'
elif show_last:
    indices = np.arange(max(n_events - n_show, 0), n_events)
    sample_label = f'last {len(indices)}'
elif sort_key is not None:
    if globals().get('info') is None:
        raise ValueError('--sort needs a <stem>_info.npy file next to the images')
    if sort_key == 'frac0':
        order = np.argsort(frac0, kind='stable')                 # kink nearest the origin first
    else:
        order = np.argsort(-info[sort_key], kind='stable')       # largest first
    start = min(offset, n_events)
    indices = order[start:start + n_show]
    direction = 'ascending' if sort_key == 'frac0' else 'descending'
    sample_label = f'sorted by {sort_key} ({direction}), positions {start}–{start + len(indices) - 1}'
else:
    start = min(offset, n_events)
    indices = np.arange(start, min(start + n_show, n_events))
    sample_label = f'{len(indices)} from offset {start}' if offset else f'first {len(indices)}'

# ── plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(N_ROWS, N_COLS, figsize=(N_COLS * 2.6, N_ROWS * 2.8))
fig.suptitle(f'{dataset_name} — {sample_label} of {n_events} events', fontsize=13, y=1.01)

for plot_pos, ax in enumerate(axes.flat):
    if plot_pos >= len(indices):
        ax.axis('off')
        continue
    idx = indices[plot_pos]
    ax.imshow(images[idx], cmap='gray', vmin=0, origin='upper')
    if sort_key is not None:
        ax.plot(info['kcol'][idx], info['krow'][idx], 'x', color='#e8423f', ms=6, mew=1.5)
    ax.axis('off')
    ax.set_title(make_title(plot_pos, idx), fontsize=title_fontsize, pad=3)

plt.tight_layout()

suffix     = ('_random' if random_sample else '_last' if show_last
              else f'_sort_{sort_key}' if sort_key else '')
sum_suffix = '_sum' if (input_path.endswith('.npy') and show_sum) else ''
out_dir    = os.path.join(SCRIPT_DIR, 'inspections')
os.makedirs(out_dir, exist_ok=True)
out_name   = dataset_name.replace(' (xy + xz)', '_xy_plus_xz').replace(' (xy)', '_xy')
out_path   = os.path.join(out_dir, f'{out_name}_grid{suffix}{sum_suffix}.png')
plt.savefig(out_path, dpi=140, bbox_inches='tight', facecolor='white')
plt.close()
print(f'Saved: {out_path}')
