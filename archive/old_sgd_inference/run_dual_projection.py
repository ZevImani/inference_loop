"""
Dual-projection inference: sum the xy and xz projections of the same proton event
into a single 64x64 image, then run 2-track gradient inference.

The xy projection constrains (px, py) well; the xz projection constrains (px, pz).
Treating them as two virtual tracks in the summed image lets the optimizer recover
all three momentum components simultaneously.

The xz projection truth has py and pz swapped relative to the xy frame, since
the xz image's y-axis corresponds to pz.

Usage
-----
# Single event
python run_dual_projection.py --batch 0 --event 0

# 100-event overnight run (resumes automatically if interrupted)
python run_dual_projection.py --n_events 100

# With reco model seeding
python run_dual_projection.py --n_events 100 --use_reco
"""

import sys
import os
import time
import traceback
import argparse
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append('/n/home11/zimani/latent-diffusion')
from run_inference import (
    load_ldm, load_reco_model, reco_predict,
    LDM_CONFIG_PATH, LDM_CHECKPOINT_PATH,
)
from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from helper_inference import (
    DifferentiableLDMGenerator,
    emd_loss_with_gradients,
)

DATASET_DIR = "/n/holystore01/LABS/iaifi_lab/Users/zimani/datasets/edep_protons64_xy_xz"


def load_dual_projection_event(batch_idx, event_idx):
    xy_batch  = np.load(os.path.join(DATASET_DIR, f"batch_{batch_idx}.npy"))
    xz_batch  = np.load(os.path.join(DATASET_DIR, f"batch_xz_{batch_idx}.npy"))
    mom_batch = np.load(os.path.join(DATASET_DIR, f"batch_mom_{batch_idx}.npy"))

    xy_img   = xy_batch[event_idx].astype(np.float32)
    xz_img   = xz_batch[event_idx].astype(np.float32)
    momentum = tuple(float(v) for v in mom_batch[event_idx])
    combined = xy_img + xz_img

    return xy_img, xz_img, combined, momentum


def event_iterator(start_batch, start_event, n_events):
    """Yield (batch_idx, event_idx) for n_events starting at (start_batch, start_event)."""
    batch_idx  = start_batch
    event_idx  = start_event
    emitted    = 0
    batch_size = None

    while emitted < n_events:
        batch_path = os.path.join(DATASET_DIR, f"batch_{batch_idx}.npy")
        if not os.path.exists(batch_path):
            print(f"Batch {batch_idx} not found, stopping.")
            break

        if batch_size is None or event_idx == 0:
            batch_size = np.load(batch_path).shape[0]

        if event_idx >= batch_size:
            batch_idx += 1
            event_idx  = 0
            continue

        yield batch_idx, event_idx
        event_idx += 1
        emitted   += 1


def _run_dual_proj_sgd(
    xy_target,
    xz_target,
    initial_momentum,
    generator,
    n_iterations=39,
    learning_rate=0.1,
    lr_min=0.001,
    gradient_clip=1.0,
    min_distance=0.05,
    optimizer_type='SGD',
    avg_grad_batch_size=32,
    device='cuda',
):
    """
    Single-parameter dual-projection SGD.

    One (px, py, pz) triple is optimized against both projections simultaneously.
    The xy path calls generator(px, py, pz); the xz path calls generator(px, pz, py)
    — swapping py and pz routes xz gradients back through the correct parameters.
    Both paths feed into a single backward so the full gradient graph stays intact.
    """
    SCALE = 500.0
    device = torch.device(device) if isinstance(device, str) else device
    xy_target = xy_target.to(device)
    xz_target = xz_target.to(device)

    px, py, pz = [
        torch.tensor(float(initial_momentum[i]) / SCALE, dtype=torch.float32,
                     requires_grad=True, device=device)
        for i in range(3)
    ]
    params = [px, py, pz]

    if optimizer_type.lower() == 'adam':
        opt = torch.optim.Adam(params, lr=learning_rate)
    else:
        opt = torch.optim.SGD(params, lr=learning_rate)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iterations, eta_min=lr_min)

    def _mom():
        return tuple(p.item() * SCALE for p in params)

    combined_target = xy_target + xz_target

    with torch.no_grad():
        _px, _py, _pz = (p.item() * SCALE for p in params)
        xy0 = generator(_px, _py, _pz)
        xz0 = generator(_px, _pz, _py)
        init_loss = emd_loss_with_gradients(xy0 + xz0, combined_target).item()

    img_path  = [(xy0 + xz0).cpu()]
    dist_path = [init_loss]
    mom_path  = [_mom()]
    lr_path   = []
    best_loss = init_loss
    best_mom  = mom_path[0]

    for _ in range(n_iterations):
        if opt.param_groups[0]['lr'] < lr_min:
            for g in opt.param_groups:
                g['lr'] = lr_min
        current_lr = opt.param_groups[0]['lr']

        opt.zero_grad()

        # xy path: generator(px, py, pz)
        # xz path: generator(px, pz, py) — py↔pz permuted so xz grads accumulate correctly
        xy_batch = generator(px * SCALE, py * SCALE, pz * SCALE,
                             batch_size=avg_grad_batch_size)   # [B, H, W]
        xz_batch = generator(px * SCALE, pz * SCALE, py * SCALE,
                             batch_size=avg_grad_batch_size)   # [B, H, W]

        losses = torch.stack([
            emd_loss_with_gradients(xy_batch[i] + xz_batch[i], combined_target)
            for i in range(avg_grad_batch_size)
        ])
        losses.mean().backward()

        best_idx     = losses.detach().argmin().item()
        combined_img = (xy_batch[best_idx] + xz_batch[best_idx]).detach().cpu()
        current_loss = losses[best_idx].item()

        grad_norm = torch.sqrt(
            sum(p.grad.data.norm() ** 2 for p in params if p.grad is not None)
        ).item()
        if grad_norm > gradient_clip:
            scale = gradient_clip / grad_norm
            for p in params:
                if p.grad is not None:
                    p.grad.data.mul_(scale)

        opt.step()
        sched.step()

        current_mom = _mom()
        if current_loss < best_loss:
            best_loss = current_loss
            best_mom  = current_mom

        img_path.append(combined_img)
        dist_path.append(current_loss)
        mom_path.append(current_mom)
        lr_path.append(current_lr)

        if best_loss < min_distance:
            break

    return img_path, dist_path, mom_path, lr_path, best_loss, best_mom


def run_single_event(batch_idx, event_idx, generator, reco_model, device, args):
    xy_img, xz_img, _, momentum = load_dual_projection_event(batch_idx, event_idx)
    px, py, pz = momentum

    xy_target = torch.tensor(xy_img, dtype=torch.float32)
    xz_target = torch.tensor(xz_img, dtype=torch.float32)

    initial_momentum = momentum
    if reco_model is not None:
        initial_momentum = tuple(reco_predict(reco_model, xy_img, device))

    run_name = f"dual_proj_b{batch_idx}_e{event_idx}_{args.optimizer.lower()}_avg{args.batch_size}"
    data_dir = os.path.join(args.output_dir, run_name, "data_files")
    os.makedirs(data_dir, exist_ok=True)

    t0 = time.time()
    img_path, dist_path, mom_path, lr_path, best_emd, best_mom = _run_dual_proj_sgd(
        xy_target=xy_target,
        xz_target=xz_target,
        initial_momentum=initial_momentum,
        generator=generator,
        n_iterations=args.n_iterations,
        learning_rate=args.lr,
        lr_min=args.lr_min,
        gradient_clip=args.gradient_clip,
        min_distance=args.min_distance,
        optimizer_type=args.optimizer,
        avg_grad_batch_size=args.batch_size,
        device=device,
    )
    elapsed = time.time() - t0

    torch.save(torch.stack(img_path), os.path.join(data_dir, "img_path.pt"))
    np.save(os.path.join(data_dir, "mom_path.npy"),  np.array(mom_path))
    np.save(os.path.join(data_dir, "dist_path.npy"), np.array(dist_path))
    np.save(os.path.join(data_dir, "lr_path.npy"),   np.array(lr_path))
    np.save(os.path.join(data_dir, "truth_mom.npy"), np.array(momentum, dtype=np.float32))
    np.save(os.path.join(data_dir, "xy_target.npy"), xy_img)
    np.save(os.path.join(data_dir, "xz_target.npy"), xz_img)

    return {
        'batch':    batch_idx,
        'event':    event_idx,
        'px_true':  px,   'py_true':  py,   'pz_true':  pz,
        'px_best':  best_mom[0], 'py_best': best_mom[1], 'pz_best': best_mom[2],
        'best_emd': best_emd,
        'elapsed':  elapsed,
        'data_dir': data_dir,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Dual-projection 2-track inference for proton momenta"
    )
    # Event selection
    parser.add_argument('--n_events',     type=int,   default=1,
                        help="Number of events to run (default: 1 for single-event mode)")
    parser.add_argument('--batch',        type=int,   default=0,
                        help="Starting batch index")
    parser.add_argument('--event',        type=int,   default=0,
                        help="Starting event index within the batch")
    # SGD hyperparameters
    parser.add_argument('--n_iterations', type=int,   default=39)
    parser.add_argument('--lr',           type=float, default=0.1)
    parser.add_argument('--lr_min',       type=float, default=0.001)
    parser.add_argument('--gradient_clip',type=float, default=1.0)
    parser.add_argument('--min_distance', type=float, default=0.05)
    parser.add_argument('--optimizer',    type=str,   default='SGD', choices=['SGD', 'adam'])
    parser.add_argument('--batch_size',   type=int,   default=32)
    parser.add_argument('--use_reco',     action='store_true', default=False)
    # Output
    parser.add_argument('--output_dir',   type=str,   default='projection_inference')
    parser.add_argument('--no_plots',     dest='save_plots', action='store_false', default=True)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    ldm = load_ldm(device)
    generator = DifferentiableLDMGenerator(
        ldm, device=str(device), ddim_steps_standard=50, ddim_steps_gradient=10,
    )

    reco_model = None
    if args.use_reco:
        reco_model = load_reco_model(device)
        print("Reco model loaded.\n")

    os.makedirs(args.output_dir, exist_ok=True)
    summary_path = os.path.join(args.output_dir, "summary.npy")

    # Load existing summary to support resuming
    completed = {}
    if os.path.exists(summary_path):
        existing = np.load(summary_path, allow_pickle=True)
        for row in existing:
            completed[(int(row['batch']), int(row['event']))] = row
        print(f"Resuming: {len(completed)} events already completed.\n")

    summary_rows = list(completed.values())
    n_success = 0
    n_failed  = 0
    wall_start = time.time()

    events = list(event_iterator(args.batch, args.event, args.n_events))
    todo   = [(b, e) for b, e in events if (b, e) not in completed]
    print(f"Events to run: {len(todo)}  (skipping {len(events) - len(todo)} already done)\n")

    for i, (batch_idx, event_idx) in enumerate(todo):
        elapsed_total = time.time() - wall_start
        eta = (elapsed_total / max(i, 1)) * (len(todo) - i) if i > 0 else float('nan')
        print(f"[{i+1}/{len(todo)}]  batch={batch_idx} event={event_idx}"
              f"  elapsed={elapsed_total/60:.1f}min  ETA={eta/60:.1f}min")

        try:
            row = run_single_event(batch_idx, event_idx, generator, reco_model, device, args)
            summary_rows.append(row)
            n_success += 1

            px, py, pz = row['px_true'], row['py_true'], row['pz_true']
            best = (row['px_best'], row['py_best'], row['pz_best'])
            print(f"  True: px={px:.1f}  py={py:.1f}  pz={pz:.1f}")
            print(f"  Best: px={best[0]:.1f}  py={best[1]:.1f}  pz={best[2]:.1f}")
            print(f"  Best EMD={row['best_emd']:.5f}  time={row['elapsed']:.1f}s\n")

        except Exception:
            n_failed += 1
            print(f"  ERROR on batch={batch_idx} event={event_idx}:")
            traceback.print_exc()
            print()

        # Save summary after every event so progress survives interruption
        np.save(summary_path, np.array(summary_rows, dtype=object))

    total_time = time.time() - wall_start
    print("=" * 60)
    print(f"Done.  {n_success} succeeded, {n_failed} failed.")
    print(f"Total time: {total_time/60:.1f} min  ({total_time/max(n_success,1):.1f}s/event)")
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
