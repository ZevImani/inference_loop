import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys, os
import torch
import time

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ── Path setup ─────────────────────────────────────────────────────────────────
sys.path.append('/n/home11/zimani/reco_model/')
sys.path.append("/n/home11/zimani/latent-diffusion")

from omegaconf import OmegaConf
from ldm.util import instantiate_from_config

from gradient_guided.gradient_mcmc_production import (
    DifferentiableLDMGenerator,
    emd_loss_with_gradients,
)

# ── Reco model ─────────────────────────────────────────────────────────────────
from ResNet import ResNet50

reco_model_checkpoint = '/n/home11/zimani/reco_model/checkpoints/ResNet50_edep_v4/ResNet50_epoch100.pt'


def load_reco_model(device):
    model = ResNet50(num_classes=3, channels=1, norm='batch')
    model.to(device)
    model.load_state_dict(
        torch.load(reco_model_checkpoint, weights_only=True)['model_state_dict']
    )
    model.eval()
    return model


def reco_predict(reco_model, raw_img, device):
    arr = np.array(raw_img, dtype=np.float32)
    if arr.ndim == 2:
        inp = torch.tensor(arr).unsqueeze(0).unsqueeze(0).to(device)
    elif arr.ndim == 3:
        inp = torch.tensor(arr).unsqueeze(0).to(device)
    else:
        inp = torch.tensor(arr).to(device)
    with torch.no_grad():
        pred = reco_model(inp)
    return (pred.squeeze().cpu().numpy() * 500).tolist()


# ── SGD optimizer (single track) ───────────────────────────────────────────────

def run_sgd(
    generator,
    target_img,
    initial_momentum,
    n_iterations=100,
    learning_rate=1.0,
    lr_decay=0.97,
    lr_min=0.5,
    gradient_clip=50.0,
    min_distance=0.001,
    optimizer_type='adam',
    avg_grad=False,
    avg_grad_batch_size=32,
    fixed_z=False,
    device='cuda',
    verbose=True,
):
    """
    Pure stochastic gradient descent over momentum (px, py, pz) using LDM
    gradients and EMD distance as the loss function.

    Returns outputs in the same format as run_mcmc so they are directly
    compatible with plot_mcmc.py:
        img_path    - list of 2-D image tensors (one per accepted step)
        dist_path   - list of float losses
        mom_path    - list of (px, py, pz) tuples
        explore_path - list of bool (always False for pure SGD)
        lr_path     - list of float learning rates (used in place of std_path)
    """
    target_img = target_img.to(device)

    SCALE = 500.0
    px = torch.tensor(float(initial_momentum[0]) / SCALE, dtype=torch.float32,
                      requires_grad=True, device=device)
    py = torch.tensor(float(initial_momentum[1]) / SCALE, dtype=torch.float32,
                      requires_grad=True, device=device)
    pz = torch.tensor(float(initial_momentum[2]) / SCALE, dtype=torch.float32,
                      requires_grad=True, device=device)

    if optimizer_type == 'adam':
        optimizer = torch.optim.Adam([px, py, pz], lr=learning_rate)
    else:
        optimizer = torch.optim.SGD([px, py, pz], lr=learning_rate)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_iterations, eta_min=lr_min
    )

    # Compute and record the starting image/loss with no grad
    with torch.no_grad():
        init_img = generator(px.item() * SCALE, py.item() * SCALE, pz.item() * SCALE)
        init_loss = emd_loss_with_gradients(init_img, target_img).item()

    img_path = [init_img.cpu()]
    dist_path = [init_loss]
    mom_path = [(px.item() * SCALE, py.item() * SCALE, pz.item() * SCALE)]
    explore_path = [False]
    lr_path = []

    best_loss = init_loss
    best_momentum = mom_path[0]

    if verbose:
        print(f"Initial momentum: ({px.item()*SCALE:.2f}, {py.item()*SCALE:.2f}, {pz.item()*SCALE:.2f})")
        print(f"Initial EMD loss: {init_loss:.6f}")
        print(f"Starting SGD ({optimizer_type.upper()}, lr={learning_rate})...")
        print("=" * 70)

    for iteration in range(n_iterations):
        current_lr = optimizer.param_groups[0]['lr']
        if current_lr < lr_min:
            for g in optimizer.param_groups:
                g['lr'] = lr_min
            current_lr = lr_min


        # Forward pass with gradients
        optimizer.zero_grad()
        if avg_grad:
            batch_imgs = generator(px * SCALE, py * SCALE, pz * SCALE, batch_size=avg_grad_batch_size)
            losses = torch.stack([
                emd_loss_with_gradients(batch_imgs[i], target_img)
                for i in range(avg_grad_batch_size)
            ])
            losses.mean().backward()
            best_idx = losses.detach().argmin().item()
            generated_img = batch_imgs[best_idx].detach().cpu()
            current_loss = losses[best_idx].item()
        else:
            generated_img = generator(px * SCALE, py * SCALE, pz * SCALE, fixed_z=fixed_z)
            loss = emd_loss_with_gradients(generated_img, target_img)
            loss.backward()
            current_loss = loss.item()

        # Gradient clipping
        grad_norm = torch.sqrt(
            sum(p.grad.data.norm() ** 2 for p in [px, py, pz] if p.grad is not None)
        ).item()
        if grad_norm > gradient_clip:
            scale = gradient_clip / grad_norm
            for p in [px, py, pz]:
                if p.grad is not None:
                    p.grad.data.mul_(scale)

        optimizer.step()
        scheduler.step()
        current_mom = (px.item() * SCALE, py.item() * SCALE, pz.item() * SCALE)

        if current_loss < best_loss:
            best_loss = current_loss
            best_momentum = current_mom

        img_path.append(generated_img if avg_grad else generated_img.detach().cpu())
        dist_path.append(current_loss)
        mom_path.append(current_mom)
        explore_path.append(False)
        lr_path.append(current_lr)

        if verbose and ((iteration + 1) % 10 == 0 or iteration == 0):
            print(f"Iter {iteration + 1:3d}: Loss={current_loss:.6f} | "
                  f"Best={best_loss:.6f} | LR={current_lr:.4f} | "
                  f"|grad|={grad_norm:.3f}")

        if best_loss < min_distance:
            if verbose:
                print(f"\nConverged at iteration {iteration + 1} "
                      f"(loss {best_loss:.6f} < {min_distance})")
            break

    if verbose:
        print("=" * 70)
        print(f"SGD complete.  Best loss: {best_loss:.6f}")
        print(f"Best momentum: ({best_momentum[0]:.2f}, {best_momentum[1]:.2f}, {best_momentum[2]:.2f})")

    return img_path, dist_path, mom_path, explore_path, lr_path


# ── SGD optimizer (double track) ───────────────────────────────────────────────

def run_sgd_double(
    generator,
    target_img,
    initial_momentum_1,
    initial_momentum_2,
    n_iterations=100,
    learning_rate=1.0,
    lr_min=0.5,
    gradient_clip=50.0,
    min_distance=0.001,
    optimizer_type='adam',
    avg_grad=False,
    avg_grad_batch_size=32,
    fixed_z=False,
    device='cuda',
    verbose=True,
):
    """
    Gradient descent on two superimposed tracks.

    The target image was built as event1['image'] + event2['image'], so in
    the forward pass we generate one image per momentum and add them before
    computing EMD loss.  Both tracks' parameters live in a single Adam
    optimizer; gradients propagate independently through each LDM call.

    Gradient flow
    -------------
    Let g1 = generator(p1) and g2 = generator(p2).
    The combined image is  G = g1 + g2.
    The loss is            L = EMD(G, target).

    By the chain rule:
        dL/dp1 = (dL/dG) · (dG/dg1) · (dg1/dp1)
               = (dL/dG) · 1         · (dg1/dp1)

        dL/dp2 = (dL/dG) · (dG/dg2) · (dg2/dp2)
               = (dL/dG) · 1         · (dg2/dp2)

    Because the addition is a straight passthrough (gradient = 1 for each
    branch), both tracks see the *same* upstream signal dL/dG but the
    downstream Jacobians dg1/dp1 and dg2/dp2 come from entirely separate
    DDIM rollouts, so the parameter updates are decoupled — each momentum
    triple only moves according to how its own generated image contributed
    to the mismatch with the target.

    Returns
    -------
    img_path   : list of combined (gen1 + gen2) image tensors, one per step
    dist_path  : list of float EMD losses
    mom_path   : list of ((px1,py1,pz1), (px2,py2,pz2)) tuples
    explore_path : list of bool (always False)
    lr_path    : list of float learning rates
    """
    target_img = target_img.to(device)

    SCALE = 500.0
    # Six independent learnable scalars — track 1
    px1 = torch.tensor(float(initial_momentum_1[0]) / SCALE, dtype=torch.float32,
                       requires_grad=True, device=device)
    py1 = torch.tensor(float(initial_momentum_1[1]) / SCALE, dtype=torch.float32,
                       requires_grad=True, device=device)
    pz1 = torch.tensor(float(initial_momentum_1[2]) / SCALE, dtype=torch.float32,
                       requires_grad=True, device=device)

    # Track 2
    px2 = torch.tensor(float(initial_momentum_2[0]) / SCALE, dtype=torch.float32,
                       requires_grad=True, device=device)
    py2 = torch.tensor(float(initial_momentum_2[1]) / SCALE, dtype=torch.float32,
                       requires_grad=True, device=device)
    pz2 = torch.tensor(float(initial_momentum_2[2]) / SCALE, dtype=torch.float32,
                       requires_grad=True, device=device)

    params1 = [px1, py1, pz1]
    params2 = [px2, py2, pz2]

    if optimizer_type == 'adam':
        optimizer1 = torch.optim.Adam(params1, lr=learning_rate)
        optimizer2 = torch.optim.Adam(params2, lr=learning_rate)
    else:
        optimizer1 = torch.optim.SGD(params1, lr=learning_rate)
        optimizer2 = torch.optim.SGD(params2, lr=learning_rate)

    scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer1, T_max=n_iterations, eta_min=lr_min
    )
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer2, T_max=n_iterations, eta_min=lr_min
    )

    # Record starting state (no grad)
    with torch.no_grad():
        init_img = (generator(px1.item() * SCALE, py1.item() * SCALE, pz1.item() * SCALE) +
                    generator(px2.item() * SCALE, py2.item() * SCALE, pz2.item() * SCALE))
        init_loss = emd_loss_with_gradients(init_img, target_img).item()

    img_path = [init_img.cpu()]
    dist_path = [init_loss]
    mom_path = [((px1.item() * SCALE, py1.item() * SCALE, pz1.item() * SCALE),
                 (px2.item() * SCALE, py2.item() * SCALE, pz2.item() * SCALE))]
    explore_path = [False]
    lr_path = []

    best_loss = init_loss
    best_momenta = mom_path[0]

    if verbose:
        print(f"Track 1 init: ({px1.item()*SCALE:.2f}, {py1.item()*SCALE:.2f}, {pz1.item()*SCALE:.2f})")
        print(f"Track 2 init: ({px2.item()*SCALE:.2f}, {py2.item()*SCALE:.2f}, {pz2.item()*SCALE:.2f})")
        print(f"Initial combined EMD loss: {init_loss:.6f}")
        print(f"Starting double-track SGD ({optimizer_type.upper()}, lr={learning_rate})...")
        print("=" * 70)

    for iteration in range(n_iterations):
        for opt in (optimizer1, optimizer2):
            if opt.param_groups[0]['lr'] < lr_min:
                for g in opt.param_groups:
                    g['lr'] = lr_min
        current_lr = optimizer1.param_groups[0]['lr']

        optimizer1.zero_grad()
        optimizer2.zero_grad()

        if avg_grad:
            batch1 = generator(px1 * SCALE, py1 * SCALE, pz1 * SCALE, batch_size=avg_grad_batch_size)
            batch2 = generator(px2 * SCALE, py2 * SCALE, pz2 * SCALE, batch_size=avg_grad_batch_size)
            losses = torch.stack([
                emd_loss_with_gradients(batch1[i] + batch2[i], target_img)
                for i in range(avg_grad_batch_size)
            ])
            losses.mean().backward()
            best_idx = losses.detach().argmin().item()
            combined = (batch1[best_idx] + batch2[best_idx]).detach().cpu()
            current_loss = losses[best_idx].item()
        else:
            gen1 = generator(px1 * SCALE, py1 * SCALE, pz1 * SCALE, fixed_z=fixed_z)
            gen2 = generator(px2 * SCALE, py2 * SCALE, pz2 * SCALE, fixed_z=fixed_z)
            combined = gen1 + gen2
            loss = emd_loss_with_gradients(combined, target_img)
            loss.backward()
            current_loss = loss.item()

        # Clip each track's gradient independently so neither dominates
        for track_params in (params1, params2):
            grad_norm = torch.sqrt(
                sum(p.grad.data.norm() ** 2 for p in track_params if p.grad is not None)
            ).item()
            if grad_norm > gradient_clip:
                scale = gradient_clip / grad_norm
                for p in track_params:
                    if p.grad is not None:
                        p.grad.data.mul_(scale)

        optimizer1.step()
        optimizer2.step()
        scheduler1.step()
        scheduler2.step()

        current_mom = ((px1.item() * SCALE, py1.item() * SCALE, pz1.item() * SCALE),
                       (px2.item() * SCALE, py2.item() * SCALE, pz2.item() * SCALE))

        if current_loss < best_loss:
            best_loss = current_loss
            best_momenta = current_mom

        img_path.append(combined if avg_grad else combined.detach().cpu())
        dist_path.append(current_loss)
        mom_path.append(current_mom)
        explore_path.append(False)
        lr_path.append(current_lr)

        if verbose and ((iteration + 1) % 10 == 0 or iteration == 0):
            g1_norm = torch.sqrt(sum(p.grad.data.norm() ** 2
                                     for p in [px1, py1, pz1] if p.grad is not None)).item() \
                      if px1.grad is not None else 0.0
            g2_norm = torch.sqrt(sum(p.grad.data.norm() ** 2
                                     for p in [px2, py2, pz2] if p.grad is not None)).item() \
                      if px2.grad is not None else 0.0
            print(f"Iter {iteration + 1:3d}: Loss={current_loss:.6f} | Best={best_loss:.6f} | "
                  f"LR={current_lr:.4f} | |grad1|={g1_norm:.3f} |grad2|={g2_norm:.3f}")

        if best_loss < min_distance:
            if verbose:
                print(f"\nConverged at iteration {iteration + 1} "
                      f"(loss {best_loss:.6f} < {min_distance})")
            break

    if verbose:
        print("=" * 70)
        print(f"Double-track SGD complete.  Best loss: {best_loss:.6f}")
        m1, m2 = best_momenta
        print(f"Best track 1: ({m1[0]:.2f}, {m1[1]:.2f}, {m1[2]:.2f})")
        print(f"Best track 2: ({m2[0]:.2f}, {m2[1]:.2f}, {m2[2]:.2f})")

    return img_path, dist_path, mom_path, explore_path, lr_path


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    start_time = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ── Load double-track target image ─────────────────────────────────────────
    # Mirrors USE_DOUBLE_TRACK = True in run_mcmc.py:
    #   raw_img = co['event1']['image'] + co['event2']['image']
    PAIRS_PATH = "/n/home11/zimani/proton64_analysis/double_momentum/angle_separated_pairs_with_emd.npy"
    colinear = np.load(PAIRS_PATH, allow_pickle=True)

    # desired_angle = 11.1
    # desired_angle = 16.0
    desired_angle = 60.8
    
    event1_img = event2_img = truth_mom_1 = truth_mom_2 = None
    for co in colinear:
        if np.abs(co['separation'] - desired_angle) < 0.1:
            print(f"Using event pair with separation {co['separation']:.2f} deg")
            event1_img = co['event1']['image'].astype(np.float32)
            event2_img = co['event2']['image'].astype(np.float32)
            # Ground-truth momenta if stored in the pair dict
            truth_mom_1 = tuple(co['event1'].get('momentum', (0., 0., 0.)))
            truth_mom_2 = tuple(co['event2'].get('momentum', (0., 0., 0.)))
            break

    if event1_img is None:
        raise RuntimeError(f"No pair found with separation ≈ {desired_angle} deg in {PAIRS_PATH}")

    raw_img = event1_img + event2_img
    target_img = torch.tensor(raw_img, dtype=torch.float32).to(device)
    print(f"Target image shape: {raw_img.shape}")
    print(f"Truth mom 1: {truth_mom_1}")
    print(f"Truth mom 2: {truth_mom_2}")

    # ── Initial momentum estimates ─────────────────────────────────────────────
    # Reco model is trained for single tracks; run it on each individual image.
    use_reco = False
    if use_reco:
        reco_model = load_reco_model(device)
        init_mom_1 = reco_predict(reco_model, event1_img, device)
        init_mom_2 = reco_predict(reco_model, event2_img, device)
        print(f"Reco track 1: ({init_mom_1[0]:.1f}, {init_mom_1[1]:.1f}, {init_mom_1[2]:.1f})")
        print(f"Reco track 2: ({init_mom_2[0]:.1f}, {init_mom_2[1]:.1f}, {init_mom_2[2]:.1f})")
    else:
        rng = np.random.default_rng()
        while True:
            p1 = rng.uniform(-300, 300, size=3)
            if 100 <= np.linalg.norm(p1) <= 500:
                break
        while True:
            p2 = rng.uniform(-300, 300, size=3)
            if 100 <= np.linalg.norm(p2) <= 500:
                break
        init_mom_1 = tuple(p1.tolist())
        init_mom_2 = tuple(p2.tolist())
        print(f"Random init track 1: ({init_mom_1[0]:.1f}, {init_mom_1[1]:.1f}, {init_mom_1[2]:.1f})  |p|={np.linalg.norm(p1):.1f}")
        print(f"Random init track 2: ({init_mom_2[0]:.1f}, {init_mom_2[1]:.1f}, {init_mom_2[2]:.1f})  |p|={np.linalg.norm(p2):.1f}")

    # ── Load LDM ───────────────────────────────────────────────────────────────
    CONFIG_PATH = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
    CHECKPOINT_PATH = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"

    print("\nLoading LDM...")
    config = OmegaConf.load(CONFIG_PATH)
    pl_sd = torch.load(CHECKPOINT_PATH, map_location="cpu")
    ldm = instantiate_from_config(config.model)
    ldm.load_state_dict(pl_sd["state_dict"], strict=False)
    ldm.to(device).eval()
    print("LDM loaded.\n")

    generator = DifferentiableLDMGenerator(
        ldm, device=str(device),
        ddim_steps_standard=50,
        ddim_steps_gradient=10,
    )

    # ── Run double-track SGD ───────────────────────────────────────────────────
    img_path, dist_path, mom_path, explore_path, lr_path = run_sgd_double(
        generator=generator,
        target_img=target_img,
        initial_momentum_1=init_mom_1,
        initial_momentum_2=init_mom_2,
        n_iterations=39,
        learning_rate=0.1,   
        lr_min=0.0001,        
        gradient_clip=1.0,
        min_distance=0.05,
        optimizer_type='SGD',
        avg_grad=True,
        avg_grad_batch_size=16,
        fixed_z=False,
        device=str(device),
        verbose=True,
    )

    output_folder = "60deg_avg16_sgd"

    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed:.2f}s  ({elapsed / len(img_path):.2f}s per step)")

    # ── Save outputs ───────────────────────────────────────────────────────────
    data_dir = os.path.join("sgd_2x_results", output_folder, "data_files")
    plot_dir = os.path.join("sgd_2x_results", output_folder, "plots")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    torch.save(torch.stack(img_path), os.path.join(data_dir, "img_path.pt"))
    np.save(os.path.join(data_dir, "mom_path.npy"),   np.array(mom_path))
    np.save(os.path.join(data_dir, "dist_path.npy"),  np.array(dist_path))
    np.save(os.path.join(data_dir, "std_path.npy"),   np.array(lr_path))
    np.save(os.path.join(data_dir, "target_img.npy"), raw_img)
    np.save(os.path.join(data_dir, "truth_mom_pair.npy"),
            np.array([truth_mom_1, truth_mom_2]))
    print(f"Outputs saved to {data_dir}/")

    print("DONE")

    # ── Generate plots ─────────────────────────────────────────────────────────
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from plot_2x_sgd import (
        plot_sgd_images, create_sgd_gif, plot_sgd_results, plot_initial_final,
    )

    truth_mom_pair = (truth_mom_1, truth_mom_2)

    plot_sgd_images(
        img_path, dist_path, mom_path, lr_path, truth_mom_pair,
        save_path=os.path.join(plot_dir, 'sgd_images.png'),
        n_cols=5,
    )
    create_sgd_gif(
        img_path, dist_path, mom_path, lr_path, truth_mom_pair,
        save_path=os.path.join(plot_dir, 'sgd_evolution.gif'),
        fps=4, stride=1,
    )
    plot_sgd_results(dist_path, mom_path, truth_mom_pair, save_dir=plot_dir)
    plot_initial_final(
        img_path, dist_path, mom_path,
        target_img=torch.tensor(raw_img),
        truth_mom=truth_mom_pair,
        save_path=os.path.join(plot_dir, 'initial_final.png'),
    )
    print(f"All plots saved to {plot_dir}/")
