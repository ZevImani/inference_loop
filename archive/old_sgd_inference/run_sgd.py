import numpy as np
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


# ── SGD optimizer ──────────────────────────────────────────────────────────────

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
    avg_grad_batch_size=16,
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

    # Learnable parameters in normalized space (generator divides by 500 internally,
    # so optimizing raw MeV values shrinks gradients by 1/500).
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
            # Generate batch in one forward pass; all connected via shared conditioning.
            batch_imgs = generator(px * SCALE, py * SCALE, pz * SCALE, batch_size=avg_grad_batch_size)  # [B, H, W]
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

        img_path.append(generated_img.detach().cpu())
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
        print(f"Best momentum: ({best_momentum[0]:.2f}, {best_momentum[1]:.2f}, {best_momentum[2]:.2f})")  # already in MeV

    return img_path, dist_path, mom_path, explore_path, lr_path


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    start_time = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ── Input mode ─────────────────────────────────────────────────────────────
    # Set True to test the single-track hypothesis on a colinear double-track image.
    # The target image is event1+event2, but the optimizer only fits one track.
    USE_DOUBLE_TRACK_INPUT = True
    
    # desired_angle = 11.1
    desired_angle = 16.0 
    # desired_angle = 60.8

    if USE_DOUBLE_TRACK_INPUT:
        PAIRS_PATH = "/n/home11/zimani/proton64_analysis/double_momentum/angle_separated_pairs_with_emd.npy"
        colinear = np.load(PAIRS_PATH, allow_pickle=True)
        event1_img = event2_img = truth_mom_1 = truth_mom_2 = None
        for co in colinear:
            if np.abs(co['separation'] - desired_angle) < 0.1:
                print(f"Using event pair with separation {co['separation']:.2f} deg")
                event1_img = co['event1']['image'].astype(np.float32)
                event2_img = co['event2']['image'].astype(np.float32)
                truth_mom_1 = tuple(co['event1'].get('momentum', (0., 0., 0.)))
                truth_mom_2 = tuple(co['event2'].get('momentum', (0., 0., 0.)))
                break
        if event1_img is None:
            raise RuntimeError(f"No pair found with separation ≈ {desired_angle} deg in {PAIRS_PATH}")
        raw_img = event1_img + event2_img
        truth_mom = (truth_mom_1, truth_mom_2)
        print(f"Double-track input: truth 1={truth_mom_1}, truth 2={truth_mom_2}")
    else:
        # Load sample 4
        init_img_path = "/n/home11/zimani/proton64_analysis/single_event_samples/sample4.npy"
        raw_img = np.load(init_img_path, allow_pickle=True).item()['image']
        truth_mom = (-391.2, -99.7, -217.9)
        truth_mom_1 = truth_mom_2 = None
        print("Target image loaded:", init_img_path)
        print("True momentum:", truth_mom)

    # Load sample 1
    # init_img_path = "test_data/sample1.npy"
    # raw_img = np.load(init_img_path).astype(np.float32)
    # target_img = torch.tensor(raw_img, dtype=torch.float32).to(device)
    # truth_mom = (314.0, -126.4, 249.1) 



    target_img = torch.tensor(raw_img, dtype=torch.float32).to(device)

    use_reco = False
    if use_reco:
        reco_model = load_reco_model(device)
        init_mom = reco_predict(reco_model, raw_img, device)
        print(f"Reco model prediction: ({init_mom[0]:.1f}, {init_mom[1]:.1f}, {init_mom[2]:.1f})")
    else:
        rng = np.random.default_rng()
        while True:
            p = rng.uniform(-300, 300, size=3)
            mag = np.linalg.norm(p)
            if 100 <= mag <= 500:
                break
        init_mom = tuple(p.tolist())
        print(f"Initial momentum: ({init_mom[0]:.1f}, {init_mom[1]:.1f}, {init_mom[2]:.1f})  |p|={mag:.1f}")

    # Load LDM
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

    img_path, dist_path, mom_path, explore_path, lr_path = run_sgd(
        generator=generator,
        target_img=target_img,
        initial_momentum=init_mom,
        n_iterations=39,
        learning_rate=0.1,   # normalized space: 0.1 * 500 = 50 MeV steps
        # lr_decay=0.95, #depreicated?
        lr_min=0.001,        # normalized: 0.001 * 500 = 0.5 MeV
        gradient_clip=1.0,   # normalized space: clips grad norm to 1 → max step = lr*1 = 0.1 norm = 50 MeV
        min_distance=0.05,
        optimizer_type='SGD',
        avg_grad=True,
        avg_grad_batch_size=32,
        fixed_z=False,
        device=str(device),
        verbose=True,
    )

    output_folder = "16deg_avg32_sgd" if USE_DOUBLE_TRACK_INPUT else "sample4_avg32_sgd"

    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed:.2f}s  ({elapsed / len(img_path):.2f}s per step)")

    data_dir = os.path.join("sgd_results", output_folder, "data_files")
    plot_dir = os.path.join("sgd_results", output_folder, "plots")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    torch.save(torch.stack(img_path), os.path.join(data_dir, "img_path.pt"))
    np.save(os.path.join(data_dir, "mom_path.npy"),   np.array(mom_path))
    np.save(os.path.join(data_dir, "dist_path.npy"),  np.array(dist_path))
    np.save(os.path.join(data_dir, "std_path.npy"),   np.array(lr_path))
    np.save(os.path.join(data_dir, "target_img.npy"), raw_img)
    if USE_DOUBLE_TRACK_INPUT:
        np.save(os.path.join(data_dir, "truth_mom_pair.npy"),
                np.array([truth_mom_1, truth_mom_2]))
    print(f"Outputs saved to {data_dir}/")

    from plot_sgd import plot_sgd_images, create_sgd_gif, plot_sgd_results, plot_initial_final

    plot_sgd_images(
        img_path, dist_path, mom_path, lr_path, truth_mom,
        save_path=os.path.join(plot_dir, 'sgd_images.png'),
        n_cols=5,
    )
    create_sgd_gif(
        img_path, dist_path, mom_path, lr_path, truth_mom,
        save_path=os.path.join(plot_dir, 'sgd_evolution.gif'),
        fps=4,
        stride=1,
    )
    plot_sgd_results(
        dist_path, mom_path, truth_mom,
        save_dir=plot_dir,
    )
    plot_initial_final(
        img_path, dist_path, mom_path,
        target_img=raw_img,
        truth_mom=truth_mom,
        save_path=os.path.join(plot_dir, 'initial_final.png'),
    )

    print("DONE PLOTTING")
