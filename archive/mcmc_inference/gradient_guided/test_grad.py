"""
Gradient Test: Single-Step DDIM + EMD Loss
===========================================
Verifies that gradients flow correctly from EMD loss back to input momentum.

Usage:
    python test_gradients.py
    python test_gradients.py --device cpu
    python test_gradients.py --t_frac 0.6
    python test_gradients.py --skip_diag   # skip trace, go straight to tests
"""

import sys
import torch
import numpy as np
import argparse

sys.path.append('/n/home11/zimani/reco_model/')
sys.path.append("/n/home11/zimani/latent-diffusion")

from omegaconf import OmegaConf
from ldm.util import instantiate_from_config
from geomloss import SamplesLoss

CONFIG_PATH    = "/n/home11/zimani/latent-diffusion/configs/latent-diffusion/protons64-ldm-kl.yaml"
CKPT_PATH      = "/n/holystore01/LABS/iaifi_lab/Users/zimani/ldm_ckpts/protons64_cLDM/epoch=000075.ckpt"
BACKGROUND_THR = 5e-2

# ─────────────────────────────────────────────────────────────────────────────
# Core helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_model(device):
    print("Loading model...")
    config = OmegaConf.load(CONFIG_PATH)
    sd = torch.load(CKPT_PATH, map_location="cpu")["state_dict"]
    model = instantiate_from_config(config.model)
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    print("  Model loaded\n")
    return model


def decode_first_stage_with_grad(model, z):
    """
    Drop-in replacement for model.decode_first_stage() that preserves gradients.

    LDM's decode_first_stage() is decorated with @torch.no_grad(), which
    silently cuts the computational graph. This calls the underlying VAE
    decoder directly, keeping gradients alive.
    """
    z_scaled = z / model.scale_factor
    return model.first_stage_model.decode(z_scaled)


def single_step_generate(model, px, py, pz, t_frac=0.8, device="cuda"):
    """Single-step DDIM generation with full gradient path."""
    momentum = torch.stack([px, py, pz]).unsqueeze(0) / 500.0   # [1, 3]
    cond = model.get_learned_conditioning(momentum)

    shape = [model.model.diffusion_model.in_channels,
             model.model.diffusion_model.image_size,
             model.model.diffusion_model.image_size]

    t_idx = int(t_frac * (model.num_timesteps - 1))
    t     = torch.tensor([t_idx], dtype=torch.long, device=device)

    # Fixed noise — deterministic, outside the gradient path
    seed = int(cond.detach().sum().item() * 1000) % (2 ** 32)
    torch.manual_seed(seed)
    z_noisy = torch.randn([1] + shape, device=device)

    alpha   = model.alphas_cumprod[t_idx]
    eps     = model.apply_model(z_noisy, t, cond)                # grad flows here
    pred_x0 = (z_noisy - (1 - alpha).sqrt() * eps) / alpha.sqrt()

    img = decode_first_stage_with_grad(model, pred_x0).squeeze()
    return torch.nn.functional.relu(img - BACKGROUND_THR)        # differentiable threshold


def emd_loss(gen_img, tgt_img, blur=0.01):
    """
    Sinkhorn EMD between two 2D energy images.

    IMPORTANT: We index into gen_img at positions determined by tgt_img (fixed),
    NOT from torch.nonzero(gen_img). Using gen_img's own nonzero positions would
    call a non-differentiable op on the gradient-carrying tensor and break the graph.
    """
    if gen_img.ndim > 2:
        gen_img = gen_img.squeeze()
    if tgt_img.ndim > 2:
        tgt_img = tgt_img.squeeze()

    # Positions from the fixed target (no grad needed)
    tgt_pos = torch.nonzero(tgt_img.detach(), as_tuple=False).float()

    if len(tgt_pos) == 0:
        return torch.tensor(0.0, device=gen_img.device, requires_grad=True)

    # Sample gen_img at those positions — preserves gradients via normal indexing
    gen_w = gen_img[tgt_pos[:, 0].long(), tgt_pos[:, 1].long()]
    tgt_w = tgt_img[tgt_pos[:, 0].long(), tgt_pos[:, 1].long()].detach()

    # Normalize
    gen_w = gen_w / (gen_w.sum() + 1e-8)
    tgt_w = tgt_w / (tgt_w.sum() + 1e-8)

    return SamplesLoss("sinkhorn", p=1, blur=blur)(gen_w, tgt_pos, tgt_w, tgt_pos)


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostic: find exactly where the graph breaks
# ─────────────────────────────────────────────────────────────────────────────

def diagnose_graph(model, device, t_frac):
    """Step through the pipeline and report where grad_fn disappears."""
    print("=" * 60)
    print("DIAGNOSTIC: Tracing grad_fn through pipeline")
    print("=" * 60)

    px = torch.tensor(100.0, dtype=torch.float32, requires_grad=True, device=device)
    py = torch.tensor(-50.0, dtype=torch.float32, requires_grad=True, device=device)
    pz = torch.tensor(200.0, dtype=torch.float32, requires_grad=True, device=device)

    def check(tensor, name):
        ok   = tensor.grad_fn is not None or tensor.requires_grad
        gfn  = str(tensor.grad_fn)[:40] if tensor.grad_fn else "None"
        mark = "OK " if ok else "BROKEN <<<"
        print(f"  {name:45s} {gfn:40s} {mark}")
        return ok

    momentum = torch.stack([px, py, pz]).unsqueeze(0) / 500.0
    check(momentum, "momentum")

    cond = model.get_learned_conditioning(momentum)
    check(cond, "conditioning")

    shape = [model.model.diffusion_model.in_channels,
             model.model.diffusion_model.image_size,
             model.model.diffusion_model.image_size]
    t_idx = int(t_frac * (model.num_timesteps - 1))
    t     = torch.tensor([t_idx], dtype=torch.long, device=device)
    seed  = int(cond.detach().sum().item() * 1000) % (2**32)
    torch.manual_seed(seed)
    z_noisy = torch.randn([1] + shape, device=device)

    eps = model.apply_model(z_noisy, t, cond)
    check(eps, "eps  (apply_model)")

    alpha   = model.alphas_cumprod[t_idx]
    pred_x0 = (z_noisy - (1 - alpha).sqrt() * eps) / alpha.sqrt()
    check(pred_x0, "pred_x0  (DDIM formula)")

    print("\n  -- model.decode_first_stage() [likely wrapped in no_grad] --")
    try:
        with torch.enable_grad():
            dec_wrapped = model.decode_first_stage(pred_x0)
        check(dec_wrapped, "decoded (decode_first_stage)")
    except Exception as e:
        print(f"  decode_first_stage raised: {e}")

    print("\n  -- decode_first_stage_with_grad() [direct VAE call] --")
    dec_direct = decode_first_stage_with_grad(model, pred_x0)
    check(dec_direct, "decoded (direct VAE decode)")

    img  = torch.nn.functional.relu(dec_direct.squeeze() - BACKGROUND_THR)
    check(img, "image after relu threshold")

    print("\n  -- EMD loss --")
    with torch.no_grad():
        target = single_step_generate(model,
            torch.tensor(314.0, device=device),
            torch.tensor(-126.4, device=device),
            torch.tensor(249.1, device=device), t_frac, device)

    loss = emd_loss(img, target)
    check(loss, "EMD loss")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def fmt(v, w=10):
    return f"{v:>{w}.5f}"


def test_gradients_nonzero(model, device, t_frac):
    print("=" * 60)
    print("TEST 1: Gradient existence & magnitude")
    print("=" * 60)

    with torch.no_grad():
        target = single_step_generate(model,
            torch.tensor(314.0,  device=device),
            torch.tensor(-126.4, device=device),
            torch.tensor(249.1,  device=device), t_frac, device)

    px = torch.tensor(0.0, dtype=torch.float32, requires_grad=True, device=device)
    py = torch.tensor(0.0, dtype=torch.float32, requires_grad=True, device=device)
    pz = torch.tensor(0.0, dtype=torch.float32, requires_grad=True, device=device)

    gen  = single_step_generate(model, px, py, pz, t_frac, device)
    loss = emd_loss(gen, target)
    loss.backward()

    gx = px.grad.item() if px.grad is not None else None
    gy = py.grad.item() if py.grad is not None else None
    gz = pz.grad.item() if pz.grad is not None else None

    print(f"  Loss    : {loss.item():.6f}")
    print(f"  dL/dpx  : {fmt(gx) if gx is not None else '   None  FAIL'}")
    print(f"  dL/dpy  : {fmt(gy) if gy is not None else '   None  FAIL'}")
    print(f"  dL/dpz  : {fmt(gz) if gz is not None else '   None  FAIL'}")

    passed = all(g is not None and abs(g) > 1e-10 for g in [gx, gy, gz])
    print(f"\n  Result: {'PASS' if passed else 'FAIL'}\n")
    return passed


def test_gradient_direction(model, device, t_frac):
    print("=" * 60)
    print("TEST 2: Gradient direction (loss should decrease over 5 steps)")
    print("=" * 60)

    with torch.no_grad():
        target = single_step_generate(model,
            torch.tensor(314.0,  device=device),
            torch.tensor(-126.4, device=device),
            torch.tensor(249.1,  device=device), t_frac, device)

    lr, mom, losses = 5.0, [0.0, 0.0, 0.0], []

    for step in range(5):
        px = torch.tensor(mom[0], dtype=torch.float32, requires_grad=True, device=device)
        py = torch.tensor(mom[1], dtype=torch.float32, requires_grad=True, device=device)
        pz = torch.tensor(mom[2], dtype=torch.float32, requires_grad=True, device=device)

        loss = emd_loss(single_step_generate(model, px, py, pz, t_frac, device), target)
        loss.backward()
        losses.append(loss.item())

        gx = px.grad.item() if px.grad is not None else 0.0
        gy = py.grad.item() if py.grad is not None else 0.0
        gz = pz.grad.item() if pz.grad is not None else 0.0
        mom = [mom[0] - lr * gx, mom[1] - lr * gy, mom[2] - lr * gz]

        print(f"  Step {step+1}: loss={loss.item():.6f}  p=({mom[0]:7.2f}, {mom[1]:7.2f}, {mom[2]:7.2f})")

    passed = losses[-1] < losses[0]
    print(f"\n  Loss: {losses[0]:.6f} -> {losses[-1]:.6f}")
    print(f"  Result: {'PASS' if passed else 'FAIL'}\n")
    return passed


def test_finite_difference_check(model, device, t_frac, eps=5.0):
    print("=" * 60)
    print("TEST 3: Autograd vs finite difference (sign check)")
    print("=" * 60)

    with torch.no_grad():
        target = single_step_generate(model,
            torch.tensor(314.0,  device=device),
            torch.tensor(-126.4, device=device),
            torch.tensor(249.1,  device=device), t_frac, device)

    base = (150.0, -50.0, 100.0)

    # Autograd
    px = torch.tensor(base[0], dtype=torch.float32, requires_grad=True, device=device)
    py = torch.tensor(base[1], dtype=torch.float32, requires_grad=True, device=device)
    pz = torch.tensor(base[2], dtype=torch.float32, requires_grad=True, device=device)
    emd_loss(single_step_generate(model, px, py, pz, t_frac, device), target).backward()
    ag = [px.grad.item() if px.grad is not None else 0.0,
          py.grad.item() if py.grad is not None else 0.0,
          pz.grad.item() if pz.grad is not None else 0.0]

    # Finite difference
    fd = []
    for i in range(3):
        mp, mm = list(base), list(base)
        mp[i] += eps; mm[i] -= eps
        with torch.no_grad():
            lp = emd_loss(single_step_generate(model,
                torch.tensor(mp[0], device=device),
                torch.tensor(mp[1], device=device),
                torch.tensor(mp[2], device=device), t_frac, device), target).item()
            lm = emd_loss(single_step_generate(model,
                torch.tensor(mm[0], device=device),
                torch.tensor(mm[1], device=device),
                torch.tensor(mm[2], device=device), t_frac, device), target).item()
        fd.append((lp - lm) / (2 * eps))

    print(f"  {'':5s}  {'Autograd':>12s}  {'FiniteDiff':>12s}  Match")
    print(f"  {'-'*48}")
    sign_matches = []
    for name, a, f in zip(['dL/dpx', 'dL/dpy', 'dL/dpz'], ag, fd):
        match = np.sign(a) == np.sign(f) if abs(f) > 1e-8 else abs(a) < 1e-8
        sign_matches.append(match)
        print(f"  {name}   {fmt(a)}   {fmt(f)}   {'yes' if match else 'NO'}")

    n      = sum(sign_matches)
    passed = n >= 2
    print(f"\n  Result: {'PASS' if passed else 'FAIL'} ({n}/3 signs match)\n")
    return passed


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',    default='cuda')
    parser.add_argument('--t_frac',   type=float, default=0.8,
                        help='Noise fraction for single-step DDIM (0.6-0.9)')
    parser.add_argument('--skip_diag', action='store_true',
                        help='Skip the diagnostic trace and go straight to tests')
    args = parser.parse_args()

    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = 'cpu'

    model = load_model(device)
    print(f"t_frac={args.t_frac}  device={device}\n")

    if not args.skip_diag:
        diagnose_graph(model, device, args.t_frac)

    r1 = test_gradients_nonzero(model,       device, args.t_frac)
    r2 = test_gradient_direction(model,      device, args.t_frac) if r1 else False
    r3 = test_finite_difference_check(model, device, args.t_frac) if r1 else False

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Test 1 — Gradients exist & non-zero : {'PASS' if r1 else 'FAIL'}")
    print(f"  Test 2 — Loss decreases with steps  : {'PASS' if r2 else 'FAIL' if r1 else 'SKIP'}")
    print(f"  Test 3 — Autograd ~ finite diff     : {'PASS' if r3 else 'FAIL' if r1 else 'SKIP'}")
    print(f"\n  {sum([r1, r2, r3])}/3 passed")


if __name__ == "__main__":
    main()