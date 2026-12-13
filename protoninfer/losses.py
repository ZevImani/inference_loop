"""Image-space losses between generated and target detector images, plus a name registry."""
import functools

import torch
from geomloss import SamplesLoss


_cost_matrix_cache: dict = {}


def _get_cost_matrix(H, W, device):
    """Build and cache the pairwise L2-distance cost matrix over pixel coordinates."""
    key = (H, W, str(device))
    if key not in _cost_matrix_cache:
        with torch.no_grad():
            ys = torch.arange(H, dtype=torch.float32, device=device)
            xs = torch.arange(W, dtype=torch.float32, device=device)
            gy, gx = torch.meshgrid(ys, xs, indexing='ij')
            pos = torch.stack([gy.flatten(), gx.flatten()], dim=1)  # [N, 2]
            diff = pos.unsqueeze(0) - pos.unsqueeze(1)              # [N, N, 2]
            _cost_matrix_cache[key] = (diff ** 2).sum(-1).sqrt()    # [N, N]
    return _cost_matrix_cache[key]


def _prepare_distributions(generated_img, target_img):
    """Flatten images into normalized weight vectors over a shared pixel coordinate grid."""
    if generated_img.ndim > 2:
        generated_img = generated_img.squeeze()
    if target_img.ndim > 2:
        target_img = target_img.squeeze()

    H, W = generated_img.shape
    tgt_sum = target_img.detach().sum()

    ys = torch.arange(H, dtype=torch.float32, device=generated_img.device)
    xs = torch.arange(W, dtype=torch.float32, device=generated_img.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    all_pos = torch.stack([grid_y.flatten(), grid_x.flatten()], dim=1)  # [H*W, 2]

    gen_w = generated_img.flatten() / (generated_img.flatten().sum() + 1e-8)
    tgt_w = target_img.flatten().detach() / (tgt_sum + 1e-8)

    return gen_w, tgt_w, all_pos, tgt_sum


def emd_loss_with_gradients(generated_img, target_img, reg=0.01):
    """
    Sinkhorn EMD (Wasserstein-1) via geomloss SamplesLoss, maintaining gradients
    through generated_img.

    Both images are treated as weighted distributions over a shared pixel
    coordinate grid.  Every pixel's intensity is a weight, so gradients reach
    all pixels — including currently-dark ones that should be lit — giving the
    optimizer a full spatial signal rather than only an intensity signal at
    already-nonzero locations.

    Uses geomloss rather than ot.sinkhorn2 because POT's sinkhorn2 does not
    reliably propagate autograd gradients through the distribution weights.

    Parameters
    ----------
    reg : float — entropic regularisation (geomloss `blur`); default 0.01
    """
    if generated_img.ndim > 2:
        generated_img = generated_img.squeeze()
    if target_img.ndim > 2:
        target_img = target_img.squeeze()

    tgt_sum = target_img.detach().sum()
    if tgt_sum == 0:
        return torch.tensor(0.0, device=generated_img.device, requires_grad=True)

    gen_w, tgt_w, all_pos, _ = _prepare_distributions(generated_img, target_img)
    return SamplesLoss("sinkhorn", p=1, blur=reg)(gen_w, all_pos, tgt_w, all_pos)


def unbalanced_emd_loss(generated_img, target_img, blur=0.05, reach=0.5):
    """
    Unbalanced Sinkhorn W1 via geomloss SamplesLoss with a finite reach.

    Total mass need not be conserved: besides transport, the loss pays a KL
    penalty rho * KL on the marginals for mass created or destroyed, with
    rho = reach**p = reach (p = 1).  reach is a length in pixels: destroying a
    unit of mass costs about rho, so mass that would have to move much farther
    than reach is destroyed and recreated instead of transported.  reach sets
    the largest displacement still treated as transport; for equal masses,
    reach -> inf recovers balanced Sinkhorn W1.  The default reach = 0.5 px is
    kept from earlier runs: at that value almost nothing is transported and the
    loss acts as a smoothed per-pixel mass comparison.

    Both images are divided by the target's total mass (target -> unit mass,
    generated image keeps its mass ratio), so the value does not depend on the
    intensity units and total-energy differences still contribute.

    Uses geomloss rather than ot.unbalanced.sinkhorn_unbalanced2 because POT's
    implementation does not reliably propagate autograd gradients.  POT's reg_m
    is rho itself and its cost is whatever matrix is passed in (ot.dist defaults
    to squared Euclidean), so POT matches this loss only with a Euclidean cost
    in pixels and reg_m = reach.

    Parameters
    ----------
    blur  : float — entropic blur in pixels (geomloss `blur`); default 0.05
    reach : float — mass-relaxation length in pixels (geomloss `reach`); default 0.5
    """
    if generated_img.ndim > 2:
        generated_img = generated_img.squeeze()
    if target_img.ndim > 2:
        target_img = target_img.squeeze()

    tgt_sum = target_img.detach().sum()
    if tgt_sum == 0:
        return torch.tensor(0.0, device=generated_img.device, requires_grad=True)

    H, W = generated_img.shape
    ys = torch.arange(H, dtype=torch.float32, device=generated_img.device)
    xs = torch.arange(W, dtype=torch.float32, device=generated_img.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    all_pos = torch.stack([grid_y.flatten(), grid_x.flatten()], dim=1)

    gen_w = generated_img.flatten().clamp(min=0) / tgt_sum
    tgt_w = target_img.flatten().detach().clamp(min=0) / tgt_sum

    return SamplesLoss("sinkhorn", p=1, blur=blur, reach=reach)(gen_w, all_pos, tgt_w, all_pos)


def wasserstein2_loss(generated_img, target_img, blur=0.01):
    """
    Sinkhorn Wasserstein-2 loss (p=2).

    Penalizes large spatial displacements more severely than W1, which can
    produce stronger gradients when the generated and target distributions are
    far apart, but may be less stable near convergence.
    """
    if generated_img.ndim > 2:
        generated_img = generated_img.squeeze()
    if target_img.ndim > 2:
        target_img = target_img.squeeze()

    tgt_sum = target_img.detach().sum()
    if tgt_sum == 0:
        return torch.tensor(0.0, device=generated_img.device, requires_grad=True)

    gen_w, tgt_w, all_pos, _ = _prepare_distributions(generated_img, target_img)
    return SamplesLoss("sinkhorn", p=2, blur=blur)(gen_w, all_pos, tgt_w, all_pos)


def energy_distance_loss(generated_img, target_img):
    """
    Energy distance via geomloss.

    An unregularized, scale-free divergence that does not require a blur
    parameter.  Tends to produce sparse, mode-seeking gradients.
    """
    if generated_img.ndim > 2:
        generated_img = generated_img.squeeze()
    if target_img.ndim > 2:
        target_img = target_img.squeeze()

    tgt_sum = target_img.detach().sum()
    if tgt_sum == 0:
        return torch.tensor(0.0, device=generated_img.device, requires_grad=True)

    gen_w, tgt_w, all_pos, _ = _prepare_distributions(generated_img, target_img)
    return SamplesLoss("energy")(gen_w, all_pos, tgt_w, all_pos)


def gaussian_mmd_loss(generated_img, target_img, blur=5.0):
    """
    Gaussian kernel MMD via geomloss.

    Measures the difference between kernel-smoothed versions of both
    distributions.  The blur parameter controls the kernel bandwidth
    (in pixel units); larger values give a smoother, more global signal.
    """
    if generated_img.ndim > 2:
        generated_img = generated_img.squeeze()
    if target_img.ndim > 2:
        target_img = target_img.squeeze()

    tgt_sum = target_img.detach().sum()
    if tgt_sum == 0:
        return torch.tensor(0.0, device=generated_img.device, requires_grad=True)

    gen_w, tgt_w, all_pos, _ = _prepare_distributions(generated_img, target_img)
    return SamplesLoss("gaussian", blur=blur)(gen_w, all_pos, tgt_w, all_pos)


def laplacian_mmd_loss(generated_img, target_img, blur=5.0):
    """
    Laplacian kernel MMD via geomloss.

    Heavier-tailed than Gaussian MMD, making it more robust to outlier
    pixels and sparse detector hits.
    """
    if generated_img.ndim > 2:
        generated_img = generated_img.squeeze()
    if target_img.ndim > 2:
        target_img = target_img.squeeze()

    tgt_sum = target_img.detach().sum()
    if tgt_sum == 0:
        return torch.tensor(0.0, device=generated_img.device, requires_grad=True)

    gen_w, tgt_w, all_pos, _ = _prepare_distributions(generated_img, target_img)
    return SamplesLoss("laplacian", blur=blur)(gen_w, all_pos, tgt_w, all_pos)


_sw_cache: dict = {}


def _get_sw_projections(H, W, n_proj, device):
    """Build and cache the per-angle pixel sort order and sorted-coordinate gaps."""
    key = (H, W, n_proj, str(device))
    if key not in _sw_cache:
        with torch.no_grad():
            ys = torch.arange(H, dtype=torch.float32, device=device)
            xs = torch.arange(W, dtype=torch.float32, device=device)
            gy, gx = torch.meshgrid(ys, xs, indexing='ij')
            pos = torch.stack([gy.flatten(), gx.flatten()], dim=1)          # [N, 2]
            theta = torch.arange(n_proj, dtype=torch.float32, device=device) * torch.pi / n_proj
            dirs = torch.stack([theta.sin(), theta.cos()], dim=1)          # [L, 2]
            proj_sorted, order = (dirs @ pos.T).sort(dim=1)                # [L, N]
            _sw_cache[key] = (order, proj_sorted.diff(dim=1))              # gaps: [L, N-1]
    return _sw_cache[key]


def sliced_wasserstein_loss(generated_img, target_img, n_proj=64):
    """
    Sliced Wasserstein-1 between images treated as normalized mass distributions
    over the pixel grid, maintaining gradients through generated_img.

    Each image is projected onto n_proj fixed, evenly spaced directions in
    [0, π); the 1D W1 on each line is ∫|F_gen − F_tgt|, and the loss is the mean
    over directions.  Because the support (pixel grid) is fixed, the sort order
    of projected coordinates is precomputed once, so each call is one gather +
    cumsum — no Sinkhorn iterations, no N×N cost matrix.  Angles are
    deterministic so the loss is not stochastic (important for MCMC acceptance).

    Not numerically comparable to emd_loss_with_gradients: SW1 ≤ W1 (≈ 2/π · W1
    for a pure translation), so temperatures/step sizes tuned on EMD need rescaling.

    Accepts [H, W] (returns a scalar) or batched [B, H, W] (returns [B]); a
    single target is broadcast against a batch of generated images.

    Parameters
    ----------
    n_proj : int — number of projection directions; default 64
    """
    gen = generated_img.reshape(-1, *generated_img.shape[-2:])
    tgt = target_img.detach().reshape(-1, *target_img.shape[-2:])
    B, H, W = gen.shape

    tgt_sum = tgt.flatten(1).sum(1, keepdim=True)
    if (tgt_sum == 0).all():
        return torch.zeros(B, device=gen.device, requires_grad=True).squeeze(0)

    order, gaps = _get_sw_projections(H, W, n_proj, gen.device)
    gen_w = gen.flatten(1) / (gen.flatten(1).sum(1, keepdim=True) + 1e-8)
    tgt_w = tgt.flatten(1) / (tgt_sum + 1e-8)

    cdf_diff = (gen_w - tgt_w)[:, order].cumsum(-1)[..., :-1]              # [B, L, N-1]
    sw = (cdf_diff.abs() * gaps).sum(-1).mean(-1)                          # [B]
    return sw.squeeze(0) if generated_img.ndim == 2 else sw


def sliced_wasserstein_mass_loss(generated_img, target_img, n_proj=64, lam=10.0):
    """
    Sliced Wasserstein-1 plus a total-mass penalty, a cheap unbalanced W1:

        loss = min(r, 1) * SW1(gen / M_gen, tgt / M_tgt) + lam * |r - 1|,   r = M_gen / M_tgt

    i.e. the jet-physics energy mover's distance with SW1 as the transport term,
    divided by the target mass M_tgt.  lam (pixels) is the cost per unit of
    created or destroyed mass, in the same distance units as the transport.
    For equal masses it equals sliced_wasserstein_loss.  It upper-bounds
    sliced_unbalanced_w1_loss at the same lam (the excess mass is removed by
    uniform rescaling, not from wherever it is cheapest), so stray deposits are
    smeared over the whole image rather than deleted.

    Accepts [H, W] (returns a scalar) or batched [B, H, W] (returns [B]).

    Parameters
    ----------
    n_proj : int   — number of projection directions; default 64
    lam    : float — cost per unit of created / destroyed mass, in pixels; default 10
    """
    gen = generated_img.reshape(-1, *generated_img.shape[-2:])
    tgt = target_img.detach().reshape(-1, *target_img.shape[-2:])

    tgt_sum = tgt.flatten(1).sum(1)
    if (tgt_sum == 0).all():
        return torch.zeros(gen.shape[0], device=gen.device, requires_grad=True).squeeze(0)

    r = gen.flatten(1).sum(1) / (tgt_sum + 1e-8)                           # [B]
    out = r.clamp(max=1) * sliced_wasserstein_loss(gen, tgt, n_proj=n_proj) + lam * (r - 1).abs()
    return out.squeeze(0) if generated_img.ndim == 2 else out


_suw_cache: dict = {}


def _get_suw_bins(H, W, n_proj, bin_width, device):
    """Build and cache, per angle, each pixel's lower 1D bin and linear-interpolation weight."""
    key = (H, W, n_proj, bin_width, str(device))
    if key not in _suw_cache:
        with torch.no_grad():
            ys = torch.arange(H, dtype=torch.float32, device=device)
            xs = torch.arange(W, dtype=torch.float32, device=device)
            gy, gx = torch.meshgrid(ys, xs, indexing='ij')
            pos = torch.stack([gy.flatten(), gx.flatten()], dim=1)          # [N, 2]
            theta = torch.arange(n_proj, dtype=torch.float32, device=device) * torch.pi / n_proj
            dirs = torch.stack([theta.sin(), theta.cos()], dim=1)          # [L, 2]
            u = dirs @ pos.T                                               # [L, N]
            u = (u - u.min(1, keepdim=True).values) / bin_width
            lo = u.floor()
            _suw_cache[key] = (lo.long(), u - lo, int(lo.max()) + 2)        # bin, weight of bin + 1, n_bins
    return _suw_cache[key]


def _kr_dual_potential(m, n_half, bin_width):
    """
    Optimal dual potential of the 1D Kantorovich-Rubinstein problem on a uniform grid:

        max_f  sum_k f_k m_k   s.t.  |f_k| <= n_half * bin_width,  |f_{k+1} - f_k| <= bin_width

    for each row of m [R, K] (signed mass per bin).  These difference constraints
    have integer vertices in units of bin_width, so a Viterbi max-plus pass over
    the 2 * n_half + 1 levels is exact.  Returns f [R, K].
    """
    R, K = m.shape
    levels = bin_width * torch.arange(-n_half, n_half + 1, dtype=m.dtype, device=m.device)
    V = m[:, :1] * levels                                                  # [R, n_levels]
    prev = torch.empty(K - 1, R, len(levels), dtype=torch.int16, device=m.device)
    for k in range(1, K):
        V, idx = torch.nn.functional.max_pool1d(V[:, None], 3, stride=1, padding=1, return_indices=True)
        prev[k - 1] = idx[:, 0]
        V = V[:, 0] + m[:, k:k + 1] * levels
    j = V.argmax(1)
    f_idx = torch.empty(R, K, dtype=torch.long, device=m.device)
    f_idx[:, -1] = j
    for k in range(K - 1, 0, -1):
        j = prev[k - 1].gather(1, j[:, None])[:, 0].long()
        f_idx[:, k - 1] = j
    return levels[f_idx]


def sliced_unbalanced_w1_loss(generated_img, target_img, n_proj=64, lam=10.0, bin_width=1.0):
    """
    Sliced unbalanced W1: the mean over projection directions of the exact 1D
    Kantorovich-Rubinstein (flat) distance, where mass can be transported at
    cost |x - y| or created / destroyed at cost lam per unit.

    Both images are divided by the target's total mass and projected onto
    n_proj fixed, evenly spaced directions in [0, π) (as in
    sliced_wasserstein_loss); each projection is binned onto a uniform grid of
    width bin_width (linear interpolation between the two nearest bins).  Per
    direction the dual  max sum_k f_k (m_gen - m_tgt)_k  over |f| <= lam,
    1-Lipschitz f  is solved exactly by _kr_dual_potential.  lam is rounded to
    a multiple of bin_width.

    Gradients: the loss is sum_k f*_k m_k with f* detached, which by Danskin's
    theorem has the right value and gradient (f* is the gradient w.r.t. m).

    lam -> inf with equal masses recovers SW1 up to binning error; it is a lower
    bound on sliced_wasserstein_mass_loss at the same lam.  Each direction
    decides independently where to create or destroy mass, so this is not the
    projection of a single 2D unbalanced plan.  Costs about K = 64 * sqrt(2) /
    bin_width sequential max-plus steps per call (one batched kernel each).

    Accepts [H, W] (returns a scalar) or batched [B, H, W] (returns [B]); a
    single target is broadcast against a batch of generated images.

    Parameters
    ----------
    n_proj    : int   — number of projection directions; default 64
    lam       : float — cost per unit of created / destroyed mass, in pixels; default 10
    bin_width : float — 1D bin width in pixels; default 1.0
    """
    gen = generated_img.reshape(-1, *generated_img.shape[-2:])
    tgt = target_img.detach().reshape(-1, *target_img.shape[-2:])
    B, H, W = gen.shape

    tgt_sum = tgt.flatten(1).sum(1, keepdim=True)
    if (tgt_sum == 0).all():
        return torch.zeros(B, device=gen.device, requires_grad=True).squeeze(0)

    lo, w_hi, n_bins = _get_suw_bins(H, W, n_proj, bin_width, gen.device)
    diff = ((gen.flatten(1) - tgt.flatten(1)) / (tgt_sum + 1e-8))[:, None]  # [B, 1, N]
    idx = lo.expand(B, -1, -1)
    m = diff.new_zeros(B, n_proj, n_bins)
    m = m.scatter_add(2, idx, diff * (1 - w_hi)).scatter_add(2, idx + 1, diff * w_hi)  # [B, L, K]

    with torch.no_grad():
        n_half = max(1, round(lam / bin_width))
        f = _kr_dual_potential(m.reshape(B * n_proj, n_bins), n_half, bin_width).view_as(m)

    out = (f * m).sum(-1).mean(-1)                                         # [B]
    return out.squeeze(0) if generated_img.ndim == 2 else out


def _energy_score(base, kwargs, generated_img, target_img, n_shifts, unbalanced):
    """
    Per-sample energy-score terms for a batch of generated images x_1..x_B against one target y:
        l_b = D(x_b, y) - 1/2 * P_b,   P_b = mean over shifts s of D(x_b, x_{b+s mod B})
    so mean_b l_b = mean D(x, y) - 1/2 mean D(x, x'), the energy score (Gneiting & Raftery 2007).
    Unlike mean D(x, y) alone, it is a proper scoring rule when D is a metric of negative type
    (true for SW1, an average of 1D W1 = L1 distances between CDFs; not established for the
    sliced unbalanced W1): in expectation it is lowest when the generator's distribution of images
    matches the data's, so a momentum is not rewarded for producing less variable images.

    The losses detach their target, so P_b's gradient reaches only the first image of each pair;
    with a symmetric set of shifts that is half the true gradient, so l_b = D - P + P.detach()/2 has
    the energy score's value and its exact gradient. n_shifts=None uses every shift 1..B-1 (all
    ordered pairs: B-1 extra batched calls); otherwise shifts ±1, ±2, ... (n_shifts of them).
    unbalanced: D(a, b) = KR(a - b) / |y| (suw1 normalizes by the target's mass), so the pair term
    is base(y + x_b - x_b', y), which also stays finite for near-empty samples.
    A single [H, W] image (or B = 1) returns plain D(x, y).
    """
    obs = base(generated_img, target_img, **kwargs)
    if generated_img.ndim == 2 or generated_img.shape[0] < 2:
        return obs
    B = generated_img.shape[0]
    if n_shifts is None:
        shifts = list(range(1, B))
    else:
        shifts = [s for k in range(1, B) for s in (k, -k)][:max(2, int(n_shifts) // 2 * 2)]
    tgt = target_img.detach().reshape(*generated_img.shape[-2:])
    P = 0
    for s in shifts:
        other = generated_img.roll(-s, dims=0).detach()
        if unbalanced:
            P = P + base(tgt + generated_img - other, tgt, **kwargs)
        else:
            P = P + base(generated_img, other, **kwargs)
    P = P / len(shifts)
    return obs - P + 0.5 * P.detach()


def energy_score_sw_loss(generated_img, target_img, n_proj=64, n_shifts=None):
    """Energy score with D = SW1 (normalized images: shape only). See _energy_score."""
    return _energy_score(sliced_wasserstein_loss, dict(n_proj=n_proj), generated_img, target_img,
                         n_shifts, unbalanced=False)


def energy_score_suw1_loss(generated_img, target_img, n_proj=64, lam=10.0, bin_width=1.0, n_shifts=None):
    """Energy score with D = sliced unbalanced W1 (shape + energy). See _energy_score."""
    return _energy_score(sliced_unbalanced_w1_loss, dict(n_proj=n_proj, lam=lam, bin_width=bin_width),
                         generated_img, target_img, n_shifts, unbalanced=True)


def l2_loss_with_gradients(generated_img, target_img):
    """
    Mean squared error between generated and target images.
    Gradients flow through generated_img; target_img is detached.
    """
    if generated_img.ndim > 2:
        generated_img = generated_img.squeeze()
    if target_img.ndim > 2:
        target_img = target_img.squeeze()
    return torch.nn.functional.mse_loss(generated_img, target_img.detach())


_LOSS_REGISTRY = {
    'emd':           emd_loss_with_gradients,
    'w1':            emd_loss_with_gradients,
    'sinkhorn':      emd_loss_with_gradients,
    'unbal_emd':     unbalanced_emd_loss,
    'uemd':          unbalanced_emd_loss,
    'w2':            wasserstein2_loss,
    'sinkhorn_p2':   wasserstein2_loss,
    'energy':        energy_distance_loss,
    'gaussian_mmd':  gaussian_mmd_loss,
    'gmmd':          gaussian_mmd_loss,
    'laplacian_mmd': laplacian_mmd_loss,
    'lmmd':          laplacian_mmd_loss,
    'sliced_w':      sliced_wasserstein_loss,
    'sw':            sliced_wasserstein_loss,
    'swd':           sliced_wasserstein_loss,
    'sw_mass':       sliced_wasserstein_mass_loss,
    'sliced_uw1':    sliced_unbalanced_w1_loss,
    'suw1':          sliced_unbalanced_w1_loss,
    'es_sw':         energy_score_sw_loss,
    'es_suw1':       energy_score_suw1_loss,
    'l2':            l2_loss_with_gradients,
    'mse':           l2_loss_with_gradients,
}

LOSS_NAMES = list(_LOSS_REGISTRY.keys())

# Losses that accept a [B, H, W] batch against one [H, W] target and return [B]
_BATCHED_LOSSES = {sliced_wasserstein_loss, sliced_wasserstein_mass_loss, sliced_unbalanced_w1_loss,
                   energy_score_sw_loss, energy_score_suw1_loss}


def batch_loss(loss_fn, generated_batch, target_img):
    """
    Per-sample losses [B] for a [B, H, W] batch against a single target.

    Batch-aware losses (see _BATCHED_LOSSES, also when wrapped in
    functools.partial) are evaluated in one vectorized call; any other loss
    falls back to a per-sample loop.  A single [H, W] image is treated as B=1.
    """
    if generated_batch.ndim == 2:
        generated_batch = generated_batch.unsqueeze(0)
    base = loss_fn
    while isinstance(base, functools.partial):
        base = base.func
    if base in _BATCHED_LOSSES:
        return loss_fn(generated_batch, target_img)
    return torch.stack([loss_fn(img, target_img) for img in generated_batch])


def get_loss_fn(name_or_callable):
    """
    Resolve a loss function by name string or pass through a callable directly.

    Supported names: 'emd'/'w1'/'sinkhorn' (geomloss Sinkhorn, param: reg),
                     'unbal_emd'/'uemd' (geomloss unbalanced Sinkhorn, params: blur, reach),
                     'w2'/'sinkhorn_p2', 'energy',
                     'gaussian_mmd'/'gmmd', 'laplacian_mmd'/'lmmd',
                     'sliced_w'/'sw'/'swd' (param: n_proj),
                     'sw_mass' (SW1 + mass penalty, params: n_proj, lam),
                     'sliced_uw1'/'suw1' (sliced unbalanced W1, params: n_proj, lam, bin_width),
                     'es_sw', 'es_suw1' (energy score of a batch: SW1 / suw1 minus half the mean
                         distance between samples; same params plus n_shifts),
                     'l2'/'mse'.

    A callable is returned unchanged, so callers can pass in custom functions.
    """
    if callable(name_or_callable):
        return name_or_callable
    key = name_or_callable.lower()
    if key not in _LOSS_REGISTRY:
        raise ValueError(
            f"Unknown loss '{name_or_callable}'. "
            f"Available: {', '.join(sorted(set(_LOSS_REGISTRY.keys())))}"
        )
    return _LOSS_REGISTRY[key]


# Early-stop thresholds (min_distance) for the calibrated losses; any other loss
# falls back to _FALLBACK_MIN_DISTANCE.  SW1 at n_proj = 64.
# Tighter ROC-calibrated cuts (emd 0.0165, sw 0.064: loosest best-of-batch cut passing < 1 % of
# momenta off by ≥ 5 % of |p|, from paper_plots/compare_losses/slicedW_vs_emd/threshold/
# sw_threshold.py --offsets pct) were tried and reverted (2026-11): in the dual_val128_threshold /
# dual_kinked64_threshold studies they all but disabled early stopping and did not change |Δp|
# (paired Wilcoxon p = 0.29-0.97); EMD on val128 reached a lower final loss but the same momenta,
# at +33 % run time.
_DEFAULT_MIN_DISTANCE = {
    emd_loss_with_gradients: 0.056,
    sliced_wasserstein_loss: 0.14,
    # SW1's value, which both reduce to when the masses match. For suw1 lam 3 (the proton default) an
    # offline replay on the joint study supports it: within 1 SEM of no early stop on val256 and kinked256,
    # ~28% fewer steps (tuning_report.py, FINDINGS §3, 2026-12-11). sw_mass is uncalibrated.
    sliced_wasserstein_mass_loss: 0.14,
    sliced_unbalanced_w1_loss: 0.14,
}
_FALLBACK_MIN_DISTANCE = 0.05


def default_min_distance(name_or_callable):
    """Default early-stop threshold for a loss (name, callable or functools.partial)."""
    base = get_loss_fn(name_or_callable)
    while isinstance(base, functools.partial):
        base = base.func
    return _DEFAULT_MIN_DISTANCE.get(base, _FALLBACK_MIN_DISTANCE)
