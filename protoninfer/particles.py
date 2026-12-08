"""
Per-particle constants: everything about a particle's LDM and images that the
inference loop needs but cannot read from the model config.

Select a particle with `particle: <name>` in the inference config; its LDM is
models.<name> in configs/paths.yaml, and the hyperparameters that differ from the
proton defaults are in configs/inference/particles/<name>.yaml.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class VertexGuess:
    """
    Constants for the vertex-anchored initial guess (init.method=vertex, initial_guess.py).

    For particles that always start at the same known point in the crop. Calibrated by
    paper_plots/electron_inital_guess/plot_electron_initial_guess.py.
    """
    vertex: float            # row = col of the start point (a pixel corner, e.g. 31.5)
    dir_radius: float        # direction = energy-weighted centroid of pixels within this radius (px)...
    dir_threshold: float     #   ...and above this pixel value (MeV)
    sin_radius: float        # sinθ to the view normal ≈ min(1, sin_k * sin_radius / E(r < sin_radius))
    sin_k: float             #   MeV per pixel of projected track (≈ MIP dE/dx × pixel size)
    edge_radius: float       # pixels further than this from the vertex count as leakage (px)
    pmag_coef: Tuple[float, ...]   # log|p| = c0 + Σ c_i f_i over the features in _vertex_pmag_features
    ke_range: Tuple[float, float]  # dataset KE range (MeV); the |p| guess is clipped to it


@dataclass(frozen=True)
class Particle:
    name: str
    mass: float              # MeV/c², for the kinetic-energy bounds on |p|
    mom_scale: float         # LDM conditioning is momentum / mom_scale (the training data module's scale);
                             #   the optimizer works in the same normalised units, so lr is relative to it
    pixel_threshold: float   # generated pixels below this (MeV) are zeroed, matching the dataset's pixel cut
    hull_threshold: float    # pixel cut (MeV) for the convex-hull initial guess
    hull_scale: float        # MeV/c of |pT| per pixel of hull tip length
    pmag_pl_scale: float     # |p| ≈ pmag_pl_scale * pixel_sum ** pmag_pl_exponent (init.use_pmag)
    pmag_pl_exponent: float
    vertex_guess: Optional[VertexGuess] = None   # constants for init.method=vertex (None: not calibrated)

    def ke_to_pmag(self, ke):
        """
        |p| (MeV/c) at kinetic energy `ke` (MeV).

        E = KE + m and E² = p² + m², so p = sqrt((KE + m)² − m²) = sqrt(KE² + 2·KE·m).
        """
        return float(np.sqrt(ke**2 + 2.0 * ke * self.mass))


PARTICLES = {
    # edep_protons64_v2: KE 50–100 MeV (|p| ≈ 310–445 MeV/c).
    # Hull and |p| constants fitted on its validation set (|p| fit exponent ~0.52: pixel sum ∝
    # range ∝ |p|^~1.7 from Bethe-Bloch, so the inverse is ~1/1.7 ≈ 0.59, empirically ~0.52).
    'proton': Particle(
        name='proton', mass=938.272, mom_scale=500.0, pixel_threshold=0.05,
        hull_threshold=0.05, hull_scale=16.5, pmag_pl_scale=41.025, pmag_pl_exponent=0.5177,
    ),
    # electrons64: KE 10–100 MeV, isotropic, 0.005 MeV pixel cut, no containment cut.
    # LDM trained with mom_scale 100 (ldm.data.protons64.electrons64Train).
    # Hull and |p| constants from datasets/calibrate_initial_guess.py --particle electron (2048 val
    # events): a 0.1 MeV hull cut drops the diffuse shower halo (median direction error 9.8° vs
    # 22.8° at 0.005 MeV); hull_scale is median(|pT| / tip length), but length and |pT| are only
    # weakly correlated (r = 0.49), and the pixel-sum |p| estimate scatters by ~43% (showers leak
    # out of the 19.2 cm crop), so both starting magnitudes are rough.
    # The vertex guess (init.method=vertex, the electron default) does better because every electron
    # starts at the pixel corner (31.5, 31.5). On 5120 val events (fit on batches 0–39, tested on
    # 100–139): median xy direction error 0.97° (hull 9.4°), median 3D error 8.5° from xy alone
    # (pz sign folded) and 2.0° from xy + xz, and |p| median |guess/truth − 1| 0.28 (power law 0.35).
    'electron': Particle(
        name='electron', mass=0.51099895, mom_scale=100.0, pixel_threshold=0.005,
        hull_threshold=0.1, hull_scale=1.36, pmag_pl_scale=3.267, pmag_pl_exponent=0.8253,
        vertex_guess=VertexGuess(
            vertex=31.5, dir_radius=4.0, dir_threshold=0.05, sin_radius=2.0, sin_k=0.58, edge_radius=28.0,
            pmag_coef=(1.3747, 0.3267, 0.3065, 0.1025, -0.0658, 0.0245, -0.0624),
            ke_range=(10.0, 100.0),
        ),
    ),
    # photons64: E 10–100 MeV, isotropic, 0.005 MeV pixel cut, no containment cut; same generator
    # settings as electrons64 except the particle. |p| = E (mass 0), so ke_to_pmag is the identity and
    # the KE bounds in particles/photon.yaml are energy bounds. LDM trained with mom_scale 100
    # (ldm.data.protons64.photons64Train in ~/latent-diffusion), the same architecture as electrons.
    # The crop is centred on the FIRST INTERACTION (Compton scatter or pair conversion), not the
    # photon's origin, so the vertex guess anchors there.
    # Hull and |p| constants from datasets/calibrate_initial_guess.py --particle photon (1024 val events,
    # 2026-12-01): at a 0.3 MeV cut the hull direction error is 13.4° median (0.005 MeV: 46°, from the
    # Compton halo), the hull fails on 8% of events, and the pixel-sum |p| law is weak (exponent 0.45,
    # median |ratio − 1| 0.27) because ~8% of photons leave < 10% of E in the crop (Compton, then
    # conversion outside it).
    # Vertex guess (init.method=vertex, the photon default) from
    # paper_plots/electron_inital_guess/plot_electron_initial_guess.py --particle photon, fit on batches 0–7,
    # tested on 100–107 (1024 events each; a probe-sized fit, rerun with the default 40 + 40 batches to
    # confirm): median xy direction error 3.4° (90th pct ~90°: the near-empty Compton events), 3D 13.4° from
    # xy alone (pz folded) and 4.9° from xy + xz, |p| median |guess/truth − 1| 0.26. A pair conversion puts
    # two tracks at the vertex, so k_sin ≈ 2× the electron (single MIP) value.
    'photon': Particle(
        name='photon', mass=0.0, mom_scale=100.0, pixel_threshold=0.005,
        hull_threshold=0.3, hull_scale=1.75, pmag_pl_scale=11.269, pmag_pl_exponent=0.4538,
        vertex_guess=VertexGuess(
            vertex=31.5, dir_radius=3.0, dir_threshold=0.1, sin_radius=2.0, sin_k=1.22, edge_radius=28.0,
            pmag_coef=(2.1269, -0.0857, 0.6146, 0.1145, -0.0164, -0.2263, -0.1118),
            ke_range=(10.0, 100.0),
        ),
    ),
}


def get_particle(particle):
    """A Particle from its name (or a Particle, returned unchanged)."""
    if isinstance(particle, Particle):
        return particle
    if particle not in PARTICLES:
        raise ValueError(f"particle={particle!r}; expected one of {tuple(PARTICLES)}")
    return PARTICLES[particle]
