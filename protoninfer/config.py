"""
Inference hyperparameters as a typed config, loaded from YAML.

The dataclasses below are the schema: YAML files and `key=value` overrides are
merged onto them with OmegaConf, so unknown keys and wrong types raise errors
instead of being silently ignored. configs/inference/default.yaml mirrors these
defaults (tests/test_config.py checks that they stay in sync).

    cfg = load_inference_config('configs/inference/default.yaml',
                                overrides=['optimizer.lr=0.05', 'loss.name=uemd'])

The defaults are for protons. With `particle: electron` (or any non-proton
particle), configs/inference/particles/<particle>.yaml is merged in right after
default.yaml, so its settings replace the proton defaults while every later
file and override still wins:

    cfg = load_inference_config(overrides=['particle=electron'])
"""
import functools
import inspect
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from omegaconf import OmegaConf

from .losses import LOSS_NAMES, default_min_distance, get_loss_fn
from .particles import PARTICLES
from .paths import REPO_ROOT

INFERENCE_DEFAULTS  = os.path.join(REPO_ROOT, 'configs', 'inference', 'default.yaml')
PARTICLE_CONFIG_DIR = os.path.join(REPO_ROOT, 'configs', 'inference', 'particles')

OPTIMIZERS        = ('SGD', 'adam', 'adamw')
INIT_METHODS      = ('hull', 'vertex', 'pe', 'random')
RENOISE_SCHEDULES = ('constant', 'fixed', 'lr', 'step', 'linear', 'cosine')


def _check_choice(name, value, choices):
    if value not in choices:
        raise ValueError(f"{name}={value!r}; expected one of {choices}")


@dataclass
class OptimizerConfig:
    name: str = 'adamw'            # SGD | adam | adamw  (adam and adamw both use AdamW)
    lr: float = 0.1                # normalised units (momentum / mom_scale: 500 MeV/c protons, 100 electrons)
    lr_min: float = 0.001          # floor of the cosine LR schedule
    gradient_clip: float = 1.0     # per-track gradient-norm clip
    reparam_pmag: bool = False     # optimise (px, py, |p|) and derive pz
    newton_pz: bool = False        # scale the pz (or |p|) grad by the inverse diagonal Hessian
    fix_pz: bool = False           # hold pz at its starting value; only px, py are optimised
    ke_min: Optional[float] = 40.0   # KE bounds (MeV) |p| is clamped to; proton 40 → 276.9, 110 → 467.5 MeV/c
    ke_max: Optional[float] = 110.0  # (training range 50–100 MeV); null disables that side

    def __post_init__(self):
        _check_choice('optimizer.name', self.name, OPTIMIZERS)
        if self.ke_min is not None and self.ke_max is not None and not 0.0 <= self.ke_min < self.ke_max:
            raise ValueError(f"optimizer.ke_min={self.ke_min}, optimizer.ke_max={self.ke_max}; "
                             "expected 0 <= ke_min < ke_max")
        if self.fix_pz and (self.reparam_pmag or self.newton_pz):
            raise ValueError("optimizer.fix_pz cannot be combined with reparam_pmag or newton_pz")


@dataclass
class SamplingConfig:
    avg_grad: bool = True          # average the loss over a batch of stochastic LDM samples
    batch_size: int = 32           # samples per step when avg_grad is true
    fixed_z: bool = False          # reuse one latent noise vector (only when avg_grad is false)
    ddim_steps_standard: int = 50  # DDIM steps for no-grad generation
    ddim_steps_gradient: int = 10  # DDIM steps for gradient-enabled generation


@dataclass
class LossConfig:
    name: str = 'sliced_uw1'       # see protoninfer.losses.LOSS_NAMES; sliced unbalanced W1 (n_proj L = 64), the final
                                   #   proton loss (2026-12-13); sw = sliced Wasserstein-1
    kwargs: Dict[str, Any] = field(default_factory=lambda: {'lam': 3})  # e.g. {n_proj: 128} for sw, {blur: 0.05, reach: 10} for uemd, {lam: 3} for sw_mass / sliced_uw1

    def __post_init__(self):
        fn = get_loss_fn(self.name)    # raises on unknown names
        # OmegaConf merges dicts key by key, so `loss.name=sw` keeps the default {lam: 3} and an empty
        # kwargs can't clear it. Silently drop parameters this loss doesn't take when another loss does
        # (lam, reach, ...; each run's config.yaml records the kwargs actually used); anything no loss
        # takes is a typo and raises.
        params = _loss_params(fn)
        if params is None:            # the loss takes **kwargs
            return
        dropped = [k for k in self.kwargs if k not in params]
        unknown = [k for k in dropped if k not in _all_loss_params()]
        if unknown:
            raise ValueError(f"loss.kwargs {unknown} are not parameters of loss {self.name!r} "
                             f"({sorted(params)}) or of any other loss")
        if dropped:
            self.kwargs = {k: v for k, v in self.kwargs.items() if k not in dropped}


def _loss_params(fn):
    """Keyword parameters a loss callable takes (not the two images), or None if it takes **kwargs."""
    sig = inspect.signature(fn).parameters.values()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig):
        return None
    return {p.name for p in list(sig)[2:]}


@functools.lru_cache(maxsize=None)
def _all_loss_params():
    out = set()
    for name in LOSS_NAMES:
        out |= _loss_params(get_loss_fn(name)) or set()
    return frozenset(out)


@dataclass
class InitConfig:
    method: str = 'hull'           # hull | vertex (single particle from a known start point; electrons) |
                                   #   pe (tracks [proton, electron] from a common vertex) | random;
                                   #   hull, vertex and pe fall back to random if they fail
    use_pmag: bool = False         # set the hull guess's |p| from the image energy estimate (vertex always does)
    fixed_pmag: Optional[float] = None  # rescale every starting guess to this |p| (MeV), keeping its direction
    init_pz: Optional[float] = None  # override every track's starting pz (MeV)
    truth_pz: bool = False         # diagnostic: start every track at its true pz (applied after perturbations)
    random_frac: float = 0.0       # with method=hull, fraction of events that use a random init instead
    random_pmin: float = 100.0     # |p| range (MeV) for random inits
    random_pmax: float = 500.0
    pmag_scale: float = 1.0        # multiply every starting |p| by this
    pmag_jitter: float = 0.0       # log-normal std of a random per-track |p| factor (0.1 ≈ ±10%)
    angle_jitter_deg: float = 0.0  # std (deg) of a random 3D rotation of each starting direction

    def __post_init__(self):
        _check_choice('init.method', self.method, INIT_METHODS)
        if not 0.0 <= self.random_frac <= 1.0:
            raise ValueError(f"init.random_frac={self.random_frac}; expected a value in [0, 1]")
        if self.fixed_pmag is not None and self.fixed_pmag <= 0:
            raise ValueError(f"init.fixed_pmag={self.fixed_pmag}; expected a positive |p| (MeV) or null")
        if not 0.0 <= self.random_pmin < self.random_pmax:
            raise ValueError(f"init.random_pmin={self.random_pmin}, init.random_pmax={self.random_pmax}; "
                             "expected 0 <= random_pmin < random_pmax")


@dataclass
class RenoiseConfig:
    frac: float = 1.0              # re-noise fraction in [0, 1]; 0 disables
    schedule: str = 'step'         # constant | fixed | lr | step | linear | cosine
    min: float = 0.4               # final fraction for non-constant schedules (final proton config, 2026-12-13)
    step_ref: float = 50.0         # schedule=step: previous-step |Δp| (MeV) that maps to the full frac
    truth_init: bool = False       # seed the first step's latent from the truth image
    truth_every_step: bool = False # always renoise from the truth latent
    scale_steps: bool = True       # scale the gradient DDIM steps with the renoise level (keeps step spacing)
    min_steps: int = 2             # floor on the scaled DDIM steps (2 = one DDIM update)
    per_track_latent: bool = True  # multi-track, one LDM: renoise each track from its own image's latent (default since 2026-12-16)

    def __post_init__(self):
        _check_choice('renoise.schedule', self.schedule, RENOISE_SCHEDULES)
        if self.step_ref <= 0:
            raise ValueError(f"renoise.step_ref={self.step_ref}; expected a positive value (MeV)")
        if self.min_steps < 2:
            raise ValueError(f"renoise.min_steps={self.min_steps}; expected >= 2")


@dataclass
class InferenceConfig:
    particle: str = 'proton'       # which LDM (models.<particle> in paths.yaml); see protoninfer.particles
    tracks: Optional[List[str]] = None  # particles fitted, one per track (e.g. [proton, electron]); sets the
                                   #   number of tracks. null: the study's own track count, all `particle`.
                                   #   Tracks of another particle use that particle's LDM and KE bounds
                                   #   (particles/<p>.yaml); every other setting comes from this config
    n_iterations: int = 40         # frames in the output, including step 0
    init_only: bool = False        # no optimization: render + score the initial guess only (n_iterations -> 1)
    min_distance: Optional[float] = None  # early-stop threshold; None = per-loss default (emd 0.056; sw, sw_mass, suw1 0.14; others 0.05), x2 for dual xy + xz fits
    target_threshold: Optional[float] = 0.05  # zero target pixels below this (MeV), xy and xz, before the initial
                                   #   guess and the fit; 0.05 matches the proton generator's pixel cut (data are
                                   #   cut at 0.005; proton default since 2026-12-10, particles/electron|photon.yaml
                                   #   set None). None = no cut. Single-particle fits only: a p+e overlay needs its
                                   #   proton image cut before summing (build_pe_dataset.py), so mixed fits set None
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    init: InitConfig = field(default_factory=InitConfig)
    renoise: RenoiseConfig = field(default_factory=RenoiseConfig)

    def __post_init__(self):
        _check_choice('particle', self.particle, tuple(PARTICLES))
        if self.target_threshold is not None and self.target_threshold < 0:
            raise ValueError(f"target_threshold={self.target_threshold}; expected null or >= 0 (MeV)")
        if self.tracks is not None:
            if not self.tracks:
                raise ValueError("tracks=[]; expected null or at least one particle")
            for p in self.tracks:
                _check_choice('tracks', p, tuple(PARTICLES))
        if self.init.method == 'pe' and list(self.tracks or []) != ['proton', 'electron']:
            raise ValueError(f"init.method=pe needs tracks=[proton, electron]; got tracks={self.tracks}")
        if self.target_threshold is not None and self.mixed_particles() is not None:
            raise ValueError("target_threshold cuts the whole target, but mixed-particle tracks use different "
                             "generator cuts; cut each particle's image before summing instead and set "
                             "target_threshold=null (configs/studies/pe.yaml does)")
        if self.mixed_particles() is not None and self.init.method in ('hull', 'vertex'):
            raise ValueError(f"init.method={self.init.method} fits one particle type; "
                             f"tracks={self.tracks} needs init.method=pe or random")

    def mixed_particles(self):
        """The per-track particle list when tracks mixes particles (or differs from `particle`), else None."""
        if self.tracks is None or all(p == self.particle for p in self.tracks):
            return None
        return list(self.tracks)

    def n_tracks(self, default=1):
        """Tracks to fit: len(tracks) if set, else `default` (the study event's own count)."""
        return len(self.tracks) if self.tracks is not None else default

    def track_ke_bounds(self):
        """
        Per-track (ke_min, ke_max) for a mixed fit: this config's optimizer bounds for tracks of
        `particle`, and for any other particle the bounds in its particles/<p>.yaml (proton: the
        OptimizerConfig defaults), so key=value overrides of optimizer.ke_* apply to `particle` only.
        """
        if self.tracks is None:
            return None
        return [(self.optimizer.ke_min, self.optimizer.ke_max) if p == self.particle else particle_ke_bounds(p)
                for p in self.tracks]

    def resolved_min_distance(self, dual=False):
        """
        The early-stop threshold a fit uses: min_distance if set, else the loss's default.
        A dual-projection fit's loss is xy + xz, so its default is doubled (the same cut per
        view as a single-projection fit); an explicit min_distance is used as given.
        """
        if self.min_distance is not None:
            return self.min_distance
        return default_min_distance(self.loss.name) * (2 if dual else 1)

    def loss_fn(self):
        """The configured loss callable, with loss.kwargs bound if any are set."""
        fn = get_loss_fn(self.loss.name)
        return functools.partial(fn, **self.loss.kwargs) if self.loss.kwargs else fn

    def to_kwargs(self):
        """Keyword arguments for optimize.run_inference()."""
        return dict(
            particle                 = self.particle,
            n_iterations             = 1 if self.init_only else self.n_iterations,
            min_distance            = self.min_distance,
            optimizer_type           = self.optimizer.name,
            learning_rate            = self.optimizer.lr,
            lr_min                   = self.optimizer.lr_min,
            gradient_clip            = self.optimizer.gradient_clip,
            reparam_pmag             = self.optimizer.reparam_pmag,
            newton_pz                = self.optimizer.newton_pz,
            fix_pz                   = self.optimizer.fix_pz,
            ke_bounds                = (self.optimizer.ke_min, self.optimizer.ke_max),
            avg_grad                 = self.sampling.avg_grad,
            avg_grad_batch_size      = self.sampling.batch_size,
            fixed_z                  = self.sampling.fixed_z,
            ddim_steps_standard      = self.sampling.ddim_steps_standard,
            ddim_steps_gradient      = self.sampling.ddim_steps_gradient,
            loss_type                = self.loss.name,
            loss_fn                  = self.loss_fn() if self.loss.kwargs else None,
            init_pz                  = self.init.init_pz,
            renoise                  = self.renoise.frac,
            renoise_schedule         = self.renoise.schedule,
            renoise_min              = self.renoise.min,
            renoise_step_ref         = self.renoise.step_ref,
            renoise_truth_init       = self.renoise.truth_init,
            renoise_truth_every_step = self.renoise.truth_every_step,
            renoise_scale_steps      = self.renoise.scale_steps,
            renoise_min_steps        = self.renoise.min_steps,
            renoise_per_track_latent = self.renoise.per_track_latent,
            particles                = self.mixed_particles(),
            track_ke_bounds          = self.track_ke_bounds() if self.mixed_particles() else None,
        )


def merge_configs(schema, sources=(), overrides=()):
    """
    Merge YAML files / dicts, then `key=value` overrides, onto a structured schema.

    Returns an OmegaConf DictConfig (interpolations unresolved); convert with
    OmegaConf.to_object() to get the dataclass instance.
    """
    cfg = OmegaConf.structured(schema)
    for src in sources:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(src) if isinstance(src, str) else src)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    return cfg


def particle_ke_bounds(particle):
    """(ke_min, ke_max) of a particle's defaults: OptimizerConfig, then its particles/<p>.yaml."""
    opt = OmegaConf.structured(OptimizerConfig)
    path = particle_config_file(particle)
    if path is not None:
        opt = OmegaConf.merge(opt, OmegaConf.load(path).get('optimizer', {}))
    return (opt.ke_min, opt.ke_max)


def particle_config_file(particle):
    """configs/inference/particles/<particle>.yaml (settings that differ from the proton defaults), or None."""
    path = os.path.join(PARTICLE_CONFIG_DIR, f'{particle}.yaml')
    return path if os.path.exists(path) else None


def with_particle_defaults(schema, sources, overrides, defaults_index, key=None):
    """
    merge_configs(), with the particle's config file inserted after sources[defaults_index].

    The particle is read from a first merge of everything, so it can be set in any file or
    override; the second merge then puts its file just after the defaults, below every
    user-supplied file and override. `key` is where the InferenceConfig sits in `schema`
    (e.g. 'inference' for a study's RunConfig), None when schema is InferenceConfig itself.
    """
    sources = list(sources)
    merged = merge_configs(schema, sources, overrides)
    particle_file = particle_config_file((merged[key] if key else merged).particle)
    if particle_file is None:
        return merged
    particle_cfg = OmegaConf.load(particle_file)
    sources.insert(defaults_index + 1, {key: particle_cfg} if key else particle_cfg)
    return merge_configs(schema, sources, overrides)


def load_inference_config(*yaml_files, overrides=()):
    """
    InferenceConfig from zero or more YAML files plus `key=value` overrides, with the
    particle's defaults (see module docstring) merged in after configs/inference/default.yaml,
    or first when default.yaml is not among the files.
    """
    real = [os.path.realpath(f) if isinstance(f, str) else None for f in yaml_files]
    defaults = os.path.realpath(INFERENCE_DEFAULTS)
    defaults_index = real.index(defaults) if defaults in real else -1
    return OmegaConf.to_object(with_particle_defaults(InferenceConfig, yaml_files, overrides, defaults_index))


def to_yaml(cfg):
    """YAML text for a config dataclass (or DictConfig)."""
    return OmegaConf.to_yaml(cfg if OmegaConf.is_config(cfg) else OmegaConf.structured(cfg))
