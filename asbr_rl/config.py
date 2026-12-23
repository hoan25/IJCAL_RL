from dataclasses import dataclass, field


EPS = 1e-9
ALPHA_SARPATWAR = (1.0 - 2.718281828459045 ** -2) / 2.0


@dataclass(frozen=True)
class GeneratorConfig:
    """Parameters controlling synthetic SC-CASRA instance generation (Table 1)."""

    n_providers: int = 20
    n_demands: int = 30
    mandatory_ratio: float = 0.25
    rho_p: float = 0.5
    n_levels: int = 5
    n_types: int = 4
    coverage_structure: str = "overlapping"  # "sparse" | "overlapping"
    outcome_variance: str = "high"  # "low" | "high"
    upgrade_structure: str = "large"  # "small" | "large"
    correlated_types: bool = False
    corr_strength: float = 0.8
    unseen_distribution: bool = False


@dataclass(frozen=True)
class ModelConfig:
    """Submodular-aware actor-critic architecture hyperparameters."""

    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    actor_type: str = "flat"  # "flat" | "factorized"
    use_mandatory_feature: bool = True
    use_mpsi_feature: bool = True
    init_beta: float = 1.0
    temperature: float = 1.0


@dataclass(frozen=True)
class PPOConfig:
    """Masked PPO training hyperparameters (gamma=1.0 is required by Prop. 5)."""

    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 7e-4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    batch_episodes: int = 32
    minibatch_size: int = 64
    total_updates: int = 120
    reward_mode: str = "shaped"  # "shaped" | "raw"
    mask_mode: str = "br"  # "br" | "budget_only" | "none"
    penalty_budget: float = 2.0
    penalty_mandatory: float = 2.0
    checkpoint_every: int = 20


@dataclass(frozen=True)
class RolloutConfig:
    """Rollout baseline settings for matched-compute evaluation."""

    depths: tuple[int, ...] = (1, 2, 3)
    max_candidates: int | None = None
    time_budget_s: float | None = None
    tie_break: str = "random"  # "first" | "random"


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level configuration for Table 1, ablations, and multi-seed runs."""

    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    n_eval_instances: int = 20
    n_eval_rollouts: int = 16
    cert_epsilon: float = 0.0
    checkpoint_dir: str = "checkpoints"
    device: str = "auto"
    table1_n: tuple[int, ...] = (20, 50, 100, 200)
    table1_mandatory_ratios: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5)
    table1_rho_p: tuple[float, ...] = (0.2, 0.5, 0.8, 0.95)
    table1_levels: tuple[int, ...] = (3, 5, 10, 20)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
