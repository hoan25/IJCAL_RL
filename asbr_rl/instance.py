from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from asbr_rl.config import EPS, GeneratorConfig


@dataclass
class Instance:
    """SC-CASRA adaptive resource-coverage instance with exact finite-type outcomes."""

    costs: np.ndarray  # (n, L_max), inf for invalid levels >= L_i
    num_levels: np.ndarray  # (n,) int
    mandatory: np.ndarray  # (n,) bool
    weights: np.ndarray  # (m,) float >= 0
    budget: float
    type_probs: list[np.ndarray]  # len n; each (K_i,) summing to 1
    type_outcomes: list[np.ndarray]  # len n; each (K_i, L_i, m) bool
    correlated_types: bool = False
    corr_strength: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        self.costs = np.asarray(self.costs, dtype=np.float64)
        self.num_levels = np.asarray(self.num_levels, dtype=np.int64)
        self.mandatory = np.asarray(self.mandatory, dtype=bool)
        self.weights = np.asarray(self.weights, dtype=np.float64)
        self.budget = float(self.budget)

        n, l_max = self.costs.shape
        m = self.weights.shape[0]
        assert np.all(self.weights >= 0.0), "Demand weights must be nonnegative."
        assert np.all(self.num_levels >= 1) and np.all(self.num_levels <= l_max)

        self.level_valid = np.arange(l_max)[None, :] < self.num_levels[:, None]
        self.probs = np.zeros((n, l_max, m), dtype=np.float64)

        for i in range(n):
            li = int(self.num_levels[i])
            pi_k = np.asarray(self.type_probs[i], dtype=np.float64)
            outcomes = np.asarray(self.type_outcomes[i], dtype=bool)
            assert abs(pi_k.sum() - 1.0) < 1e-9 and np.all(pi_k >= 0.0)
            assert outcomes.shape == (len(pi_k), li, m)
            self.type_probs[i] = pi_k
            self.type_outcomes[i] = outcomes
            # Compute marginal coverage probabilities directly from latent types for exact consistency.
            p_i = np.tensordot(pi_k, outcomes.astype(np.float64), axes=([0], [0]))
            assert np.all(p_i >= -1e-12) and np.all(p_i <= 1.0 + 1e-12)
            assert li == 1 or np.all(np.diff(p_i, axis=0) >= -1e-12), (
                f"Ordered coverage violated for provider {i}."
            )
            assert li == 1 or np.all(np.diff(self.costs[i, :li]) > 0.0), (
                f"Costs must be strictly increasing for provider {i}."
            )
            assert self.costs[i, 0] > 0.0, "Minimum cost must be strictly positive."
            self.probs[i, :li, :] = np.clip(p_i, 0.0, 1.0)

        self.c_min = self.costs[:, 0].copy()
        self.c_p = float(np.sum(self.c_min[self.mandatory]))
        assert self.budget >= self.c_p - EPS, (
            f"Infeasible instance: budget {self.budget} < C_P {self.c_p}."
        )
        self.flexible_budget = max(0.0, self.budget - self.c_p)
        self.rho_p = self.c_p / self.budget if self.budget > 0.0 else 0.0

        self.flex_costs = self.costs - np.where(self.mandatory[:, None], self.c_min[:, None], 0.0)
        self.flex_costs = np.where(self.level_valid, np.maximum(0.0, self.flex_costs), np.inf)
        self.standalone_benefits = np.tensordot(self.probs, self.weights, axes=([2], [0]))
        self.p0 = np.where(self.mandatory[:, None], self.probs[:, 0, :], 0.0)
        self.baseline_miss = np.prod(1.0 - self.p0, axis=0)
        self.baseline_utility = float(np.sum(self.weights * (1.0 - self.baseline_miss)))
        self.total_weight = float(np.sum(self.weights))

    @property
    def n_providers(self) -> int:
        return int(self.costs.shape[0])

    @property
    def max_levels(self) -> int:
        return int(self.costs.shape[1])

    @property
    def n_demands(self) -> int:
        return int(self.weights.shape[0])

    @property
    def mandatory_indices(self) -> np.ndarray:
        return np.flatnonzero(self.mandatory)

    def expected_utility(self, assignment: list[tuple[int, int]]) -> float:
        """Exact expected coverage F_bar(A) for a feasible assignment (Eq. 3)."""
        if not assignment:
            return 0.0
        provs = [i for i, _ in assignment]
        assert len(provs) == len(set(provs)), "Duplicate provider in assignment."
        lvls = [l for _, l in assignment]
        miss = np.prod(1.0 - self.probs[provs, lvls, :], axis=0)
        return float(np.sum(self.weights * (1.0 - miss)))

    def sample_realization(self, rng: np.random.Generator) -> np.ndarray:
        """Sample latent type index phi_i for every provider i (exact marginals under A1 or copula)."""
        n = self.n_providers
        if not self.correlated_types or self.corr_strength <= 0.0:
            return np.array(
                [int(rng.choice(len(self.type_probs[i]), p=self.type_probs[i])) for i in range(n)],
                dtype=np.int64,
            )

        # Gaussian copula preserves exact per-provider marginals while correlating latent types across providers.
        z_global = float(rng.standard_normal())
        eps = rng.standard_normal(n)
        rho = float(np.clip(self.corr_strength, 0.0, 0.999))
        u_vals = norm.cdf(np.sqrt(rho) * z_global + np.sqrt(1.0 - rho) * eps)
        phi = np.empty(n, dtype=np.int64)
        for i in range(n):
            cdf = np.cumsum(self.type_probs[i])
            phi[i] = int(min(np.searchsorted(cdf, u_vals[i], side="right"), len(cdf) - 1))
        return phi

    def outcome_for(self, provider: int, level: int, phi: np.ndarray) -> np.ndarray:
        return self.type_outcomes[provider][int(phi[provider]), level]


def make_example1() -> Instance:
    """Example 1 (Deferring an upgrade): OPT_static = 2.5, OPT_vb = OPT_ad = 3.0."""
    costs = np.array(
        [
            [4.0, 8.0],  # m: mandatory
            [2.0, np.inf],  # x: optional
            [4.0, np.inf],  # y: optional
        ],
        dtype=np.float64,
    )
    num_levels = np.array([2, 1, 1], dtype=np.int64)
    mandatory = np.array([True, False, False], dtype=bool)
    weights = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    type_probs = [
        np.array([1.0]),
        np.array([0.5, 0.5]),
        np.array([1.0]),
    ]
    type_outcomes = [
        np.array([[[True, False, False], [True, True, False]]], dtype=bool),
        np.array([[[False, True, False]], [[False, False, True]]], dtype=bool),
        np.array([[[False, False, True]]], dtype=bool),
    ]
    return Instance(
        costs=costs,
        num_levels=num_levels,
        mandatory=mandatory,
        weights=weights,
        budget=10.0,
        type_probs=type_probs,
        type_outcomes=type_outcomes,
        name="example1_defer",
    )


def make_example2() -> Instance:
    """Example 2 (Early lock-in): OPT_static = OPT_vb = 1.5, OPT_ad = 2.0."""
    costs = np.array(
        [
            [1.0],  # m: mandatory
            [1.0],  # x: optional
            [1.0],  # y: optional
        ],
        dtype=np.float64,
    )
    num_levels = np.array([1, 1, 1], dtype=np.int64)
    mandatory = np.array([True, False, False], dtype=bool)
    weights = np.array([1.0, 1.0], dtype=np.float64)
    type_probs = [
        np.array([0.5, 0.5]),
        np.array([1.0]),
        np.array([1.0]),
    ]
    type_outcomes = [
        np.array([[[True, False]], [[False, True]]], dtype=bool),
        np.array([[[True, False]]], dtype=bool),
        np.array([[[False, True]]], dtype=bool),
    ]
    return Instance(
        costs=costs,
        num_levels=num_levels,
        mandatory=mandatory,
        weights=weights,
        budget=2.0,
        type_probs=type_probs,
        type_outcomes=type_outcomes,
        name="example2_lockin",
    )


def generate_instance(cfg: GeneratorConfig, rng: np.random.Generator, name: str = "") -> Instance:
    """Generate a synthetic SC-CASRA instance matching all Table 1 experimental factors."""
    n = cfg.n_providers
    m = cfg.n_demands
    l_max = cfg.n_levels
    k_types = cfg.n_types

    n_mand = int(round(cfg.mandatory_ratio * n))
    if cfg.mandatory_ratio > 0.0:
        n_mand = max(1, min(n, n_mand))
    mandatory = np.zeros(n, dtype=bool)
    if n_mand > 0:
        mand_ids = rng.choice(n, size=n_mand, replace=False)
        mandatory[mand_ids] = True

    if cfg.unseen_distribution:
        weights = rng.lognormal(mean=0.0, sigma=0.6, size=m)
        base_costs = rng.uniform(0.5, 5.0, size=n)
    else:
        weights = rng.uniform(0.5, 2.0, size=m)
        base_costs = rng.uniform(1.0, 3.0, size=n)

    num_levels = np.full(n, l_max, dtype=np.int64)
    costs = np.full((n, l_max), np.inf, dtype=np.float64)
    for i in range(n):
        if l_max == 1:
            costs[i, 0] = base_costs[i]
        else:
            max_mult = rng.uniform(2.0, 4.5) if not cfg.unseen_distribution else rng.uniform(1.5, 6.0)
            steps = rng.uniform(0.5, 1.5, size=l_max - 1)
            cum = np.concatenate(([0.0], np.cumsum(steps) / np.sum(steps)))
            costs[i, :l_max] = base_costs[i] * (1.0 + (max_mult - 1.0) * cum)

    c_p = float(np.sum(costs[mandatory, 0]))
    if n_mand > 0:
        assert 0.0 < cfg.rho_p <= 1.0
        budget = c_p / cfg.rho_p
    else:
        budget = float(0.35 * np.sum(costs[:, 0]))

    # Demand affinity matrix controls sparse vs heavily overlapping coverage.
    if cfg.coverage_structure == "sparse":
        density = min(0.25, max(2.0 / m, 0.12))
    else:
        density = 0.55 if not cfg.unseen_distribution else 0.70

    type_probs: list[np.ndarray] = []
    type_outcomes: list[np.ndarray] = []

    for i in range(n):
        is_mand = bool(mandatory[i])
        li = int(num_levels[i])
        if is_mand and cfg.outcome_variance == "high":
            # Distinct failure/branch regimes create high variance and high value of early lock-in.
            pi_k = np.full(k_types, 1.0 / k_types, dtype=np.float64)
        else:
            raw_p = rng.dirichlet(np.full(k_types, 2.0))
            pi_k = raw_p / raw_p.sum()

        # Assign provider i a pool of reachable demands; upgrades expand coverage monotonically.
        pool_size = max(1, int(round(density * m)))
        pool = rng.choice(m, size=pool_size, replace=False)

        outcomes = np.zeros((k_types, li, m), dtype=bool)
        if is_mand:
            base_cov = 0.25 if cfg.upgrade_structure == "large" else 0.55
            top_cov = 0.90 if cfg.upgrade_structure == "large" else 0.70
        else:
            base_cov = 0.30
            top_cov = 0.85

        level_fracs = np.linspace(base_cov, top_cov, li)

        if is_mand and cfg.outcome_variance == "high":
            # Each type activates a distinct sub-cluster of the provider's demand pool.
            splits = np.array_split(pool, k_types)
            for k in range(k_types):
                active_k = splits[k]
                if len(active_k) == 0:
                    active_k = pool[:1]
                extra_k = np.setdiff1d(pool, active_k)
                rng.shuffle(extra_k)
                for l in range(li):
                    if l == 0:
                        n_take = max(1, int(round(level_fracs[0] * len(active_k) * 1.5)))
                        chosen = active_k[: min(len(active_k), n_take)]
                        outcomes[k, 0, chosen] = True
                    else:
                        outcomes[k, l] = outcomes[k, l - 1].copy()
                        target = int(round(level_fracs[l] * len(pool)))
                        need = max(0, target - int(outcomes[k, l].sum()))
                        if need > 0 and len(extra_k) > 0:
                            avail = extra_k[~outcomes[k, l, extra_k]]
                            outcomes[k, l, avail[:need]] = True
        else:
            # Low-variance regime: types share a common base set with small random perturbations.
            perm = rng.permutation(pool)
            for k in range(k_types):
                noise_scale = 0.08 if (is_mand and cfg.outcome_variance == "low") else 0.35
                scores = np.linspace(1.0, 0.0, len(perm)) + rng.uniform(-noise_scale, noise_scale, len(perm))
                order = perm[np.argsort(-scores)]
                for l in range(li):
                    n_cov = max(1, int(round(level_fracs[l] * len(order))))
                    if l > 0:
                        outcomes[k, l] = outcomes[k, l - 1].copy()
                    outcomes[k, l, order[:n_cov]] = True

        # Ensure strict monotonic inclusion across levels within every type (guarantees ordered coverage).
        for l in range(1, li):
            outcomes[:, l, :] |= outcomes[:, l - 1, :]

        if cfg.correlated_types:
            # Order types by total weighted coverage so positive Gaussian copula aligns provider quality.
            type_scores = np.tensordot(outcomes.astype(np.float64), weights, axes=([2], [0])).mean(axis=1)
            order_k = np.argsort(type_scores)
            outcomes = outcomes[order_k]
            pi_k = pi_k[order_k]

        type_probs.append(pi_k)
        type_outcomes.append(outcomes)

    return Instance(
        costs=costs,
        num_levels=num_levels,
        mandatory=mandatory,
        weights=weights,
        budget=budget,
        type_probs=type_probs,
        type_outcomes=type_outcomes,
        correlated_types=cfg.correlated_types,
        corr_strength=cfg.corr_strength if cfg.correlated_types else 0.0,
        name=name,
    )
