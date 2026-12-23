from dataclasses import dataclass
from typing import Any

import numpy as np

from asbr_rl.config import EPS
from asbr_rl.instance import Instance


@dataclass(frozen=True)
class StepResult:
    raw_reward: float
    shaped_reward: float
    done: bool
    info: dict[str, Any]


class ReservationAwareEnv:
    """Adaptive SC-CASRA MDP supporting exact M_BR, budget-only, and unmasked modes."""

    def __init__(
        self,
        instance: Instance,
        mask_mode: str = "br",
        penalty_budget: float = 2.0,
        penalty_mandatory: float = 2.0,
    ) -> None:
        if mask_mode not in {"br", "budget_only", "none"}:
            raise ValueError(f"Unknown mask_mode: {mask_mode}")
        self.inst = instance
        self.mask_mode = mask_mode
        self.penalty_budget = penalty_budget
        self.penalty_mandatory = penalty_mandatory
        self.stop_action = instance.n_providers * instance.max_levels

        self.phi: np.ndarray = np.zeros(instance.n_providers, dtype=np.int64)
        self.assignment: list[tuple[int, int]] = []
        self.selected: np.ndarray = np.zeros(instance.n_providers, dtype=bool)
        self.selected_level: np.ndarray = np.full(instance.n_providers, -1, dtype=np.int64)
        self.realized_cov: np.ndarray = np.zeros((instance.n_providers, instance.n_demands), dtype=bool)
        self.covered: np.ndarray = np.zeros(instance.n_demands, dtype=bool)
        self.commit_steps: dict[int, int] = {}
        self.step_count: int = 0
        self.psi_0: float = 0.0
        self.current_psi: float = 0.0
        self.done: bool = False
        self._shaped_sum: float = 0.0

    def reset(
        self,
        rng: np.random.Generator | None = None,
        phi: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Reset episode with either a supplied realization phi or a freshly sampled one."""
        if phi is not None:
            self.phi = np.asarray(phi, dtype=np.int64).copy()
        else:
            if rng is None:
                raise ValueError("Either rng or phi must be provided to reset().")
            self.phi = self.inst.sample_realization(rng)

        self.assignment = []
        self.selected = np.zeros(self.inst.n_providers, dtype=bool)
        self.selected_level = np.full(self.inst.n_providers, -1, dtype=np.int64)
        self.realized_cov = np.zeros((self.inst.n_providers, self.inst.n_demands), dtype=bool)
        self.covered = np.zeros(self.inst.n_demands, dtype=bool)
        self.commit_steps = {}
        self.step_count = 0
        self.done = False
        self._shaped_sum = 0.0
        self.psi_0 = self.compute_potential()
        self.current_psi = self.psi_0
        return self.get_state()

    @property
    def spent_cost(self) -> float:
        return sum(float(self.inst.costs[i, l]) for i, l in self.assignment)

    @property
    def spent_flex_cost(self) -> float:
        return sum(float(self.inst.flex_costs[i, l]) for i, l in self.assignment)

    @property
    def remaining_budget(self) -> float:
        return self.inst.budget - self.spent_cost

    @property
    def remaining_mandatory(self) -> np.ndarray:
        return self.inst.mandatory & (~self.selected)

    @property
    def reserve(self) -> float:
        return float(np.sum(self.inst.c_min[self.remaining_mandatory]))

    @property
    def slack(self) -> float:
        # Recompute from Eq. (9) directly instead of incremental subtraction to avoid float drift.
        return self.inst.flexible_budget - self.spent_flex_cost

    @property
    def covered_weight(self) -> float:
        return float(np.sum(self.inst.weights[self.covered]))

    def decode_action(self, action_idx: int) -> tuple[int, int] | None:
        if action_idx == self.stop_action:
            return None
        l_max = self.inst.max_levels
        return action_idx // l_max, action_idx % l_max

    def encode_action(self, action: tuple[int, int] | None) -> int:
        if action is None:
            return self.stop_action
        return action[0] * self.inst.max_levels + action[1]

    def action_mask(self) -> np.ndarray:
        """Boolean mask of length (n * L_max + 1) over provider-level pairs and STOP."""
        unselected = (~self.selected)[:, None]
        valid = unselected & self.inst.level_valid
        no_mand_left = not bool(np.any(self.remaining_mandatory))

        if self.mask_mode == "br":
            d_t = self.slack
            assert d_t >= -EPS, f"Reservation slack became negative: {d_t}"
            pair_mask = valid & (self.inst.flex_costs <= d_t + EPS)
            stop_ok = no_mand_left
        elif self.mask_mode == "budget_only":
            b_t = self.remaining_budget
            pair_mask = valid & (self.inst.costs <= b_t + EPS)
            stop_ok = True
        else:
            pair_mask = valid
            stop_ok = True

        mask = np.empty(self.stop_action + 1, dtype=bool)
        mask[:-1] = pair_mask.reshape(-1)
        mask[-1] = stop_ok
        if self.mask_mode == "br":
            assert bool(np.any(mask)), "Reservation-aware mask must never be empty."
        return mask

    def compute_potential(self) -> float:
        """Completion-aware potential Psi(psi_t) from Eq. (22); empty product equals 1."""
        uncov = ~self.covered
        if not bool(np.any(uncov)):
            return self.covered_weight
        rem_mand = np.flatnonzero(self.remaining_mandatory)
        if len(rem_mand) == 0:
            return self.covered_weight
        prod_miss = np.prod(1.0 - self.inst.probs[rem_mand, 0, :][:, uncov], axis=0)
        return self.covered_weight + float(np.sum(self.inst.weights[uncov] * (1.0 - prod_miss)))

    def compute_marginal_features(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact Delta(a | psi_t) (Eq. 17) and m_Psi(a | psi_t) (Eqs. 23-24)."""
        n, l_max = self.inst.n_providers, self.inst.max_levels
        uncov = ~self.covered
        delta = np.zeros((n, l_max), dtype=np.float64)
        m_psi = np.zeros((n, l_max), dtype=np.float64)

        if not bool(np.any(uncov)):
            return delta, m_psi

        w_uncov = self.inst.weights[uncov]
        p_uncov = self.inst.probs[:, :, uncov]
        delta = np.tensordot(p_uncov, w_uncov, axes=([2], [0]))

        rem_mand = np.flatnonzero(self.remaining_mandatory)
        if len(rem_mand) == 0:
            m_psi = delta.copy()
        else:
            p_mand_min = self.inst.probs[rem_mand, 0, :][:, uncov]  # (|P_t|, |uncov|)
            one_minus = 1.0 - p_mand_min
            prod_all = np.prod(one_minus, axis=0)
            w_eff = w_uncov * prod_all
            m_psi = np.tensordot(p_uncov, w_eff, axes=([2], [0]))

            # Compute leave-one-out products via prefix/suffix to avoid division by zero when p = 1.
            k_m = len(rem_mand)
            prefix = np.ones((k_m, one_minus.shape[1]), dtype=np.float64)
            suffix = np.ones((k_m, one_minus.shape[1]), dtype=np.float64)
            for idx in range(1, k_m):
                prefix[idx] = prefix[idx - 1] * one_minus[idx - 1]
            for idx in range(k_m - 2, -1, -1):
                suffix[idx] = suffix[idx + 1] * one_minus[idx + 1]
            loo_prod = prefix * suffix

            for idx, prov in enumerate(rem_mand):
                diff_p = p_uncov[prov] - p_uncov[prov, 0:1, :]
                m_psi[prov] = np.sum(diff_p * (w_uncov * loo_prod[idx])[None, :], axis=1)

        delta = np.where(self.inst.level_valid & (~self.selected)[:, None], delta, 0.0)
        m_psi = np.where(self.inst.level_valid & (~self.selected)[:, None], m_psi, 0.0)
        return delta, m_psi

    def step(self, action_idx: int) -> StepResult:
        """Execute one contract or STOP; reveal outcome only after action is chosen (A3, A4)."""
        assert not self.done, "Cannot step a terminated episode."
        mask = self.action_mask()
        if not mask[action_idx]:
            raise ValueError(f"Action {action_idx} is invalid under mask_mode={self.mask_mode}.")

        decoded = self.decode_action(action_idx)
        if decoded is None:
            self.done = True
            if self.mask_mode == "br":
                assert not bool(np.any(self.remaining_mandatory)), "STOP with uncontracted mandatory providers."
                assert self.remaining_budget >= -EPS, "Budget exceeded under M_BR."
                assert abs(self._shaped_sum - (self.covered_weight - self.psi_0)) < 1e-6, (
                    "Proposition 5 telescoping identity violated."
                )
            return StepResult(
                raw_reward=0.0,
                shaped_reward=0.0,
                done=True,
                info=self._terminal_info(),
            )

        prov, lvl = decoded
        prev_cov_w = self.covered_weight
        prev_psi = self.current_psi

        self.assignment.append((prov, lvl))
        self.selected[prov] = True
        self.selected_level[prov] = lvl
        if self.inst.mandatory[prov]:
            self.commit_steps[prov] = self.step_count

        realized = self.inst.outcome_for(prov, lvl, self.phi)
        self.realized_cov[prov] = realized
        self.covered |= realized
        self.step_count += 1

        raw_reward = self.covered_weight - prev_cov_w
        self.current_psi = self.compute_potential()
        # Do not clip shaped_reward >= 0; negative shaped rewards are valid (Section 5.3).
        shaped_reward = self.current_psi - prev_psi
        self._shaped_sum += shaped_reward

        if self.mask_mode == "br":
            assert self.slack >= -EPS, f"Negative slack after valid M_BR step: {self.slack}"

        # Auto-terminate in non-BR modes if all providers are exhausted.
        if self.mask_mode != "br" and bool(np.all(self.selected)):
            self.done = True
            return StepResult(
                raw_reward=raw_reward,
                shaped_reward=shaped_reward,
                done=True,
                info=self._terminal_info(),
            )

        return StepResult(
            raw_reward=raw_reward,
            shaped_reward=shaped_reward,
            done=False,
            info={"state": self.get_state()},
        )

    def _terminal_info(self) -> dict[str, Any]:
        budget_ok = self.spent_cost <= self.inst.budget + EPS
        mand_missing = int(np.sum(self.remaining_mandatory))
        mand_ok = mand_missing == 0
        feasible = budget_ok and mand_ok
        budget_excess = max(0.0, self.spent_cost - self.inst.budget)
        penalty = (
            self.penalty_budget * (budget_excess / max(self.inst.budget, EPS))
            + self.penalty_mandatory * mand_missing
        )

        denom = max(1, self.step_count)
        commit_diagnostics: dict[int, dict[str, float]] = {}
        for i in self.inst.mandatory_indices:
            ii = int(i)
            lvl = int(self.selected_level[ii])
            li = int(self.inst.num_levels[ii])
            commit_diagnostics[ii] = {
                "norm_step": self.commit_steps[ii] / denom if ii in self.commit_steps else 1.0,
                "level": float(lvl),
                "norm_level": (lvl / (li - 1)) if (lvl >= 0 and li > 1) else 0.0,
            }

        final_util = self.covered_weight
        return {
            "final_utility": final_util,
            "residual_utility": final_util - self.inst.baseline_utility,
            "feasible": feasible,
            "budget_ok": budget_ok,
            "mandatory_complete": mand_ok,
            "missing_mandatory": mand_missing,
            "budget_excess": budget_excess,
            "penalty": penalty,
            "steps": self.step_count,
            "assignment": list(self.assignment),
            "commit_diagnostics": commit_diagnostics,
        }

    def get_state(self) -> dict[str, Any]:
        return {
            "assignment": list(self.assignment),
            "selected": self.selected.copy(),
            "selected_level": self.selected_level.copy(),
            "covered": self.covered.copy(),
            "realized_cov": self.realized_cov.copy(),
            "remaining_budget": self.remaining_budget,
            "reserve": self.reserve,
            "slack": self.slack,
            "remaining_mandatory": self.remaining_mandatory.copy(),
            "mask": self.action_mask(),
            "step_count": self.step_count,
        }
