import time
from typing import Protocol

import numpy as np

from asbr_rl.config import EPS
from asbr_rl.env import ReservationAwareEnv
from asbr_rl.instance import Instance
from asbr_rl.static_planner import certified_static_planner


class Policy(Protocol):
    def select_action(self, env: ReservationAwareEnv, rng: np.random.Generator) -> int:
        ...


class StaticReference:
    """Fixed-order static plan reference mu with O(|U| n) closed-form V^mu and Q^mu (Lemma 5)."""

    def __init__(self, inst: Instance, static_plan: list[tuple[int, int]] | None = None) -> None:
        self.inst = inst
        if static_plan is None:
            plan_res = certified_static_planner(inst)
            static_plan = plan_res.assignment
        self.static_plan: list[tuple[int, int]] = list(static_plan)
        self.mand_sorted: list[int] = [int(i) for i in inst.mandatory_indices]

    def planned_continuation(self, selected: np.ndarray, slack: float) -> list[tuple[int, int]]:
        """Scan fixed static plan once using only (S, D) — never depends on realized coverage C(psi)."""
        sel = set(int(i) for i in np.flatnonzero(selected))
        d_rem = float(slack)
        cont: list[tuple[int, int]] = []
        for i, l in self.static_plan:
            if i not in sel:
                cost = float(self.inst.flex_costs[i, l])
                if cost <= d_rem + EPS:
                    cont.append((i, l))
                    sel.add(i)
                    d_rem -= cost
        for i in self.mand_sorted:
            if i not in sel:
                cont.append((i, 0))
                sel.add(i)
        return cont

    def reference_action(self, env: ReservationAwareEnv) -> int:
        cont = self.planned_continuation(env.selected, env.slack)
        if not cont:
            return env.stop_action
        return env.encode_action(cont[0])

    def _eval_plan_on_uncovered(
        self,
        actions: list[tuple[int, int]],
        covered: np.ndarray,
    ) -> float:
        if not actions:
            return 0.0
        uncov = ~covered
        if not bool(np.any(uncov)):
            return 0.0
        provs = [i for i, _ in actions]
        lvls = [l for _, l in actions]
        prod_miss = np.prod(1.0 - self.inst.probs[provs, lvls, :][:, uncov], axis=0)
        return float(np.sum(self.inst.weights[uncov] * (1.0 - prod_miss)))

    def v_mu(self, selected: np.ndarray, covered: np.ndarray, slack: float) -> float:
        """Closed-form continuation value V^mu(s) from Eq. (25)."""
        cont = self.planned_continuation(selected, slack)
        return self._eval_plan_on_uncovered(cont, covered)

    def q_mu(
        self,
        selected: np.ndarray,
        covered: np.ndarray,
        slack: float,
        action: tuple[int, int] | None,
    ) -> float:
        """Closed-form action value Q^mu(s, a) from Eq. (26); Q^mu(s, STOP) = 0."""
        if action is None:
            return 0.0
        prov, lvl = action
        next_sel = selected.copy()
        next_sel[prov] = True
        next_slack = float(slack) - float(self.inst.flex_costs[prov, lvl])
        cont_next = self.planned_continuation(next_sel, next_slack)
        return self._eval_plan_on_uncovered([(prov, lvl)] + cont_next, covered)

    def certify(
        self,
        env: ReservationAwareEnv,
        proposed_action: int,
        epsilon: float = 0.0,
    ) -> tuple[int, bool]:
        """Algorithm 2 gate: accept proposal iff Q^mu(s, a_hat) >= V^mu(s) - epsilon."""
        decoded = env.decode_action(proposed_action)
        v_val = self.v_mu(env.selected, env.covered, env.slack)
        q_val = self.q_mu(env.selected, env.covered, env.slack, decoded)
        if q_val >= v_val - epsilon - 1e-12:
            return proposed_action, True
        return self.reference_action(env), False


class StaticReferencePolicy:
    """Method (i): Open-loop static reference mu."""

    def __init__(self, ref: StaticReference) -> None:
        self.ref = ref

    def select_action(self, env: ReservationAwareEnv, rng: np.random.Generator) -> int:
        return self.ref.reference_action(env)


class RandomMaskedPolicy:
    """Uniform random policy over valid M_BR actions (used for Theorem 1 & 7 verification)."""

    def select_action(self, env: ReservationAwareEnv, rng: np.random.Generator) -> int:
        valid = np.flatnonzero(env.action_mask())
        return int(rng.choice(valid))


class BRAdaptiveGreedyPolicy:
    """Method (ii): Reservation-aware adaptive greedy ranking M_BR by Delta / full cost c."""

    def select_action(self, env: ReservationAwareEnv, rng: np.random.Generator) -> int:
        mask = env.action_mask()
        delta, _ = env.compute_marginal_features()
        best_act = -1
        best_score = -1.0

        for idx in np.flatnonzero(mask[:-1]):
            i, l = env.decode_action(int(idx))  # type: ignore[misc]
            score = float(delta[i, l]) / float(env.inst.costs[i, l])
            if score > best_score:
                best_score = score
                best_act = int(idx)

        if mask[-1] and best_score <= 1e-12:
            return env.stop_action
        if best_act < 0:
            valid = np.flatnonzero(mask)
            return int(valid[0])
        return best_act


class VirtualBaselineGreedyPolicy:
    """Method (iii): Virtual-baseline adaptive greedy on E' (defers mandatory level-0 to STOP)."""

    def select_action(self, env: ReservationAwareEnv, rng: np.random.Generator) -> int:
        mask = env.action_mask()
        _, m_psi = env.compute_marginal_features()
        best_act = -1
        best_score = 0.0

        for idx in np.flatnonzero(mask[:-1]):
            i, l = env.decode_action(int(idx))  # type: ignore[misc]
            # Virtual-baseline excludes minimum-price mandatory actions (i in P, l == 0) until the end.
            if env.inst.mandatory[i] and l == 0:
                continue
            d_cost = float(env.inst.flex_costs[i, l])
            score = float(m_psi[i, l]) / d_cost
            if score > best_score + 1e-12:
                best_score = score
                best_act = int(idx)

        if best_act >= 0:
            return best_act

        rem_mand = np.flatnonzero(env.remaining_mandatory)
        if len(rem_mand) > 0:
            return env.encode_action((int(rem_mand[0]), 0))
        return env.stop_action


class MandatoryFirstGreedyPolicy:
    """Method (iv): Commit all mandatory providers first (ranked by Delta / c), then optional."""

    def select_action(self, env: ReservationAwareEnv, rng: np.random.Generator) -> int:
        mask = env.action_mask()
        delta, _ = env.compute_marginal_features()
        rem_mand = np.flatnonzero(env.remaining_mandatory)

        if len(rem_mand) > 0:
            best_act = -1
            best_score = -1.0
            for idx in np.flatnonzero(mask[:-1]):
                i, l = env.decode_action(int(idx))  # type: ignore[misc]
                if not env.inst.mandatory[i]:
                    continue
                score = float(delta[i, l]) / float(env.inst.costs[i, l])
                if score > best_score:
                    best_score = score
                    best_act = int(idx)
            assert best_act >= 0
            return best_act

        best_act = -1
        best_score = 0.0
        for idx in np.flatnonzero(mask[:-1]):
            i, l = env.decode_action(int(idx))  # type: ignore[misc]
            score = float(delta[i, l]) / float(env.inst.costs[i, l])
            if score > best_score + 1e-12:
                best_score = score
                best_act = int(idx)
        return best_act if best_act >= 0 else env.stop_action


class RolloutPolicy:
    """Method (v): Closed-form 1-step rollout pi^R (Prop. prop:rollout) and depth-k lookahead."""

    def __init__(
        self,
        ref: StaticReference,
        depth: int = 1,
        max_candidates: int | None = None,
        time_budget_s: float | None = None,
        tie_break: str = "random",
    ) -> None:
        if depth < 1:
            raise ValueError("Rollout depth must be >= 1.")
        self.ref = ref
        self.depth = depth
        self.max_candidates = max_candidates
        self.time_budget_s = time_budget_s
        self.tie_break = tie_break

    def _admissible_actions(
        self,
        selected: np.ndarray,
        slack: float,
    ) -> list[tuple[int, int] | None]:
        inst = self.ref.inst
        actions: list[tuple[int, int] | None] = []
        for i in range(inst.n_providers):
            if selected[i]:
                continue
            for l in range(int(inst.num_levels[i])):
                if float(inst.flex_costs[i, l]) <= slack + EPS:
                    actions.append((i, l))
        if not bool(np.any(inst.mandatory & (~selected))):
            actions.append(None)
        return actions

    def _select_candidates(
        self,
        selected: np.ndarray,
        covered: np.ndarray,
        slack: float,
        actions: list[tuple[int, int] | None],
    ) -> list[tuple[int, int] | None]:
        if self.max_candidates is None or len(actions) <= self.max_candidates:
            return actions
        scored = [(self.ref.q_mu(selected, covered, slack, a), a) for a in actions]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [a for _, a in scored[: self.max_candidates]]

    def _value_at_depth(
        self,
        selected: np.ndarray,
        covered: np.ndarray,
        slack: float,
        depth: int,
        deadline: float | None,
    ) -> float:
        if depth <= 0 or (deadline is not None and time.perf_counter() >= deadline):
            return self.ref.v_mu(selected, covered, slack)

        actions = self._admissible_actions(selected, slack)
        if not actions:
            return 0.0

        if depth == 1:
            return max(self.ref.q_mu(selected, covered, slack, a) for a in actions)

        candidates = self._select_candidates(selected, covered, slack, actions)
        best_val = -np.inf
        for a in candidates:
            val = self._q_at_depth(selected, covered, slack, a, depth, deadline)
            if val > best_val:
                best_val = val
        return best_val

    def _q_at_depth(
        self,
        selected: np.ndarray,
        covered: np.ndarray,
        slack: float,
        action: tuple[int, int] | None,
        depth: int,
        deadline: float | None,
    ) -> float:
        if action is None:
            return 0.0
        if depth <= 1 or (deadline is not None and time.perf_counter() >= deadline):
            return self.ref.q_mu(selected, covered, slack, action)

        inst = self.ref.inst
        prov, lvl = action
        next_sel = selected.copy()
        next_sel[prov] = True
        next_slack = float(slack) - float(inst.flex_costs[prov, lvl])

        exp_val = 0.0
        for k, pk in enumerate(inst.type_probs[prov]):
            if pk <= 0.0:
                continue
            out = inst.type_outcomes[prov][k, lvl]
            new_bits = out & (~covered)
            imm_gain = float(np.sum(inst.weights[new_bits]))
            next_cov = covered | out
            cont_val = self._value_at_depth(next_sel, next_cov, next_slack, depth - 1, deadline)
            exp_val += float(pk) * (imm_gain + cont_val)
        return exp_val

    def select_action(self, env: ReservationAwareEnv, rng: np.random.Generator) -> int:
        deadline = (
            time.perf_counter() + self.time_budget_s
            if self.time_budget_s is not None
            else None
        )
        actions = self._admissible_actions(env.selected, env.slack)
        if self.depth > 1:
            actions = self._select_candidates(env.selected, env.covered, env.slack, actions)

        scores = [
            self._q_at_depth(env.selected, env.covered, env.slack, a, self.depth, deadline)
            for a in actions
        ]
        max_score = max(scores)
        tied = [actions[i] for i, sc in enumerate(scores) if sc >= max_score - 1e-11]
        if self.tie_break == "random" and len(tied) > 1:
            chosen = tied[int(rng.integers(0, len(tied)))]
        else:
            chosen = tied[0]
        return env.encode_action(chosen)


class CertifiedPolicyWrapper:
    """Algorithm 2 wrapper certifying any actor policy against StaticReference."""

    def __init__(
        self,
        actor: Policy,
        ref: StaticReference,
        epsilon: float = 0.0,
    ) -> None:
        self.actor = actor
        self.ref = ref
        self.epsilon = epsilon
        self.accepted_steps: int = 0
        self.total_steps: int = 0

    def reset_stats(self) -> None:
        self.accepted_steps = 0
        self.total_steps = 0

    def select_action(self, env: ReservationAwareEnv, rng: np.random.Generator) -> int:
        proposal = self.actor.select_action(env, rng)
        action, accepted = self.ref.certify(env, proposal, self.epsilon)
        self.total_steps += 1
        if accepted:
            self.accepted_steps += 1
        return action
