from functools import lru_cache

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from asbr_rl.instance import Instance


def solve_adaptive_upper_lp(
    inst: Instance,
    selected: np.ndarray | None = None,
    covered: np.ndarray | None = None,
    remaining_budget: float | None = None,
) -> float:
    """Solve adaptive coverage upper bound LP U_ad(s) from Eq. (30) (Lemma 6)."""
    if selected is None:
        selected = np.zeros(inst.n_providers, dtype=bool)
    if covered is None:
        covered = np.zeros(inst.n_demands, dtype=bool)
    if remaining_budget is None:
        remaining_budget = inst.budget

    w_cov = float(np.sum(inst.weights[covered]))
    uncov = np.flatnonzero(~covered)
    unselected = np.flatnonzero(~selected)
    if len(uncov) == 0 or len(unselected) == 0:
        return w_cov

    pairs: list[tuple[int, int]] = []
    for i in unselected:
        ii = int(i)
        for l in range(int(inst.num_levels[ii])):
            pairs.append((ii, l))

    n_x = len(pairs)
    n_y = len(uncov)
    n_vars = n_x + n_y

    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[n_x:] = -inst.weights[uncov]

    a_ub_rows: list[np.ndarray] = []
    b_ub_vals: list[float] = []
    a_eq_rows: list[np.ndarray] = []
    b_eq_vals: list[float] = []

    row_b = np.zeros(n_vars, dtype=np.float64)
    row_b[:n_x] = [inst.costs[i, l] for i, l in pairs]
    a_ub_rows.append(row_b)
    b_ub_vals.append(float(remaining_budget))

    for i in unselected:
        ii = int(i)
        row_g = np.zeros(n_vars, dtype=np.float64)
        for k, (pi, _) in enumerate(pairs):
            if pi == ii:
                row_g[k] = 1.0
        if inst.mandatory[ii]:
            a_eq_rows.append(row_g)
            b_eq_vals.append(1.0)
        else:
            a_ub_rows.append(row_g)
            b_ub_vals.append(1.0)

    for j, u in enumerate(uncov):
        uu = int(u)
        row_u = np.zeros(n_vars, dtype=np.float64)
        row_u[:n_x] = [-inst.probs[i, l, uu] for i, l in pairs]
        row_u[n_x + j] = 1.0
        a_ub_rows.append(row_u)
        b_ub_vals.append(0.0)

    res = linprog(
        c=c_obj,
        A_ub=np.vstack(a_ub_rows),
        b_ub=np.array(b_ub_vals, dtype=np.float64),
        A_eq=np.vstack(a_eq_rows) if a_eq_rows else None,
        b_eq=np.array(b_eq_vals, dtype=np.float64) if b_eq_vals else None,
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"Adaptive upper LP U_ad failed: {res.message}")
    return w_cov - float(res.fun)


def solve_exact_dp(inst: Instance) -> float:
    """Exact OPT_ad via memoized dynamic programming over histories (small instances under A1)."""
    assert not inst.correlated_types, "Exact independent-type DP requires A1 (uncorrelated types)."
    n = inst.n_providers
    m = inst.n_demands
    assert n <= 14 and m <= 20, "Exact DP is intended only for small instances."

    mand_mask = 0
    for i in inst.mandatory_indices:
        mand_mask |= 1 << int(i)

    # Precompute bitmask representation of every discrete outcome Y_i^{(l)}(k).
    outcome_masks: list[list[list[int]]] = []
    for i in range(n):
        per_k: list[list[int]] = []
        for k in range(len(inst.type_probs[i])):
            per_l: list[int] = []
            for l in range(int(inst.num_levels[i])):
                bits = 0
                for u in np.flatnonzero(inst.type_outcomes[i][k, l]):
                    bits |= 1 << int(u)
                per_l.append(bits)
            per_k.append(per_l)
        outcome_masks.append(per_k)

    def mask_weight(bits: int) -> float:
        total = 0.0
        b = bits
        while b:
            lsb = b & -b
            total += float(inst.weights[lsb.bit_length() - 1])
            b ^= lsb
        return total

    scale = 1000000
    init_slack_int = int(round(inst.flexible_budget * scale))
    flex_int = np.rint(np.where(inst.level_valid, inst.flex_costs, 0.0) * scale).astype(np.int64)

    @lru_cache(maxsize=None)
    def dp(sel_mask: int, cov_mask: int, slack_int: int) -> float:
        all_mand_done = (sel_mask & mand_mask) == mand_mask
        best = 0.0 if all_mand_done else -np.inf

        for i in range(n):
            if sel_mask & (1 << i):
                continue
            new_sel = sel_mask | (1 << i)
            for l in range(int(inst.num_levels[i])):
                d_int = int(flex_int[i, l])
                if d_int > slack_int:
                    continue
                exp_val = 0.0
                for k, pk in enumerate(inst.type_probs[i]):
                    if pk <= 0.0:
                        continue
                    out_bits = outcome_masks[i][k][l]
                    gain = mask_weight(out_bits & ~cov_mask)
                    exp_val += float(pk) * (gain + dp(new_sel, cov_mask | out_bits, slack_int - d_int))
                if exp_val > best:
                    best = exp_val
        return best

    return dp(0, 0, init_slack_int)


def solve_clairvoyant_single(inst: Instance, phi: np.ndarray) -> float:
    """Exact offline clairvoyant utility max_{A feasible} F(A, phi) for one realization phi."""
    pairs: list[tuple[int, int]] = []
    for i in range(inst.n_providers):
        for l in range(int(inst.num_levels[i])):
            pairs.append((i, l))
    n_x = len(pairs)
    m = inst.n_demands
    n_vars = n_x + m

    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[n_x:] = -inst.weights
    integrality = np.zeros(n_vars, dtype=np.int64)
    integrality[:n_x] = 1
    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))

    rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    row_b = np.zeros(n_vars, dtype=np.float64)
    row_b[:n_x] = [inst.costs[i, l] for i, l in pairs]
    rows.append(row_b)
    lbs.append(-np.inf)
    ubs.append(inst.budget)

    for i in range(inst.n_providers):
        row_g = np.zeros(n_vars, dtype=np.float64)
        for k, (pi, _) in enumerate(pairs):
            if pi == i:
                row_g[k] = 1.0
        rows.append(row_g)
        lbs.append(1.0 if inst.mandatory[i] else -np.inf)
        ubs.append(1.0)

    for u in range(m):
        row_u = np.zeros(n_vars, dtype=np.float64)
        for k, (i, l) in enumerate(pairs):
            if inst.outcome_for(i, l, phi)[u]:
                row_u[k] = -1.0
        row_u[n_x + u] = 1.0
        rows.append(row_u)
        lbs.append(-np.inf)
        ubs.append(0.0)

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(np.vstack(rows), lbs, ubs),
    )
    if not res.success:
        raise RuntimeError(f"Clairvoyant MILP failed: {res.message}")
    return float(-res.fun)


def estimate_clairvoyant_optimum(
    inst: Instance,
    phis: list[np.ndarray],
) -> float:
    return float(np.mean([solve_clairvoyant_single(inst, phi) for phi in phis]))
