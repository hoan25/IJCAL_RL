from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from asbr_rl.config import ALPHA_SARPATWAR, EPS
from asbr_rl.instance import Instance


@dataclass(frozen=True)
class StaticPlanResult:
    residual_set: list[tuple[int, int]]
    assignment: list[tuple[int, int]]
    residual_value: float
    expected_utility: float
    upper_bound: float
    certified: bool
    used_fallback: bool
    queries: int


def residual_elements(inst: Instance) -> list[tuple[int, int]]:
    """Construct residual ground set E' (mandatory upgrades l >= 1 and all optional contracts)."""
    elems: list[tuple[int, int]] = []
    for i in range(inst.n_providers):
        start_l = 1 if inst.mandatory[i] else 0
        for l in range(start_l, int(inst.num_levels[i])):
            elems.append((i, l))
    return elems


def decode_residual(inst: Instance, q_set: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Decode feasible Q subset E' to feasible SC-CASRA assignment A(Q) (Eq. 10)."""
    upgraded = {i for i, _ in q_set}
    assignment = list(q_set)
    for i in inst.mandatory_indices:
        ii = int(i)
        if ii not in upgraded:
            assignment.append((ii, 0))
    return assignment


def _compute_q_matrix(inst: Instance, q_set: list[tuple[int, int]]) -> np.ndarray:
    """Compute q_{iu}(Q) = max({p^0_{iu}} U {p^{(l)}_{iu} : (i,l) in Q})."""
    q_mat = inst.p0.copy()
    for i, l in q_set:
        np.maximum(q_mat[i], inst.probs[i, l], out=q_mat[i])
    return q_mat


def eval_g_tilde(inst: Instance, q_set: list[tuple[int, int]]) -> float:
    """Evaluate monotone submodular residual extension G_tilde(Q) on any Q subset E' (Eq. 12)."""
    if not q_set:
        return 0.0
    q_mat = _compute_q_matrix(inst, q_set)
    miss = np.prod(1.0 - q_mat, axis=0)
    return float(np.sum(inst.weights * (inst.baseline_miss - miss)))


def all_residual_marginals(
    inst: Instance,
    anchor: list[tuple[int, int]],
    elems: list[tuple[int, int]] | None = None,
) -> dict[tuple[int, int], float]:
    """Compute exact G_tilde(a | H) for every a in E' \\ H in O(n * |U| * L)."""
    if elems is None:
        elems = residual_elements(inst)
    anchor_set = set(anchor)
    q_mat = _compute_q_matrix(inst, anchor)
    one_minus = 1.0 - q_mat  # (n, m)
    n, m = one_minus.shape

    prefix = np.ones((n, m), dtype=np.float64)
    suffix = np.ones((n, m), dtype=np.float64)
    for i in range(1, n):
        prefix[i] = prefix[i - 1] * one_minus[i - 1]
    for i in range(n - 2, -1, -1):
        suffix[i] = suffix[i + 1] * one_minus[i + 1]
    loo_prod = prefix * suffix

    marginals: dict[tuple[int, int], float] = {}
    for i, l in elems:
        if (i, l) in anchor_set:
            continue
        gain_p = np.maximum(0.0, inst.probs[i, l] - q_mat[i])
        marginals[(i, l)] = float(np.sum(inst.weights * gain_p * loo_prod[i]))
    return marginals


def oracle_free_benefit_bounds(inst: Instance, elems: list[tuple[int, int]]) -> dict[tuple[int, int], float]:
    """Oracle-free marginal upper bounds from Lemma lem:benefit-bounds: b_i^(l) - 1{i in P} b_i^(0)."""
    bounds: dict[tuple[int, int], float] = {}
    for i, l in elems:
        base = inst.standalone_benefits[i, 0] if inst.mandatory[i] else 0.0
        bounds[(i, l)] = max(0.0, float(inst.standalone_benefits[i, l] - base))
    return bounds


def solve_global_upper_lp(
    inst: Instance,
    anchor: list[tuple[int, int]],
    marginal_bounds: dict[tuple[int, int], float] | None = None,
    elems: list[tuple[int, int]] | None = None,
) -> float:
    """Solve global upper bound LP U(H) (Eq. 15), keeping full B' and all groups in E' \\ H."""
    if elems is None:
        elems = residual_elements(inst)
    anchor_set = set(anchor)
    candidates = [e for e in elems if e not in anchor_set]
    g_h = eval_g_tilde(inst, anchor)
    if not candidates or inst.flexible_budget <= EPS:
        return g_h

    if marginal_bounds is None:
        marginal_bounds = all_residual_marginals(inst, anchor, elems)

    n_vars = len(candidates)
    c_obj = np.array([-max(0.0, marginal_bounds[e]) for e in candidates], dtype=np.float64)

    # Full flexible budget B' (never B' - d(H)) and partition constraint for every group in E' \ H.
    groups: dict[int, list[int]] = {}
    for idx, (i, _) in enumerate(candidates):
        groups.setdefault(i, []).append(idx)

    n_rows = 1 + len(groups)
    a_ub = np.zeros((n_rows, n_vars), dtype=np.float64)
    b_ub = np.zeros(n_rows, dtype=np.float64)

    a_ub[0] = [inst.flex_costs[i, l] for i, l in candidates]
    b_ub[0] = inst.flexible_budget

    for row, idxs in enumerate(groups.values(), start=1):
        a_ub[row, idxs] = 1.0
        b_ub[row] = 1.0

    res = linprog(c=c_obj, A_ub=a_ub, b_ub=b_ub, bounds=(0.0, 1.0), method="highs")
    if not res.success:
        raise RuntimeError(f"Global upper bound LP failed: {res.message}")
    return g_h - float(res.fun)


def density_greedy_proposal(
    inst: Instance,
    elems: list[tuple[int, int]] | None = None,
    collect_anchors: bool = True,
) -> tuple[list[tuple[int, int]], float, list[list[tuple[int, int]]], int]:
    """Build residual proposal via density greedy (plus best singleton) and collect anchors."""
    if elems is None:
        elems = residual_elements(inst)
    b_prime = inst.flexible_budget
    queries = 0

    best_single: list[tuple[int, int]] = []
    best_single_val = 0.0
    for e in elems:
        if inst.flex_costs[e[0], e[1]] <= b_prime + EPS:
            val = eval_g_tilde(inst, [e])
            queries += 1
            if val > best_single_val:
                best_single_val = val
                best_single = [e]

    q_dens: list[tuple[int, int]] = []
    used_groups: set[int] = set()
    spent = 0.0
    anchors: list[list[tuple[int, int]]] = [[]] if collect_anchors else []

    while True:
        marginals = all_residual_marginals(inst, q_dens, elems)
        queries += len(marginals)
        best_e: tuple[int, int] | None = None
        best_ratio = 0.0
        for e in elems:
            i, l = e
            if i in used_groups:
                continue
            cost = float(inst.flex_costs[i, l])
            if spent + cost > b_prime + EPS:
                continue
            ratio = marginals[e] / cost
            if ratio > best_ratio:
                best_ratio = ratio
                best_e = e
        if best_e is None:
            break
        q_dens.append(best_e)
        used_groups.add(best_e[0])
        spent = sum(float(inst.flex_costs[i, l]) for i, l in q_dens)
        if collect_anchors:
            anchors.append(list(q_dens))

    dens_val = eval_g_tilde(inst, q_dens)
    if best_single_val > dens_val:
        return best_single, best_single_val, anchors, queries
    return q_dens, dens_val, anchors, queries


def sarpatwar_solver(
    inst: Instance,
    elems: list[tuple[int, int]] | None = None,
    max_local_swaps: int = 50,
) -> tuple[list[tuple[int, int]], float, int]:
    """Sarpatwar et al. (2019) matroid-knapsack greedy + 1-swap local search (alpha=(1-e^-2)/2)."""
    if elems is None:
        elems = residual_elements(inst)
    b_prime = inst.flexible_budget
    queries = 0

    # Core (1 - e^-2)/2 algorithm: matroid density greedy stopping at first budget-violating item.
    s_core: list[tuple[int, int]] = []
    used: set[int] = set()
    spent = 0.0
    violating_e: tuple[int, int] | None = None

    while True:
        marginals = all_residual_marginals(inst, s_core, elems)
        queries += len(marginals)
        best_e: tuple[int, int] | None = None
        best_ratio = 0.0
        for e in elems:
            i, l = e
            if i in used:
                continue
            ratio = marginals[e] / float(inst.flex_costs[i, l])
            if ratio > best_ratio:
                best_ratio = ratio
                best_e = e
        if best_e is None:
            break
        cost = float(inst.flex_costs[best_e[0], best_e[1]])
        if spent + cost <= b_prime + EPS:
            s_core.append(best_e)
            used.add(best_e[0])
            spent = sum(float(inst.flex_costs[i, l]) for i, l in s_core)
        else:
            if cost <= b_prime + EPS:
                violating_e = best_e
            break

    candidates: list[tuple[list[tuple[int, int]], float]] = [(s_core, eval_g_tilde(inst, s_core))]
    if violating_e is not None:
        candidates.append(([violating_e], eval_g_tilde(inst, [violating_e])))
        queries += 1

    # Also include continued density greedy and refine best candidate with 1-swap local search.
    q_cont, val_cont, _, q_cnt = density_greedy_proposal(inst, elems, collect_anchors=False)
    queries += q_cnt
    candidates.append((q_cont, val_cont))

    best_q, best_val = max(candidates, key=lambda pair: pair[1])
    best_q = list(best_q)

    for _ in range(max_local_swaps):
        improved = False
        cur_spent = sum(float(inst.flex_costs[i, l]) for i, l in best_q)
        used_map = {i: idx for idx, (i, _) in enumerate(best_q)}

        for e in elems:
            i, l = e
            cost_e = float(inst.flex_costs[i, l])
            if i in used_map:
                idx = used_map[i]
                old_e = best_q[idx]
                if old_e == e:
                    continue
                new_spent = cur_spent - float(inst.flex_costs[old_e[0], old_e[1]]) + cost_e
                if new_spent <= b_prime + EPS:
                    trial = list(best_q)
                    trial[idx] = e
                    val = eval_g_tilde(inst, trial)
                    queries += 1
                    if val > best_val + 1e-9:
                        best_q, best_val, improved = trial, val, True
                        break
            else:
                if cur_spent + cost_e <= b_prime + EPS:
                    trial = best_q + [e]
                    val = eval_g_tilde(inst, trial)
                    queries += 1
                    if val > best_val + 1e-9:
                        best_q, best_val, improved = trial, val, True
                        break
                for idx, old_e in enumerate(best_q):
                    new_spent = cur_spent - float(inst.flex_costs[old_e[0], old_e[1]]) + cost_e
                    if new_spent <= b_prime + EPS:
                        trial = list(best_q)
                        trial[idx] = e
                        val = eval_g_tilde(inst, trial)
                        queries += 1
                        if val > best_val + 1e-9:
                            best_q, best_val, improved = trial, val, True
                            break
                if improved:
                    break
        if not improved:
            break

    return best_q, best_val, queries


def certified_static_planner(
    inst: Instance,
    alpha: float = ALPHA_SARPATWAR,
    max_anchors: int = 8,
) -> StaticPlanResult:
    """Algorithm 1: Certified static planner with fallback to Sarpatwar et al. solver."""
    elems = residual_elements(inst)
    q_prop, g_prop, anchors, queries = density_greedy_proposal(inst, elems, collect_anchors=True)

    if len(anchors) > max_anchors:
        idxs = np.linspace(0, len(anchors) - 1, max_anchors, dtype=int)
        anchors = [anchors[i] for i in idxs]

    u_star = np.inf
    for anchor in anchors:
        u_h = solve_global_upper_lp(inst, anchor, elems=elems)
        assert u_h >= g_prop - 1e-6, f"Global upper bound violated: U(H)={u_h} < g(Q_prop)={g_prop}"
        if u_h < u_star:
            u_star = u_h

    if g_prop >= alpha * u_star - 1e-9:
        q_final, g_final = q_prop, g_prop
        used_fallback = False
    else:
        q_d, g_d, q_cnt = sarpatwar_solver(inst, elems)
        queries += q_cnt
        if g_d > g_prop:
            q_final, g_final = q_d, g_d
        else:
            q_final, g_final = q_prop, g_prop
        used_fallback = True

    assignment = decode_residual(inst, q_final)
    return StaticPlanResult(
        residual_set=q_final,
        assignment=assignment,
        residual_value=g_final,
        expected_utility=inst.baseline_utility + g_final,
        upper_bound=u_star,
        certified=not used_fallback,
        used_fallback=used_fallback,
        queries=queries,
    )


def solve_static_milp(inst: Instance, tol: float = 1e-6, max_iters: int = 60) -> tuple[list[tuple[int, int]], float]:
    """Exact static OPT_static via outer-approximation MILP over concave 1 - exp(-z_u)."""
    pairs: list[tuple[int, int]] = []
    for i in range(inst.n_providers):
        for l in range(int(inst.num_levels[i])):
            pairs.append((i, l))
    n_x = len(pairs)
    m = inst.n_demands
    n_vars = n_x + m  # [x_{i,l} binary, y_u continuous in [0, 1]]

    # Log-miss coefficients a_{u,k} = -ln(1 - p_{iu}^{(l)}), capped at 40 when p = 1 (1 - e^-40 == 1 in float64).
    big_m = 40.0
    a_log = np.zeros((m, n_x), dtype=np.float64)
    for k, (i, l) in enumerate(pairs):
        p = inst.probs[i, l]
        a_log[:, k] = np.where(p >= 1.0 - 1e-12, big_m, -np.log(np.maximum(1e-12, 1.0 - p)))

    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[n_x:] = -inst.weights
    integrality = np.zeros(n_vars, dtype=np.int64)
    integrality[:n_x] = 1
    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))

    rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    # Budget constraint.
    row_b = np.zeros(n_vars, dtype=np.float64)
    row_b[:n_x] = [inst.costs[i, l] for i, l in pairs]
    rows.append(row_b)
    lbs.append(-np.inf)
    ubs.append(inst.budget)

    # Mandatory (= 1) and optional (<= 1) group constraints.
    for i in range(inst.n_providers):
        row_g = np.zeros(n_vars, dtype=np.float64)
        for k, (pi, _) in enumerate(pairs):
            if pi == i:
                row_g[k] = 1.0
        rows.append(row_g)
        lbs.append(1.0 if inst.mandatory[i] else -np.inf)
        ubs.append(1.0)

    def add_tangent_cut(u_idx: int, z_hat: float) -> None:
        # Concave upper tangent: y_u - e^{-z_hat} z_u <= 1 - e^{-z_hat} - z_hat e^{-z_hat}.
        ez = float(np.exp(-z_hat))
        row_t = np.zeros(n_vars, dtype=np.float64)
        row_t[:n_x] = -ez * a_log[u_idx]
        row_t[n_x + u_idx] = 1.0
        rows.append(row_t)
        lbs.append(-np.inf)
        ubs.append(1.0 - ez * (1.0 + z_hat))

    for u in range(m):
        for z0 in (0.0, 0.5, 1.5, 3.0):
            add_tangent_cut(u, z0)

    best_assignment: list[tuple[int, int]] = [(int(i), 0) for i in inst.mandatory_indices]
    best_val = inst.baseline_utility

    for _ in range(max_iters):
        constraints = LinearConstraint(np.vstack(rows), lbs, ubs)
        res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints)
        if not res.success:
            raise RuntimeError(f"Static MILP failed: {res.message}")

        x_sol = np.rint(res.x[:n_x]).astype(int)
        y_sol = res.x[n_x:]
        ub_val = float(-res.fun)
        assignment = [pairs[k] for k in range(n_x) if x_sol[k] == 1]
        true_val = inst.expected_utility(assignment)
        if true_val > best_val:
            best_val = true_val
            best_assignment = assignment

        if ub_val - best_val <= tol:
            break

        z_vals = a_log @ x_sol
        added_cut = False
        for u in range(m):
            true_cov = 1.0 - float(np.exp(-z_vals[u]))
            if y_sol[u] > true_cov + tol / max(1, m):
                add_tangent_cut(u, float(z_vals[u]))
                added_cut = True
        if not added_cut:
            break

    return best_assignment, best_val
