import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from asbr_rl.adaptive_bounds import solve_adaptive_upper_lp, solve_exact_dp
from asbr_rl.baselines import (
    CertifiedPolicyWrapper,
    RandomMaskedPolicy,
    RolloutPolicy,
    StaticReference,
    StaticReferencePolicy,
    VirtualBaselineGreedyPolicy,
)
from asbr_rl.config import GeneratorConfig, ModelConfig, PPOConfig
from asbr_rl.env import ReservationAwareEnv
from asbr_rl.instance import generate_instance, make_example1, make_example2
from asbr_rl.model import NeuralActorPolicy
from asbr_rl.ppo import train_masked_ppo
from asbr_rl.static_planner import (
    certified_static_planner,
    oracle_free_benefit_bounds,
    residual_elements,
    solve_global_upper_lp,
    solve_static_milp,
)


def _exact_policy_value_small(inst, policy, rng: np.random.Generator) -> float:
    """Exact expected utility on small instances with 1 stochastic provider (Examples 1 & 2)."""
    stoch_provs = [i for i in range(inst.n_providers) if len(inst.type_probs[i]) > 1]
    assert len(stoch_provs) == 1
    sp = stoch_provs[0]
    total = 0.0
    for k, pk in enumerate(inst.type_probs[sp]):
        phi = np.zeros(inst.n_providers, dtype=np.int64)
        phi[sp] = k
        env = ReservationAwareEnv(inst, mask_mode="br")
        env.reset(phi=phi)
        while not env.done:
            act = policy.select_action(env, rng)
            res = env.step(act)
            if res.done:
                total += float(pk) * float(res.info["final_utility"])
    return total


def test_example1_defer_upgrade() -> None:
    inst = make_example1()
    _, opt_static = solve_static_milp(inst)
    opt_ad = solve_exact_dp(inst)
    assert abs(opt_static - 2.5) < 1e-6, f"Expected OPT_static=2.5, got {opt_static}"
    assert abs(opt_ad - 3.0) < 1e-6, f"Expected OPT_ad=3.0, got {opt_ad}"

    # Verify depth-2 rollout reaches 3.0 under both static plans and all tie-breaking modes.
    for plan in ([(0, 1), (1, 0)], [(0, 0), (1, 0), (2, 0)]):
        ref = StaticReference(inst, static_plan=plan)
        for tb in ("first", "random"):
            rng = np.random.default_rng(42)
            val = _exact_policy_value_small(inst, RolloutPolicy(ref, depth=2, tie_break=tb), rng)
            assert abs(val - 3.0) < 1e-6, f"Depth-2 rollout failed on Example 1: {val}"

    # Verify trained RL actor learns to defer m and reaches 3.0.
    m_cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1)
    p_cfg = PPOConfig(total_updates=60, batch_episodes=32, lr=1e-3, ent_coef=0.01, checkpoint_every=100)
    res = train_masked_ppo(lambda r: inst, m_cfg, p_cfg, seed=0, device=torch.device("cpu"))
    actor = NeuralActorPolicy(res.model, device=torch.device("cpu"), deterministic=True)
    rl_val = _exact_policy_value_small(inst, actor, np.random.default_rng(0))
    assert abs(rl_val - 3.0) < 1e-6, f"Trained RL actor on Example 1 got {rl_val}, expected 3.0"
    print(f"[PASS] Example 1: OPT_static={opt_static:.2f}, OPT_ad={opt_ad:.2f}, depth2=3.00, RL={rl_val:.2f}")


def test_example2_early_lockin() -> None:
    inst = make_example2()
    _, opt_static = solve_static_milp(inst)
    opt_ad = solve_exact_dp(inst)
    assert abs(opt_static - 1.5) < 1e-6, f"Expected OPT_static=1.5, got {opt_static}"
    assert abs(opt_ad - 2.0) < 1e-6, f"Expected OPT_ad=2.0, got {opt_ad}"

    vb_val = _exact_policy_value_small(inst, VirtualBaselineGreedyPolicy(), np.random.default_rng(0))
    assert vb_val <= 1.5 + 1e-6, f"Virtual-baseline cannot exceed 1.5 on Example 2, got {vb_val}"

    for plan in ([(0, 0), (1, 0)], [(0, 0), (2, 0)]):
        ref = StaticReference(inst, static_plan=plan)
        for tb in ("first", "random"):
            rng = np.random.default_rng(7)
            val = _exact_policy_value_small(inst, RolloutPolicy(ref, depth=2, tie_break=tb), rng)
            assert abs(val - 2.0) < 1e-6, f"Depth-2 rollout failed on Example 2: {val}"

    m_cfg = ModelConfig(d_model=32, n_heads=2, n_layers=1)
    p_cfg = PPOConfig(total_updates=60, batch_episodes=32, lr=1e-3, ent_coef=0.01, checkpoint_every=100)
    res = train_masked_ppo(lambda r: inst, m_cfg, p_cfg, seed=0, device=torch.device("cpu"))
    actor = NeuralActorPolicy(res.model, device=torch.device("cpu"), deterministic=True)
    rl_val = _exact_policy_value_small(inst, actor, np.random.default_rng(0))
    assert abs(rl_val - 2.0) < 1e-6, f"Trained RL actor on Example 2 got {rl_val}, expected 2.0"
    print(f"[PASS] Example 2: OPT_static={opt_static:.2f}, VB={vb_val:.2f}, OPT_ad={opt_ad:.2f}, depth2=2.00, RL={rl_val:.2f}")


def test_hard_feasibility_theorem1() -> None:
    rng = np.random.default_rng(123)
    policy = RandomMaskedPolicy()
    cfg = GeneratorConfig(n_providers=15, n_demands=20, mandatory_ratio=0.35, rho_p=0.75, n_levels=5)
    insts = [generate_instance(cfg, rng) for _ in range(25)]

    violations = 0
    for ep in range(1000):
        inst = insts[ep % len(insts)]
        env = ReservationAwareEnv(inst, mask_mode="br")
        env.reset(rng=rng)
        while not env.done:
            act = policy.select_action(env, rng)
            res = env.step(act)
            if res.done:
                info = res.info
                if (not info["feasible"]) or (not info["mandatory_complete"]) or info["steps"] > inst.n_providers:
                    violations += 1
    assert violations == 0, f"Theorem 1 violated on {violations}/1000 episodes."
    print("[PASS] Theorem 1: 1,000 random trajectories on M_BR -> 0% budget violations, 0% missing mandatory.")


def test_shaped_reward_telescoping_prop5() -> None:
    rng = np.random.default_rng(456)
    policy = RandomMaskedPolicy()
    cfg = GeneratorConfig(n_providers=12, n_demands=18, mandatory_ratio=0.3, rho_p=0.6, n_levels=4)
    max_err = 0.0

    for _ in range(100):
        inst = generate_instance(cfg, rng)
        env = ReservationAwareEnv(inst, mask_mode="br")
        env.reset(rng=rng)
        shaped_sum = 0.0
        final_u = 0.0
        while not env.done:
            act = policy.select_action(env, rng)
            res = env.step(act)
            shaped_sum += res.shaped_reward
            if res.done:
                final_u = float(res.info["final_utility"])
        err = abs(shaped_sum - (final_u - env.psi_0))
        max_err = max(max_err, err)
        assert err < 1e-6, f"Proposition 5 telescoping error {err}"
    print(f"[PASS] Proposition 5: 100 trajectories with gamma=1 -> max telescoping error = {max_err:.2e}.")


def test_closed_form_certificate_theorem7() -> None:
    rng = np.random.default_rng(789)
    cfg = GeneratorConfig(n_providers=12, n_demands=18, mandatory_ratio=0.3, rho_p=0.5, n_levels=4)
    insts = [generate_instance(cfg, rng) for _ in range(15)]

    j_mu_list: list[float] = []
    j_h_list: list[float] = []
    for inst in insts:
        ref = StaticReference(inst)
        mu_pol = StaticReferencePolicy(ref)
        cert_rand = CertifiedPolicyWrapper(RandomMaskedPolicy(), ref, epsilon=0.0)
        for _ in range(40):
            phi = inst.sample_realization(rng)
            for pol, bucket in ((mu_pol, j_mu_list), (cert_rand, j_h_list)):
                env = ReservationAwareEnv(inst, mask_mode="br")
                env.reset(phi=phi)
                while not env.done:
                    res = env.step(pol.select_action(env, rng))
                    if res.done:
                        bucket.append(float(res.info["final_utility"]))

    mean_mu = float(np.mean(j_mu_list))
    mean_h = float(np.mean(j_h_list))
    se = float(np.std(np.array(j_h_list) - np.array(j_mu_list), ddof=1) / np.sqrt(len(j_mu_list)))
    assert mean_h >= mean_mu - 2.0 * se, f"Theorem 7 failed: J(pi^H)={mean_h:.4f} < J(mu)={mean_mu:.4f}"
    print(f"[PASS] Theorem 7 (untrained random actor): J(pi^H)={mean_h:.4f} >= J(mu)={mean_mu:.4f} (SE={se:.4f}).")


def test_lp_upper_bounds_and_tightness() -> None:
    rng = np.random.default_rng(2026)
    cfg = GeneratorConfig(n_providers=6, n_demands=8, mandatory_ratio=0.33, rho_p=0.5, n_levels=3, n_types=3)
    ratios_static: list[float] = []
    ratios_ad: list[float] = []

    for _ in range(10):
        inst = generate_instance(cfg, rng)
        elems = residual_elements(inst)
        _, opt_static = solve_static_milp(inst)
        g_star = opt_static - inst.baseline_utility

        # Verify static LP U(H) >= g(Q*) and oracle-free bounds (Lemma lem:benefit-bounds).
        plan = certified_static_planner(inst)
        u_empty = solve_global_upper_lp(inst, [], elems=elems)
        u_oracle_free = solve_global_upper_lp(
            inst, [], marginal_bounds=oracle_free_benefit_bounds(inst, elems), elems=elems
        )
        assert plan.upper_bound >= g_star - 1e-6, f"U*={plan.upper_bound} < g*={g_star}"
        assert u_empty >= g_star - 1e-6
        assert u_oracle_free >= g_star - 1e-6
        if g_star > 1e-6:
            ratios_static.append(plan.upper_bound / g_star)

        # Verify adaptive LP U_ad(s0) >= OPT_ad >= OPT_static and adaptivity gap <= 2.
        opt_ad = solve_exact_dp(inst)
        u_ad = solve_adaptive_upper_lp(inst)
        assert u_ad >= opt_ad - 1e-6, f"U_ad={u_ad} < OPT_ad={opt_ad}"
        assert opt_ad >= opt_static - 1e-6, f"OPT_ad={opt_ad} < OPT_static={opt_static}"
        assert opt_ad <= 2.0 * opt_static + 1e-6, f"Theorem 6 adaptivity gap violated: {opt_ad} > 2*{opt_static}"
        ratios_ad.append(u_ad / opt_ad)

    print(
        f"[PASS] LPs & Theorem 6: static U*/g* mean={np.mean(ratios_static):.3f}, "
        f"adaptive U_ad/OPT_ad mean={np.mean(ratios_ad):.3f}."
    )


def test_factorized_and_batch_consistency() -> None:
    rng = np.random.default_rng(99)
    inst = generate_instance(GeneratorConfig(n_providers=8, n_demands=12, n_levels=4), rng)
    env = ReservationAwareEnv(inst)
    env.reset(rng=rng)
    device = torch.device("cpu")

    from asbr_rl.model import SubmodularActorCritic, extract_state_features

    for actor_type in ("flat", "factorized"):
        m_cfg = ModelConfig(d_model=16, n_heads=2, n_layers=1, actor_type=actor_type)
        model = SubmodularActorCritic(m_cfg).to(device)
        feats = extract_state_features(env, m_cfg, device)
        act, lp1, ent1, v1 = model.evaluate_single(feats, deterministic=False)
        lp_b, ent_b, v_b = model.evaluate_batch([feats, feats], torch.tensor([act, act]))
        assert abs(float(lp1.item()) - float(lp_b[0].item())) < 1e-5
        assert abs(float(ent1.item()) - float(ent_b[0].item())) < 1e-5
        assert abs(float(v1.item()) - float(v_b[0].item())) < 1e-5
    print("[PASS] Flat & factorized masked log_prob/entropy single vs batch consistency.")


def main() -> None:
    test_example1_defer_upgrade()
    test_example2_early_lockin()
    test_hard_feasibility_theorem1()
    test_shaped_reward_telescoping_prop5()
    test_closed_form_certificate_theorem7()
    test_lp_upper_bounds_and_tightness()
    test_factorized_and_batch_consistency()
    print("\nALL STAGE 1 UNIT TESTS PASSED.")


if __name__ == "__main__":
    main()
