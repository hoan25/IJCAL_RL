import argparse
import csv
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from asbr_rl.adaptive_bounds import (
    estimate_clairvoyant_optimum,
    solve_adaptive_upper_lp,
    solve_exact_dp,
)
from asbr_rl.baselines import (
    BRAdaptiveGreedyPolicy,
    CertifiedPolicyWrapper,
    MandatoryFirstGreedyPolicy,
    RolloutPolicy,
    StaticReference,
    StaticReferencePolicy,
    VirtualBaselineGreedyPolicy,
)
from asbr_rl.checkpoint import append_jsonl, atomic_write_json, load_jsonl
from asbr_rl.config import ExperimentConfig, GeneratorConfig, ModelConfig, PPOConfig
from asbr_rl.evaluate import evaluate_policy, summarize_with_ci
from asbr_rl.instance import Instance, generate_instance
from asbr_rl.model import NeuralActorPolicy
from asbr_rl.ppo import resolve_device, train_masked_ppo
from asbr_rl.static_planner import (
    certified_static_planner,
    sarpatwar_solver,
    solve_static_milp,
)


def build_table1_settings() -> list[tuple[str, GeneratorConfig]]:
    """Controlled sweep covering all 8 factors in Table 1 around a shared base setting."""
    base = GeneratorConfig(
        n_providers=20,
        n_demands=30,
        mandatory_ratio=0.25,
        rho_p=0.5,
        n_levels=5,
        coverage_structure="overlapping",
        outcome_variance="high",
        upgrade_structure="large",
        correlated_types=False,
    )
    settings: list[tuple[str, GeneratorConfig]] = [("base_n20_p25_rho50_L5", base)]

    for n in (50, 100, 200):
        settings.append((f"scale_n{n}", replace(base, n_providers=n, n_demands=max(30, int(1.5 * n)))))

    for ratio in (0.0, 0.1, 0.5):
        rho = 0.0 if ratio == 0.0 else base.rho_p
        settings.append((f"mand_ratio_{int(ratio * 100)}", replace(base, mandatory_ratio=ratio, rho_p=rho)))

    for rho in (0.2, 0.8, 0.95):
        settings.append((f"rho_{int(rho * 100)}", replace(base, rho_p=rho)))

    for lvls in (3, 10, 20):
        settings.append((f"levels_{lvls}", replace(base, n_levels=lvls)))

    settings.append(("cov_sparse", replace(base, coverage_structure="sparse")))
    settings.append(("var_low", replace(base, outcome_variance="low")))
    settings.append(("upgrade_small", replace(base, upgrade_structure="small")))
    settings.append(("types_correlated", replace(base, correlated_types=True)))
    return settings


def _make_eval_pack(
    gen_cfg: GeneratorConfig,
    seed: int,
    n_instances: int,
    n_rollouts: int,
) -> tuple[list[Instance], list[StaticReference], list[list[np.ndarray]]]:
    rng = np.random.default_rng(seed * 10007 + 17)
    instances = [generate_instance(gen_cfg, rng, name=f"eval_{i}") for i in range(n_instances)]
    refs = [StaticReference(inst) for inst in instances]
    realizations = [
        [inst.sample_realization(rng) for _ in range(n_rollouts)]
        for inst in instances
    ]
    return instances, refs, realizations


def _eval_all_adaptive_methods(
    suite: str,
    setting_name: str,
    gen_cfg: GeneratorConfig,
    seed: int,
    exp_cfg: ExperimentConfig,
    device: torch.device,
    ckpt_dir: Path,
    results_path: Path,
    done_keys: set[str],
    eval_gen_cfg: GeneratorConfig | None = None,
    compute_exact_dp: bool = False,
) -> None:
    all_method_names = (
        "static_ref_mu",
        "br_adaptive_greedy",
        "vb_adaptive_greedy",
        "mandatory_first_greedy",
        "rollout_d1",
        "rollout_d2_matched",
        "rollout_d3_matched",
        "rl_actor_uncertified",
        "asbr_rl_certified",
        "rl_penalty_unmasked",
    )
    if all(f"{suite}|{setting_name}|seed={seed}|{m}" in done_keys for m in all_method_names):
        return

    test_cfg = eval_gen_cfg or gen_cfg
    instances, refs, realizations = _make_eval_pack(
        test_cfg, seed, exp_cfg.n_eval_instances, exp_cfg.n_eval_rollouts
    )

    # Compute instance-level benchmarks (U_ad, baseline F(A0), and optional exact DP / clairvoyant).
    u_ad_vals = [solve_adaptive_upper_lp(inst) for inst in instances]
    mean_u_ad = float(np.mean(u_ad_vals))
    mean_baseline = float(np.mean([inst.baseline_utility for inst in instances]))
    mean_opt_ad: float | None = None
    mean_clairvoyant: float | None = None
    if compute_exact_dp and not test_cfg.correlated_types:
        mean_opt_ad = float(np.mean([solve_exact_dp(inst) for inst in instances]))
        mean_clairvoyant = float(
            np.mean([estimate_clairvoyant_optimum(inst, phis) for inst, phis in zip(instances, realizations)])
        )

    # Train (or resume) masked PPO actor pi_theta (Methods vi & vii).
    rl_ckpt = ckpt_dir / "models" / f"{suite}__{setting_name}__seed{seed}__br_ppo.pt"
    train_res = train_masked_ppo(
        instance_fn=lambda r: generate_instance(gen_cfg, r),
        model_cfg=exp_cfg.model,
        ppo_cfg=exp_cfg.ppo,
        seed=seed,
        device=device,
        checkpoint_path=rl_ckpt,
    )

    # Train (or resume) penalty-based unmasked RL (Method viii).
    pen_ppo_cfg = replace(exp_cfg.ppo, mask_mode="none")
    pen_ckpt = ckpt_dir / "models" / f"{suite}__{setting_name}__seed{seed}__penalty_ppo.pt"
    pen_res = train_masked_ppo(
        instance_fn=lambda r: generate_instance(gen_cfg, r),
        model_cfg=exp_cfg.model,
        ppo_cfg=pen_ppo_cfg,
        seed=seed + 1000,
        device=device,
        checkpoint_path=pen_ckpt,
    )

    eval_rng = np.random.default_rng(seed * 997 + 31)
    actor_policy = NeuralActorPolicy(train_res.model, device=device, deterministic=True)
    pen_policy = NeuralActorPolicy(pen_res.model, device=device, deterministic=True)

    # Measure certified RL runtime first so depth-k rollout can match compute time fairly.
    pi_h_summary = evaluate_policy(
        "asbr_rl_certified",
        lambda inst, ref: CertifiedPolicyWrapper(actor_policy, ref, epsilon=exp_cfg.cert_epsilon),
        instances,
        refs,
        realizations,
        eval_rng,
    )
    ref_summary = evaluate_policy(
        "static_ref_mu",
        lambda inst, ref: StaticReferencePolicy(ref),
        instances,
        refs,
        realizations,
        eval_rng,
    )
    matched_budget_s = max(0.002, pi_h_summary.mean_runtime_ms / 1000.0)
    cand_cap = None if compute_exact_dp else min(8, test_cfg.n_providers * test_cfg.n_levels)

    method_specs: list[tuple[str, Any, str, float]] = [
        ("static_ref_mu", None, "br", 0.0),
        ("br_adaptive_greedy", lambda inst, ref: BRAdaptiveGreedyPolicy(), "br", 0.0),
        ("vb_adaptive_greedy", lambda inst, ref: VirtualBaselineGreedyPolicy(), "br", 0.0),
        ("mandatory_first_greedy", lambda inst, ref: MandatoryFirstGreedyPolicy(), "br", 0.0),
        ("rollout_d1", lambda inst, ref: RolloutPolicy(ref, depth=1, tie_break="random"), "br", 0.0),
        (
            "rollout_d2_matched",
            lambda inst, ref: CertifiedPolicyWrapper(
                RolloutPolicy(ref, depth=2, max_candidates=cand_cap, time_budget_s=None if compute_exact_dp else matched_budget_s),
                ref,
                epsilon=0.0,
            ),
            "br",
            0.0,
        ),
        (
            "rollout_d3_matched",
            lambda inst, ref: CertifiedPolicyWrapper(
                RolloutPolicy(ref, depth=3, max_candidates=cand_cap, time_budget_s=None if compute_exact_dp else matched_budget_s),
                ref,
                epsilon=0.0,
            ),
            "br",
            0.0,
        ),
        ("rl_actor_uncertified", lambda inst, ref: actor_policy, "br", train_res.train_time_s),
        ("asbr_rl_certified", None, "br", train_res.train_time_s),
        ("rl_penalty_unmasked", lambda inst, ref: pen_policy, "none", pen_res.train_time_s),
    ]

    evaluated_summaries: dict[str, Any] = {
        "static_ref_mu": ref_summary,
        "asbr_rl_certified": pi_h_summary,
    }
    for method_name, fn, mask_mode, _ in method_specs:
        if method_name in evaluated_summaries:
            continue
        task_key = f"{suite}|{setting_name}|seed={seed}|{method_name}"
        if task_key in done_keys and method_name not in {"rollout_d1", "rollout_d2_matched", "rollout_d3_matched"}:
            continue
        evaluated_summaries[method_name] = evaluate_policy(
            method_name, fn, instances, refs, realizations, eval_rng, mask_mode=mask_mode
        )

    r_d1 = evaluated_summaries["rollout_d1"].mean_utility
    r_d2 = evaluated_summaries["rollout_d2_matched"].mean_utility
    r_d3 = evaluated_summaries["rollout_d3_matched"].mean_utility

    for method_name, _, _, train_time in method_specs:
        task_key = f"{suite}|{setting_name}|seed={seed}|{method_name}"
        if task_key in done_keys:
            continue

        summary = evaluated_summaries[method_name]
        rec = summary.to_dict()
        rec.update(
            {
                "task_key": task_key,
                "suite": suite,
                "setting": setting_name,
                "seed": seed,
                "train_time_s": train_time,
                "mean_baseline_F_A0": mean_baseline,
                "mean_U_ad": mean_u_ad,
                "mean_OPT_ad": mean_opt_ad,
                "mean_clairvoyant": mean_clairvoyant,
                "u_ad_over_opt_ad": (mean_u_ad / mean_opt_ad) if (mean_opt_ad and mean_opt_ad > 0) else None,
                "gap_to_U_ad": mean_u_ad - summary.mean_utility,
                "gap_to_OPT_ad": (mean_opt_ad - summary.mean_utility) if mean_opt_ad is not None else None,
                "gain_over_mu": summary.mean_utility - ref_summary.mean_utility,
                "gain_over_rollout_d1": summary.mean_utility - r_d1,
                "gain_over_rollout_d2": summary.mean_utility - r_d2,
                "gain_over_rollout_d3": summary.mean_utility - r_d3,
                "rho_p": test_cfg.rho_p,
                "outcome_variance": test_cfg.outcome_variance,
                "upgrade_structure": test_cfg.upgrade_structure,
                "correlated_types": test_cfg.correlated_types,
            }
        )
        append_jsonl(results_path, rec)
        done_keys.add(task_key)
        print(
            f"[{suite}] {setting_name} seed={seed} {method_name:22s} | "
            f"F={summary.mean_utility:.3f} res={summary.mean_residual:.3f} "
            f"feas={summary.feasible_rate:.2f} gain_mu={rec['gain_over_mu']:+.3f} "
            f"ms={summary.mean_runtime_ms:.2f}"
        )


def run_static_controls(exp_cfg: ExperimentConfig, ckpt_dir: Path) -> None:
    """Compare Algorithm 1 (density greedy + cert), Sarpatwar et al., and exact MILP."""
    results_path = ckpt_dir / "results" / "static_controls.jsonl"
    done_keys = {r["task_key"] for r in load_jsonl(results_path)}

    configs = [
        ("static_n12_L4", GeneratorConfig(n_providers=12, n_demands=18, n_levels=4, rho_p=0.5)),
        ("static_n20_L5", GeneratorConfig(n_providers=20, n_demands=30, n_levels=5, rho_p=0.5)),
        ("static_n50_L5", GeneratorConfig(n_providers=50, n_demands=75, n_levels=5, rho_p=0.5)),
    ]

    for name, gcfg in configs:
        for seed in exp_cfg.seeds:
            task_key = f"static_controls|{name}|seed={seed}"
            if task_key in done_keys:
                continue
            rng = np.random.default_rng(seed * 7919 + 3)
            insts = [generate_instance(gcfg, rng) for _ in range(exp_cfg.n_eval_instances)]

            alg1_vals, alg1_cert, alg1_ms = [], [], []
            sarp_vals, sarp_ms = [], []
            milp_vals, milp_ms = [], []
            u_star_vals = []

            for inst in insts:
                t0 = time.perf_counter()
                res1 = certified_static_planner(inst)
                alg1_ms.append((time.perf_counter() - t0) * 1000.0)
                alg1_vals.append(res1.expected_utility)
                alg1_cert.append(1.0 if res1.certified else 0.0)
                u_star_vals.append(inst.baseline_utility + res1.upper_bound)

                t0 = time.perf_counter()
                _, g_sarp, _ = sarpatwar_solver(inst)
                sarp_ms.append((time.perf_counter() - t0) * 1000.0)
                sarp_vals.append(inst.baseline_utility + g_sarp)

                if gcfg.n_providers <= 20:
                    t0 = time.perf_counter()
                    _, opt_s = solve_static_milp(inst)
                    milp_ms.append((time.perf_counter() - t0) * 1000.0)
                    milp_vals.append(opt_s)

            rec = {
                "task_key": task_key,
                "suite": "static_controls",
                "setting": name,
                "seed": seed,
                "alg1_utility": float(np.mean(alg1_vals)),
                "alg1_cert_accept_rate": float(np.mean(alg1_cert)),
                "alg1_ms": float(np.mean(alg1_ms)),
                "sarpatwar_utility": float(np.mean(sarp_vals)),
                "sarpatwar_ms": float(np.mean(sarp_ms)),
                "milp_opt_static": float(np.mean(milp_vals)) if milp_vals else None,
                "milp_ms": float(np.mean(milp_ms)) if milp_ms else None,
                "mean_U_star": float(np.mean(u_star_vals)),
            }
            append_jsonl(results_path, rec)
            done_keys.add(task_key)
            print(f"[static_controls] {name} seed={seed} | alg1={rec['alg1_utility']:.3f} cert={rec['alg1_cert_accept_rate']:.2f} milp={rec['milp_opt_static']}")


def run_ablations(exp_cfg: ExperimentConfig, device: torch.device, ckpt_dir: Path) -> None:
    """Run all Stage 3 ablations: mask, features, reward, actor head, and certificate eps."""
    results_path = ckpt_dir / "results" / "ablations.jsonl"
    done_keys = {r["task_key"] for r in load_jsonl(results_path)}
    base_gen = GeneratorConfig(n_providers=20, n_demands=30, mandatory_ratio=0.25, rho_p=0.5, n_levels=5)

    variants: list[tuple[str, ModelConfig, PPOConfig, bool, float]] = [
        ("full_asbr_eps0", exp_cfg.model, exp_cfg.ppo, True, 0.0),
        ("full_asbr_eps005", exp_cfg.model, exp_cfg.ppo, True, 0.05),
        ("cert_off", exp_cfg.model, exp_cfg.ppo, False, 0.0),
        ("mask_budget_only", exp_cfg.model, replace(exp_cfg.ppo, mask_mode="budget_only"), False, 0.0),
        ("no_mand_no_mpsi", replace(exp_cfg.model, use_mandatory_feature=False, use_mpsi_feature=False), exp_cfg.ppo, True, 0.0),
        ("raw_reward", exp_cfg.model, replace(exp_cfg.ppo, reward_mode="raw"), True, 0.0),
        ("factorized_actor", replace(exp_cfg.model, actor_type="factorized"), exp_cfg.ppo, True, 0.0),
    ]

    for seed in exp_cfg.seeds:
        instances, refs, realizations = _make_eval_pack(base_gen, seed, exp_cfg.n_eval_instances, exp_cfg.n_eval_rollouts)
        eval_rng = np.random.default_rng(seed * 613 + 7)
        ref_summary = evaluate_policy("static_ref_mu", lambda inst, ref: StaticReferencePolicy(ref), instances, refs, realizations, eval_rng)

        for v_name, m_cfg, p_cfg, use_cert, eps_val in variants:
            task_key = f"ablations|{v_name}|seed={seed}"
            if task_key in done_keys:
                continue

            # Reuse full model weights across certificate-tolerance variants.
            model_tag = "full_asbr" if v_name in {"full_asbr_eps0", "full_asbr_eps005", "cert_off"} else v_name
            ckpt_file = ckpt_dir / "models" / f"ablations__{model_tag}__seed{seed}.pt"
            train_res = train_masked_ppo(
                instance_fn=lambda r: generate_instance(base_gen, r),
                model_cfg=m_cfg,
                ppo_cfg=p_cfg,
                seed=seed,
                device=device,
                checkpoint_path=ckpt_file,
            )
            actor = NeuralActorPolicy(train_res.model, device=device, deterministic=True)
            if use_cert:
                pol_fn = lambda inst, ref, a=actor, e=eps_val: CertifiedPolicyWrapper(a, ref, epsilon=e)
            else:
                pol_fn = lambda inst, ref, a=actor: a

            summary = evaluate_policy(v_name, pol_fn, instances, refs, realizations, eval_rng, mask_mode=p_cfg.mask_mode)
            rec = summary.to_dict()
            rec.update(
                {
                    "task_key": task_key,
                    "suite": "ablations",
                    "setting": v_name,
                    "seed": seed,
                    "train_time_s": train_res.train_time_s,
                    "gain_over_mu": summary.mean_utility - ref_summary.mean_utility,
                }
            )
            append_jsonl(results_path, rec)
            done_keys.add(task_key)
            print(f"[ablations] {v_name:20s} seed={seed} | F={summary.mean_utility:.3f} feas={summary.feasible_rate:.2f} cert_acc={summary.cert_accept_rate}")


def export_summary_csv(suite: str, ckpt_dir: Path) -> Path | None:
    """Aggregate multi-seed JSONL logs into a CSV with mean, std, and 95% CI."""
    results_path = ckpt_dir / "results" / f"{suite}.jsonl"
    records = load_jsonl(results_path)
    if not records:
        return None

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        key = (str(rec.get("setting", "")), str(rec.get("method", "static")))
        grouped.setdefault(key, []).append(rec)

    summary_rows: list[dict[str, Any]] = []
    metric_cols = [
        "mean_utility",
        "mean_residual",
        "mean_feasible_utility",
        "feasible_rate",
        "mandatory_complete_rate",
        "gain_over_mu",
        "gain_over_rollout_d1",
        "gain_over_rollout_d2",
        "gain_over_rollout_d3",
        "gap_to_U_ad",
        "gap_to_OPT_ad",
        "u_ad_over_opt_ad",
        "mean_OPT_ad",
        "mean_clairvoyant",
        "cert_accept_rate",
        "fallback_rate",
        "mean_runtime_ms",
        "mean_mand_norm_step",
        "mean_mand_norm_level",
        "train_time_s",
        "alg1_utility",
        "alg1_cert_accept_rate",
        "alg1_ms",
        "sarpatwar_utility",
        "sarpatwar_ms",
        "milp_opt_static",
        "milp_ms",
        "mean_U_star",
    ]
    for (setting, method), grp in sorted(grouped.items()):
        row: dict[str, Any] = {"suite": suite, "setting": setting, "method": method, "n_seeds": len(grp)}
        for col in metric_cols:
            vals = [float(r[col]) for r in grp if r.get(col) is not None]
            if vals:
                stats = summarize_with_ci(vals)
                row[f"{col}_mean"] = round(stats["mean"], 5)
                row[f"{col}_ci95"] = round(stats["ci95"], 5)
        summary_rows.append(row)

    out_csv = ckpt_dir / "summaries" / f"{suite}_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(k for r in summary_rows for k in r.keys()))
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    atomic_write_json(ckpt_dir / "summaries" / f"{suite}_summary.json", summary_rows)
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable ASBR-RL experiment runner.")
    parser.add_argument(
        "--suite",
        choices=["small_dp", "static_controls", "table1", "ablations", "generalization", "all"],
        default="small_dp",
    )
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--eval-instances", type=int, default=20)
    parser.add_argument("--eval-rollouts", type=int, default=16)
    parser.add_argument("--setting-filter", type=str, default=None)
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    device = resolve_device(args.device)
    exp_cfg = ExperimentConfig(
        seeds=tuple(args.seeds),
        n_eval_instances=args.eval_instances,
        n_eval_rollouts=args.eval_rollouts,
        checkpoint_dir=str(ckpt_dir),
        device=args.device,
        ppo=replace(PPOConfig(), total_updates=args.updates),
    )
    print(f"Running suite={args.suite} on device={device} | checkpoint_dir={ckpt_dir}")

    suites = (
        ["small_dp", "static_controls", "table1", "ablations", "generalization"]
        if args.suite == "all"
        else [args.suite]
    )

    for suite in suites:
        if suite == "small_dp":
            rpath = ckpt_dir / "results" / "small_dp.jsonl"
            done = {r["task_key"] for r in load_jsonl(rpath)}
            small_cfg = GeneratorConfig(
                n_providers=6,
                n_demands=8,
                mandatory_ratio=0.33,
                rho_p=0.5,
                n_levels=3,
                n_types=3,
            )
            for seed in exp_cfg.seeds:
                _eval_all_adaptive_methods(
                    "small_dp", "small_n6_m8_L3", small_cfg, seed, exp_cfg, device, ckpt_dir, rpath, done,
                    compute_exact_dp=True,
                )
        elif suite == "static_controls":
            run_static_controls(exp_cfg, ckpt_dir)
        elif suite == "table1":
            rpath = ckpt_dir / "results" / "table1.jsonl"
            done = {r["task_key"] for r in load_jsonl(rpath)}
            for s_name, g_cfg in build_table1_settings():
                if args.setting_filter and args.setting_filter not in s_name:
                    continue
                for seed in exp_cfg.seeds:
                    _eval_all_adaptive_methods(
                        "table1", s_name, g_cfg, seed, exp_cfg, device, ckpt_dir, rpath, done
                    )
        elif suite == "ablations":
            run_ablations(exp_cfg, device, ckpt_dir)
        elif suite == "generalization":
            rpath = ckpt_dir / "results" / "generalization.jsonl"
            done = {r["task_key"] for r in load_jsonl(rpath)}
            train_cfg = GeneratorConfig(n_providers=20, n_demands=30, mandatory_ratio=0.25, rho_p=0.5, n_levels=5)
            unseen_cfg = replace(train_cfg, unseen_distribution=True)
            shifted_n_cfg = replace(train_cfg, n_providers=40, n_demands=60, unseen_distribution=True)
            for label, e_cfg in [("unseen_dist_n20", unseen_cfg), ("unseen_dist_n40", shifted_n_cfg)]:
                for seed in exp_cfg.seeds:
                    _eval_all_adaptive_methods(
                        "generalization", label, train_cfg, seed, exp_cfg, device, ckpt_dir, rpath, done,
                        eval_gen_cfg=e_cfg,
                    )

        out_csv = export_summary_csv(suite, ckpt_dir)
        if out_csv is not None:
            print(f"Saved summary: {out_csv}")


if __name__ == "__main__":
    main()
