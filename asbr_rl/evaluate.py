import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from asbr_rl.baselines import CertifiedPolicyWrapper, Policy, StaticReference
from asbr_rl.env import ReservationAwareEnv
from asbr_rl.instance import Instance


@dataclass
class EvalSummary:
    method: str
    mean_utility: float
    mean_residual: float
    mean_feasible_utility: float
    feasible_rate: float
    mandatory_complete_rate: float
    cert_accept_rate: float | None
    fallback_rate: float | None
    mean_steps: float
    mean_runtime_ms: float
    mean_mand_norm_step: float | None
    mean_mand_norm_level: float | None
    n_episodes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "mean_utility": self.mean_utility,
            "mean_residual": self.mean_residual,
            "mean_feasible_utility": self.mean_feasible_utility,
            "feasible_rate": self.feasible_rate,
            "mandatory_complete_rate": self.mandatory_complete_rate,
            "cert_accept_rate": self.cert_accept_rate,
            "fallback_rate": self.fallback_rate,
            "mean_steps": self.mean_steps,
            "mean_runtime_ms": self.mean_runtime_ms,
            "mean_mand_norm_step": self.mean_mand_norm_step,
            "mean_mand_norm_level": self.mean_mand_norm_level,
            "n_episodes": self.n_episodes,
        }


def evaluate_policy(
    method_name: str,
    policy_fn: Callable[[Instance, StaticReference], Policy],
    instances: list[Instance],
    refs: list[StaticReference],
    realizations: list[list[np.ndarray]],
    rng: np.random.Generator,
    mask_mode: str = "br",
) -> EvalSummary:
    """Evaluate a policy across paired (instance, realization) sets and log all Stage 4 metrics."""
    utilities: list[float] = []
    residuals: list[float] = []
    feas_utilities: list[float] = []
    feasible_flags: list[float] = []
    mand_flags: list[float] = []
    steps_list: list[int] = []
    runtimes_ms: list[float] = []
    mand_steps: list[float] = []
    mand_levels: list[float] = []
    total_cert_steps = 0
    total_cert_accepted = 0

    for inst, ref, phi_list in zip(instances, refs, realizations):
        policy = policy_fn(inst, ref)
        is_cert = isinstance(policy, CertifiedPolicyWrapper)
        if is_cert:
            policy.reset_stats()
        env = ReservationAwareEnv(inst, mask_mode=mask_mode)

        for phi in phi_list:
            env.reset(phi=phi)
            t0 = time.perf_counter()
            info: dict[str, Any] = {}
            while not env.done:
                act = policy.select_action(env, rng)
                res = env.step(act)
                if res.done:
                    info = res.info
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            util = float(info["final_utility"])
            feas = bool(info["feasible"])
            utilities.append(util)
            residuals.append(float(info["residual_utility"]))
            feas_utilities.append(util if feas else 0.0)
            feasible_flags.append(1.0 if feas else 0.0)
            mand_flags.append(1.0 if info["mandatory_complete"] else 0.0)
            steps_list.append(int(info["steps"]))
            runtimes_ms.append(elapsed_ms)

            for diag in info["commit_diagnostics"].values():
                mand_steps.append(float(diag["norm_step"]))
                mand_levels.append(float(diag["norm_level"]))

        if is_cert:
            total_cert_steps += policy.total_steps
            total_cert_accepted += policy.accepted_steps

    cert_acc: float | None = None
    fallback: float | None = None
    if total_cert_steps > 0:
        cert_acc = total_cert_accepted / total_cert_steps
        fallback = 1.0 - cert_acc

    return EvalSummary(
        method=method_name,
        mean_utility=float(np.mean(utilities)),
        mean_residual=float(np.mean(residuals)),
        mean_feasible_utility=float(np.mean(feas_utilities)),
        feasible_rate=float(np.mean(feasible_flags)),
        mandatory_complete_rate=float(np.mean(mand_flags)),
        cert_accept_rate=cert_acc,
        fallback_rate=fallback,
        mean_steps=float(np.mean(steps_list)),
        mean_runtime_ms=float(np.mean(runtimes_ms)),
        mean_mand_norm_step=float(np.mean(mand_steps)) if mand_steps else None,
        mean_mand_norm_level=float(np.mean(mand_levels)) if mand_levels else None,
        n_episodes=len(utilities),
    )


def summarize_with_ci(values: list[float]) -> dict[str, float]:
    """Return mean, std, and 95% normal CI half-width across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    ci95 = 1.96 * std / np.sqrt(len(arr)) if len(arr) > 1 else 0.0
    return {"mean": mean, "std": std, "ci95": float(ci95), "n": float(len(arr))}
