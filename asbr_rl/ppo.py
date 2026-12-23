import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from asbr_rl.checkpoint import atomic_save_torch, load_torch_checkpoint
from asbr_rl.config import ModelConfig, PPOConfig
from asbr_rl.env import ReservationAwareEnv
from asbr_rl.instance import Instance
from asbr_rl.model import StateFeatures, SubmodularActorCritic, extract_state_features


@dataclass
class Transition:
    feats: StateFeatures
    action: int
    old_log_prob: float
    reward: float
    value: float
    done: bool


@dataclass
class TrainResult:
    model: SubmodularActorCritic
    train_time_s: float
    updates_done: int
    history: list[dict[str, float]]


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _compute_gae(
    transitions: list[Transition],
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(transitions)
    adv = np.zeros(n, dtype=np.float32)
    returns = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    for t in range(n - 1, -1, -1):
        tr = transitions[t]
        next_val = 0.0 if tr.done else transitions[t + 1].value
        delta = tr.reward + gamma * next_val - tr.value
        last_gae = delta + gamma * gae_lambda * (0.0 if tr.done else last_gae)
        adv[t] = last_gae
        returns[t] = last_gae + tr.value
    return adv, returns


def train_masked_ppo(
    instance_fn: Callable[[np.random.Generator], Instance],
    model_cfg: ModelConfig,
    ppo_cfg: PPOConfig,
    seed: int,
    device: torch.device,
    checkpoint_path: Path | None = None,
) -> TrainResult:
    """Train SubmodularActorCritic via masked PPO (gamma=1.0) with atomic checkpoint resume."""
    assert abs(ppo_cfg.gamma - 1.0) < 1e-12, "Proposition 5 requires gamma = 1.0."

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = SubmodularActorCritic(model_cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=ppo_cfg.lr)

    start_update = 0
    elapsed_s = 0.0
    history: list[dict[str, float]] = []

    if checkpoint_path is not None:
        ckpt = load_torch_checkpoint(checkpoint_path, device)
        if ckpt is not None:
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_update = int(ckpt["update"])
            elapsed_s = float(ckpt["train_time_s"])
            history = list(ckpt["history"])
            if ckpt.get("rng_state") is not None:
                rng.bit_generator.state = ckpt["rng_state"]
            if start_update >= ppo_cfg.total_updates:
                return TrainResult(model=model, train_time_s=elapsed_s, updates_done=start_update, history=history)

    for update in range(start_update, ppo_cfg.total_updates):
        t0 = time.perf_counter()
        model.eval()
        batch_transitions: list[Transition] = []
        ep_utilities: list[float] = []
        ep_residuals: list[float] = []
        ep_feasible: list[float] = []

        for _ in range(ppo_cfg.batch_episodes):
            inst = instance_fn(rng)
            env = ReservationAwareEnv(
                inst,
                mask_mode=ppo_cfg.mask_mode,
                penalty_budget=ppo_cfg.penalty_budget,
                penalty_mandatory=ppo_cfg.penalty_mandatory,
            )
            env.reset(rng=rng)
            ep_tr: list[Transition] = []

            while not env.done:
                feats = extract_state_features(env, model_cfg, device)
                with torch.no_grad():
                    act, lp, _, val = model.evaluate_single(feats, deterministic=False)
                step_res = env.step(act)
                reward = step_res.shaped_reward if ppo_cfg.reward_mode == "shaped" else step_res.raw_reward
                if step_res.done and ppo_cfg.mask_mode != "br":
                    reward -= float(step_res.info["penalty"]) * inst.total_weight
                ep_tr.append(
                    Transition(
                        feats=feats,
                        action=act,
                        old_log_prob=float(lp.item()),
                        reward=float(reward) / max(inst.total_weight, 1e-9),
                        value=float(val.item()),
                        done=step_res.done,
                    )
                )
                if step_res.done:
                    ep_utilities.append(float(step_res.info["final_utility"]))
                    ep_residuals.append(float(step_res.info["residual_utility"]))
                    ep_feasible.append(1.0 if step_res.info["feasible"] else 0.0)

            batch_transitions.extend(ep_tr)

        adv_np, ret_np = _compute_gae(batch_transitions, ppo_cfg.gamma, ppo_cfg.gae_lambda)
        adv_std = float(np.std(adv_np))
        # Floor std at 1e-2 so tiny critic residuals after convergence are not amplified into large noise.
        adv_np = (adv_np - float(np.mean(adv_np))) / max(adv_std, 1e-2)

        n_steps = len(batch_transitions)
        model.train()
        total_loss_val = 0.0
        n_mb = 0

        for _ in range(ppo_cfg.ppo_epochs):
            perm = rng.permutation(n_steps)
            epoch_kls: list[float] = []
            for start in range(0, n_steps, ppo_cfg.minibatch_size):
                mb_idx = perm[start : start + ppo_cfg.minibatch_size]
                if len(mb_idx) == 0:
                    continue

                mb_feats = [batch_transitions[int(i)].feats for i in mb_idx]
                mb_acts = torch.tensor(
                    [batch_transitions[int(i)].action for i in mb_idx],
                    dtype=torch.long,
                    device=device,
                )
                old_lp = torch.tensor(
                    [batch_transitions[int(i)].old_log_prob for i in mb_idx],
                    dtype=torch.float32,
                    device=device,
                )
                adv_t = torch.tensor(adv_np[mb_idx], dtype=torch.float32, device=device)
                ret_t = torch.tensor(ret_np[mb_idx], dtype=torch.float32, device=device)

                shapes = {f.act_extra.shape for f in mb_feats}
                if len(shapes) == 1:
                    new_lp, ent, val = model.evaluate_batch(mb_feats, mb_acts)
                else:
                    out = [model.evaluate_single(mb_feats[j], action=int(mb_acts[j].item())) for j in range(len(mb_idx))]
                    new_lp = torch.stack([o[1] for o in out])
                    ent = torch.stack([o[2] for o in out])
                    val = torch.stack([o[3] for o in out])

                log_ratio = new_lp - old_lp
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    epoch_kls.append(approx_kl)

                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - ppo_cfg.clip_eps, 1.0 + ppo_cfg.clip_eps) * adv_t
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = ((val - ret_t) ** 2).mean()
                loss = pg_loss + ppo_cfg.vf_coef * vf_loss - ppo_cfg.ent_coef * ent.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), ppo_cfg.max_grad_norm)
                optimizer.step()
                total_loss_val += float(loss.item())
                n_mb += 1

            # Stop PPO epochs early if policy shifts too far in one update.
            if epoch_kls and float(np.mean(epoch_kls)) > 0.05:
                break

        elapsed_s += time.perf_counter() - t0
        history.append(
            {
                "update": float(update + 1),
                "mean_utility": float(np.mean(ep_utilities)),
                "mean_residual": float(np.mean(ep_residuals)),
                "feasible_rate": float(np.mean(ep_feasible)),
                "loss": total_loss_val / max(1, n_mb),
            }
        )

        should_save = (
            checkpoint_path is not None
            and ((update + 1) % ppo_cfg.checkpoint_every == 0 or (update + 1) == ppo_cfg.total_updates)
        )
        if should_save and checkpoint_path is not None:
            atomic_save_torch(
                checkpoint_path,
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "update": update + 1,
                    "train_time_s": elapsed_s,
                    "history": history,
                    "rng_state": rng.bit_generator.state,
                },
            )

    return TrainResult(
        model=model,
        train_time_s=elapsed_s,
        updates_done=ppo_cfg.total_updates,
        history=history,
    )
