from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from asbr_rl.config import EPS, ModelConfig
from asbr_rl.env import ReservationAwareEnv


PROV_FEAT_DIM = 19
ACT_EXTRA_DIM = 12
GLOB_FEAT_DIM = 6


@dataclass(frozen=True)
class StateFeatures:
    prov_feats: torch.Tensor  # (n, PROV_FEAT_DIM)
    act_extra: torch.Tensor  # (n, L_max, ACT_EXTRA_DIM)
    delta_norm: torch.Tensor  # (n, L_max)
    glob_feats: torch.Tensor  # (GLOB_FEAT_DIM,)
    overlap_uncov: torch.Tensor  # (n, n) bipartite overlap on uncovered demands
    overlap_real: torch.Tensor  # (n, n) overlap with already-contracted realized coverage
    mask: torch.Tensor  # (n * L_max + 1,) bool


def extract_state_features(
    env: ReservationAwareEnv,
    cfg: ModelConfig,
    device: torch.device,
) -> StateFeatures:
    """Build bipartite provider-demand GNN features without dividing Delta by flexible cost d."""
    inst = env.inst
    n, l_max = inst.n_providers, inst.max_levels
    w_tot = max(inst.total_weight, EPS)
    b_tot = max(inst.budget, EPS)
    b_rem = max(env.remaining_budget, 0.0)
    d_rem = max(env.slack, 0.0)

    delta, m_psi = env.compute_marginal_features()
    delta_norm = delta / w_tot
    m_psi_norm = (m_psi / w_tot) if cfg.use_mpsi_feature else np.zeros_like(delta_norm)

    rem_mand = env.remaining_mandatory
    mand_rem_f = rem_mand.astype(np.float64) if cfg.use_mandatory_feature else np.zeros(n, dtype=np.float64)
    mand_all_f = inst.mandatory.astype(np.float64) if cfg.use_mandatory_feature else np.zeros(n, dtype=np.float64)

    max_lvl_idx = inst.num_levels - 1
    row_idx = np.arange(n)
    p_max = inst.probs[row_idx, max_lvl_idx, :]  # (n, m)
    uncov = ~env.covered
    unselected_f = (~env.selected).astype(np.float64)

    # Bipartite demand-scarcity gain, marginal uncertainty, and provider-provider overlap graphs.
    delta_uniq = np.zeros((n, l_max), dtype=np.float64)
    uncert = np.zeros((n, l_max), dtype=np.float64)
    overlap_uncov = np.zeros((n, n), dtype=np.float64)

    if bool(np.any(uncov)):
        w_u = inst.weights[uncov]
        p_u = inst.probs[:, :, uncov]  # (n, L_max, |uncov|)
        p_max_u = p_max[:, uncov]  # (n, |uncov|)
        supply_u = np.sum(p_max_u * unselected_f[:, None], axis=0)  # (|uncov|,)

        other_supply = np.maximum(0.0, supply_u[None, :] - p_max_u * unselected_f[:, None])
        scarcity_w = w_u[None, :] / (1.0 + other_supply)  # (n, |uncov|)
        delta_uniq = np.sum(p_u * scarcity_w[:, None, :], axis=2) / w_tot
        uncert = np.sum(p_u * (1.0 - p_u) * w_u[None, None, :], axis=2) / w_tot

        scaled_p = p_max_u * np.sqrt(w_u)[None, :] * unselected_f[:, None]
        overlap_uncov = (scaled_p @ scaled_p.T) / w_tot
        np.fill_diagonal(overlap_uncov, 0.0)

    active_pair = inst.level_valid & (~env.selected)[:, None]
    delta_uniq = np.where(active_pair, delta_uniq, 0.0)
    uncert = np.where(active_pair, uncert, 0.0)

    # Overlap between each provider and the realized resource sets of already-contracted providers.
    real_w_mat = env.realized_cov.astype(np.float64) * inst.weights[None, :]
    overlap_real = (p_max @ real_w_mat.T) / w_tot
    np.fill_diagonal(overlap_real, 0.0)

    c_min_norm = inst.costs[:, 0] / b_tot
    c_max_norm = inst.costs[row_idx, max_lvl_idx] / b_tot
    d_max_norm = inst.flex_costs[row_idx, max_lvl_idx] / b_tot
    delta_min_p = delta_norm[:, 0]
    delta_max_p = delta_norm[row_idx, max_lvl_idx]
    upgrade_headroom = np.maximum(0.0, delta_max_p - delta_min_p)
    mpsi_max_p = m_psi_norm[row_idx, max_lvl_idx]
    uniq_max_p = delta_uniq[row_idx, max_lvl_idx]
    uncert_min_p = uncert[:, 0]
    eff_min_p = np.clip(delta_min_p / np.maximum(c_min_norm, EPS), 0.0, 10.0)

    sel_lvl_ratio = np.where(
        env.selected,
        (env.selected_level + 1.0) / np.maximum(1.0, inst.num_levels),
        0.0,
    )
    realized_w = np.tensordot(env.realized_cov.astype(np.float64), inst.weights, axes=([1], [0])) / w_tot
    cov_ratio = env.covered_weight / w_tot
    rem_mand_ratio = float(np.sum(rem_mand)) / max(1, n)

    prov_feats = np.stack(
        [
            env.selected.astype(np.float64),
            sel_lvl_ratio,
            mand_rem_f,
            mand_all_f,
            c_min_norm,
            c_max_norm,
            d_max_norm,
            delta_min_p,
            delta_max_p,
            upgrade_headroom,
            mpsi_max_p,
            uniq_max_p,
            uncert_min_p,
            eff_min_p,
            realized_w,
            np.full(n, b_rem / b_tot),
            np.full(n, d_rem / b_tot),
            np.full(n, cov_ratio),
            np.full(n, rem_mand_ratio),
        ],
        axis=1,
    )

    safe_costs = np.where(inst.level_valid, inst.costs, 0.0)
    safe_flex = np.where(inst.level_valid, inst.flex_costs, 0.0)
    cost_norm = safe_costs / b_tot
    cost_over_bt = np.clip(safe_costs / max(b_rem, EPS), 0.0, 2.0)
    # Safe ratio when slack D_t == 0: zero-flex-cost mandatory actions map to 0, positive costs saturate at 2.
    flex_over_dt = np.where(
        safe_flex <= EPS,
        0.0,
        np.clip(safe_flex / max(d_rem, EPS), 0.0, 2.0),
    )
    # Efficiency divides strictly by positive full cost c_i^(l) > 0, never by flexible cost d.
    eff_full_cost = np.where(active_pair, np.clip(delta_norm / np.maximum(cost_norm, EPS), 0.0, 10.0), 0.0)
    lvl_zero = np.zeros((n, l_max), dtype=np.float64)
    lvl_zero[:, 0] = mand_rem_f

    act_extra = np.stack(
        [
            cost_norm,
            safe_flex / b_tot,
            np.full((n, l_max), d_rem / b_tot),
            cost_over_bt,
            flex_over_dt,
            np.broadcast_to(mand_rem_f[:, None], (n, l_max)),
            lvl_zero,
            delta_norm,
            m_psi_norm,
            delta_uniq,
            uncert,
            eff_full_cost,
        ],
        axis=2,
    )

    glob_feats = np.array(
        [
            b_rem / b_tot,
            d_rem / b_tot,
            env.reserve / b_tot,
            rem_mand_ratio,
            cov_ratio,
            env.step_count / max(1, n),
        ],
        dtype=np.float32,
    )

    return StateFeatures(
        prov_feats=torch.as_tensor(prov_feats, dtype=torch.float32, device=device),
        act_extra=torch.as_tensor(act_extra, dtype=torch.float32, device=device),
        delta_norm=torch.as_tensor(delta_norm, dtype=torch.float32, device=device),
        glob_feats=torch.as_tensor(glob_feats, dtype=torch.float32, device=device),
        overlap_uncov=torch.as_tensor(overlap_uncov, dtype=torch.float32, device=device),
        overlap_real=torch.as_tensor(overlap_real, dtype=torch.float32, device=device),
        mask=torch.as_tensor(env.action_mask(), dtype=torch.bool, device=device),
    )


class SubmodularActorCritic(nn.Module):
    """Bipartite-GNN + Transformer actor-critic supporting flat (Eq. 20) & factorized (Eq. 21) heads."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        self.prov_in = nn.Linear(PROV_FEAT_DIM, d)
        self.gnn_uncov = nn.Linear(d, d)
        self.gnn_real = nn.Linear(d, d)
        self.gnn_norm = nn.LayerNorm(d)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=2 * d,
            dropout=0.0,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)

        self.beta_raw = nn.Parameter(torch.tensor(float(cfg.init_beta)))
        self.action_head = nn.Sequential(
            nn.Linear(2 * d + ACT_EXTRA_DIM, d),
            nn.ReLU(),
            nn.Linear(d, 1),
        )
        self.stop_head = nn.Sequential(
            nn.Linear(d + GLOB_FEAT_DIM, d),
            nn.ReLU(),
            nn.Linear(d, 1),
        )

        if cfg.actor_type == "factorized":
            self.prov_head = nn.Sequential(
                nn.Linear(2 * d + GLOB_FEAT_DIM, d),
                nn.ReLU(),
                nn.Linear(d, 1),
            )

        self.critic = nn.Sequential(
            nn.Linear(d + GLOB_FEAT_DIM, d),
            nn.ReLU(),
            nn.Linear(d, 1),
        )

    def _encode_batched(
        self,
        prov_x: torch.Tensor,
        ov_uncov: torch.Tensor,
        ov_real: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.prov_in(prov_x))  # (B, n, d)
        msg_u = torch.bmm(ov_uncov, self.gnn_uncov(x))
        msg_r = torch.bmm(ov_real, self.gnn_real(x))
        x = self.gnn_norm(x + msg_u + msg_r)
        h = self.encoder(x)  # (B, n, d)
        return h, h.mean(dim=1)

    def _encode(self, feats: StateFeatures) -> tuple[torch.Tensor, torch.Tensor]:
        h, hg = self._encode_batched(
            feats.prov_feats.unsqueeze(0),
            feats.overlap_uncov.unsqueeze(0),
            feats.overlap_real.unsqueeze(0),
        )
        return h.squeeze(0), hg.squeeze(0)

    def _score_pairs(
        self,
        h: torch.Tensor,
        h_global: torch.Tensor,
        feats: StateFeatures,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n, l_max, _ = feats.act_extra.shape
        h_exp = h.unsqueeze(1).expand(n, l_max, -1)
        hg_exp = h_global.view(1, 1, -1).expand(n, l_max, -1)
        z_act = torch.cat([h_exp, hg_exp, feats.act_extra], dim=-1)
        beta = F.softplus(self.beta_raw)
        pair_scores = beta * feats.delta_norm + self.action_head(z_act).squeeze(-1)
        stop_score = self.stop_head(torch.cat([h_global, feats.glob_feats], dim=-1)).squeeze(-1)
        return pair_scores, stop_score

    def _masked_log_softmax_entropy(
        self,
        logits: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        neg_large = torch.full_like(logits, -1e9)
        masked_logits = torch.where(mask, logits / self.cfg.temperature, neg_large)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        probs = torch.exp(log_probs) * mask.to(logits.dtype)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        safe_lp = torch.where(mask, log_probs, torch.zeros_like(log_probs))
        entropy = -(probs * safe_lp).sum(dim=-1)
        return probs, log_probs, entropy

    def evaluate_single(
        self,
        feats: StateFeatures,
        action: int | None = None,
        deterministic: bool = False,
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass for one state returning (action, masked_log_prob, masked_entropy, value)."""
        h, h_global = self._encode(feats)
        value = self.critic(torch.cat([h_global, feats.glob_feats], dim=-1)).squeeze(-1)
        pair_scores, stop_score = self._score_pairs(h, h_global, feats)
        n, l_max = pair_scores.shape
        stop_idx = n * l_max

        if self.cfg.actor_type == "flat":
            logits = torch.cat([pair_scores.reshape(-1), stop_score.unsqueeze(0)], dim=0)
            probs, log_probs, entropy = self._masked_log_softmax_entropy(logits, feats.mask)
            if action is None:
                if deterministic:
                    action = int(torch.argmax(probs).item())
                else:
                    action = int(torch.multinomial(probs, num_samples=1).item())
            return action, log_probs[action], entropy, value

        # Factorized actor (Eq. 21): masked provider head + conditional masked price head.
        pair_mask = feats.mask[:-1].view(n, l_max)
        prov_mask = torch.cat([pair_mask.any(dim=1), feats.mask[-1:]], dim=0)
        hg_n = h_global.unsqueeze(0).expand(n, -1)
        g_n = feats.glob_feats.unsqueeze(0).expand(n, -1)
        prov_logits = self.prov_head(torch.cat([h, hg_n, g_n], dim=-1)).squeeze(-1)
        prov_all_logits = torch.cat([prov_logits, stop_score.unsqueeze(0)], dim=0)
        p_prov, lp_prov, ent_prov = self._masked_log_softmax_entropy(prov_all_logits, prov_mask)

        cond_ent = torch.zeros(n, device=h.device)
        cond_lp_list: list[torch.Tensor] = []
        cond_p_list: list[torch.Tensor] = []
        for i in range(n):
            if bool(prov_mask[i].item()):
                pi_p, pi_lp, pi_ent = self._masked_log_softmax_entropy(pair_scores[i], pair_mask[i])
                cond_ent[i] = pi_ent
                cond_lp_list.append(pi_lp)
                cond_p_list.append(pi_p)
            else:
                cond_lp_list.append(torch.zeros(l_max, device=h.device))
                cond_p_list.append(torch.zeros(l_max, device=h.device))

        total_entropy = ent_prov + (p_prov[:n] * cond_ent).sum()

        if action is None:
            if deterministic:
                chosen_p = int(torch.argmax(p_prov).item())
                if chosen_p == n:
                    action = stop_idx
                else:
                    chosen_l = int(torch.argmax(cond_p_list[chosen_p]).item())
                    action = chosen_p * l_max + chosen_l
            else:
                chosen_p = int(torch.multinomial(p_prov, num_samples=1).item())
                if chosen_p == n:
                    action = stop_idx
                else:
                    chosen_l = int(torch.multinomial(cond_p_list[chosen_p], num_samples=1).item())
                    action = chosen_p * l_max + chosen_l

        if action == stop_idx:
            act_lp = lp_prov[n]
        else:
            p_idx, l_idx = action // l_max, action % l_max
            act_lp = lp_prov[p_idx] + cond_lp_list[p_idx][l_idx]

        return action, act_lp, total_entropy, value

    def evaluate_batch(
        self,
        feats_list: list[StateFeatures],
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized PPO update pass for a minibatch sharing the same (n, L_max)."""
        prov_x = torch.stack([f.prov_feats for f in feats_list], dim=0)
        act_x = torch.stack([f.act_extra for f in feats_list], dim=0)
        delta_x = torch.stack([f.delta_norm for f in feats_list], dim=0)
        glob_x = torch.stack([f.glob_feats for f in feats_list], dim=0)
        ov_u = torch.stack([f.overlap_uncov for f in feats_list], dim=0)
        ov_r = torch.stack([f.overlap_real for f in feats_list], dim=0)
        mask_x = torch.stack([f.mask for f in feats_list], dim=0)

        bsz, n, l_max, _ = act_x.shape
        stop_idx = n * l_max

        h, h_global = self._encode_batched(prov_x, ov_u, ov_r)
        values = self.critic(torch.cat([h_global, glob_x], dim=-1)).squeeze(-1)

        h_exp = h.unsqueeze(2).expand(bsz, n, l_max, -1)
        hg_exp = h_global.view(bsz, 1, 1, -1).expand(bsz, n, l_max, -1)
        z_act = torch.cat([h_exp, hg_exp, act_x], dim=-1)
        beta = F.softplus(self.beta_raw)
        pair_scores = beta * delta_x + self.action_head(z_act).squeeze(-1)
        stop_scores = self.stop_head(torch.cat([h_global, glob_x], dim=-1)).squeeze(-1)

        if self.cfg.actor_type == "flat":
            logits = torch.cat([pair_scores.reshape(bsz, -1), stop_scores.unsqueeze(1)], dim=1)
            _, log_probs, entropies = self._masked_log_softmax_entropy(logits, mask_x)
            act_lps = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
            return act_lps, entropies, values

        pair_mask = mask_x[:, :-1].view(bsz, n, l_max)
        prov_has_lvl = pair_mask.any(dim=2)
        prov_mask = torch.cat([prov_has_lvl, mask_x[:, -1:]], dim=1)

        hg_n = h_global.unsqueeze(1).expand(bsz, n, -1)
        g_n = glob_x.unsqueeze(1).expand(bsz, n, -1)
        prov_logits = self.prov_head(torch.cat([h, hg_n, g_n], dim=-1)).squeeze(-1)
        prov_all_logits = torch.cat([prov_logits, stop_scores.unsqueeze(1)], dim=1)
        p_prov, lp_prov, ent_prov = self._masked_log_softmax_entropy(prov_all_logits, prov_mask)

        safe_pair_mask = torch.where(
            prov_has_lvl.unsqueeze(-1),
            pair_mask,
            torch.ones_like(pair_mask),
        )
        _, lp_lvl, ent_lvl = self._masked_log_softmax_entropy(pair_scores, safe_pair_mask)
        ent_lvl = torch.where(prov_has_lvl, ent_lvl, torch.zeros_like(ent_lvl))
        entropies = ent_prov + (p_prov[:, :n] * ent_lvl).sum(dim=1)

        is_stop = actions == stop_idx
        p_idx = torch.where(is_stop, torch.full_like(actions, n), actions // l_max)
        l_idx = torch.where(is_stop, torch.zeros_like(actions), actions % l_max)
        chosen_lp_prov = lp_prov.gather(1, p_idx.unsqueeze(1)).squeeze(1)
        safe_p = torch.clamp(p_idx, max=n - 1)
        chosen_lp_lvl = lp_lvl[torch.arange(bsz, device=h.device), safe_p, l_idx]
        act_lps = torch.where(is_stop, chosen_lp_prov, chosen_lp_prov + chosen_lp_lvl)
        return act_lps, entropies, values


class NeuralActorPolicy:
    """Inference wrapper exposing SubmodularActorCritic via the Policy protocol."""

    def __init__(
        self,
        model: SubmodularActorCritic,
        device: torch.device,
        deterministic: bool = True,
    ) -> None:
        self.model = model
        self.device = device
        self.deterministic = deterministic

    def select_action(self, env: ReservationAwareEnv, rng: np.random.Generator) -> int:
        self.model.eval()
        with torch.no_grad():
            feats = extract_state_features(env, self.model.cfg, self.device)
            action, _, _, _ = self.model.evaluate_single(feats, deterministic=self.deterministic)
        return action
