"""
PPO with recurrent (GRU) chunked mini-batch processing.

IPPO: each robot is an independent agent; all robots of the same unit type
share weights via the shared trunk + unit head.  Transitions from all robots
are pooled and shuffled (by chunk) for mini-batch updates.

References
----------
PPO (clipped surrogate + value + entropy):
    Schulman et al. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017.
GAE:
    Schulman et al. "High-Dimensional Continuous Control Using Generalized
    Advantage Estimation." ICLR 2016.
IPPO (independent PPO for multi-agent):
    de Witt et al. "Is Independent Learning All You Need in the StarCraft
    Multi-Agent Challenge?" arXiv:2011.09533, 2020.
Recurrent PPO / chunked hidden-state mini-batches:
    Huang et al. "CleanRL: High-quality Single-file Implementations of Deep
    Reinforcement Learning Algorithms." JMLR 2022.
    (see recurrent PPO implementation at https://docs.cleanrl.dev/rl-algorithms/ppo/)

Note: move and attack log-probs are summed before computing the PPO ratio,
treating the two action heads as independent (factored joint policy).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict

from rl.config import Config
from rl.bridge import Transition


def compute_gae(transitions_by_robot: Dict[int, List[Transition]],
                gamma: float, gae_lambda: float):
    """Compute GAE advantages and returns for each robot's trajectory.

    Modifies transitions in-place: adds .advantage and .ret attributes.
    """
    for robot_id, traj in transitions_by_robot.items():
        T = len(traj)
        advantages = [0.0] * T
        last_adv = 0.0
        for t in reversed(range(T)):
            if t == T - 1 or traj[t].done:
                next_value = 0.0
                last_adv = 0.0
            else:
                next_value = traj[t + 1].value
            delta = traj[t].reward + gamma * next_value - traj[t].value
            last_adv = delta + gamma * gae_lambda * last_adv
            advantages[t] = last_adv

        for t in range(T):
            traj[t].advantage = advantages[t]
            traj[t].ret = advantages[t] + traj[t].value


def group_by_robot(transitions: List[Transition]) -> Dict[int, List[Transition]]:
    """Group transitions by robot_id, preserving temporal order."""
    groups = {}
    for t in transitions:
        if t.robot_id not in groups:
            groups[t.robot_id] = []
        groups[t.robot_id].append(t)
    return groups


def build_chunks(transitions: List[Transition], chunk_len: int):
    """Split robot trajectories into fixed-length chunks for recurrent PPO.

    Returns a list of chunks, where each chunk is a dict with tensors:
      obs: (chunk_len, obs_dim)
      move_action, attack_action: (chunk_len,)
      move_logprob, attack_logprob: (chunk_len,)
      advantage, ret: (chunk_len,)
      hidden: (1, 1, hidden_dim)   — GRU hidden state at chunk start
      unit_type: int
      mask: (chunk_len,)            — 1.0 for valid steps, 0.0 for padding
    """
    by_robot = group_by_robot(transitions)
    chunks = []

    for robot_id, traj in by_robot.items():
        unit_type = traj[0].unit_type
        for start in range(0, len(traj), chunk_len):
            end = start + chunk_len
            segment = traj[start:end]
            actual_len = len(segment)
            pad_len = chunk_len - actual_len

            obs = [s.obs for s in segment]
            if pad_len > 0:
                obs += [obs[-1]] * pad_len   # repeat last obs for padding

            chunk = {
                "obs": torch.tensor(obs, dtype=torch.float32),
                "move_action": _pad_1d([s.move_action for s in segment], pad_len),
                "attack_action": _pad_1d([s.attack_action for s in segment], pad_len),
                "old_move_lp": _pad_1d_f([s.move_logprob for s in segment], pad_len),
                "old_attack_lp": _pad_1d_f([s.attack_logprob for s in segment], pad_len),
                "advantage": _pad_1d_f([s.advantage for s in segment], pad_len),
                "ret": _pad_1d_f([s.ret for s in segment], pad_len),
                "hidden": segment[0].hidden.clone(),  # (1, 1, hidden_dim)
                "unit_type": unit_type,
                "mask": torch.cat([torch.ones(actual_len), torch.zeros(pad_len)]),
            }
            chunks.append(chunk)

    return chunks


def _pad_1d(vals, pad_len):
    t = torch.tensor(vals, dtype=torch.long)
    if pad_len > 0:
        t = torch.cat([t, torch.zeros(pad_len, dtype=torch.long)])
    return t


def _pad_1d_f(vals, pad_len):
    t = torch.tensor(vals, dtype=torch.float32)
    if pad_len > 0:
        t = torch.cat([t, torch.zeros(pad_len, dtype=torch.float32)])
    return t


class PPO:
    def __init__(self, model, config: Config):
        self.model = model
        self.config = config
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    def update(self, transitions: List[Transition]):
        """Run PPO update on collected transitions.

        Returns dict of metrics.
        """
        cfg = self.config

        # 1. Compute GAE
        by_robot = group_by_robot(transitions)
        compute_gae(by_robot, cfg.gamma, cfg.gae_lambda)

        # Flatten back
        all_trans = []
        for traj in by_robot.values():
            all_trans.extend(traj)

        # 2. Build chunks for recurrent processing
        chunks = build_chunks(all_trans, cfg.chunk_len)
        if len(chunks) == 0:
            return {"policy_loss": 0, "value_loss": 0, "entropy": 0}

        # Normalize advantages across entire batch
        all_advs = torch.cat([c["advantage"] * c["mask"] for c in chunks])
        valid_mask = torch.cat([c["mask"] for c in chunks])
        adv_mean = (all_advs.sum() / valid_mask.sum().clamp(min=1)).item()
        adv_var = ((all_advs - adv_mean).pow(2) * valid_mask).sum() / valid_mask.sum().clamp(min=1)
        adv_std = (adv_var.sqrt() + 1e-8).item()
        for c in chunks:
            c["advantage"] = (c["advantage"] - adv_mean) / adv_std

        # 3. PPO epochs
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        n_updates = 0

        for epoch in range(cfg.ppo_epochs):
            # Shuffle chunks
            import random
            random.shuffle(chunks)

            # Split into mini-batches
            mb_size = max(1, len(chunks) // cfg.num_minibatches)
            for mb_start in range(0, len(chunks), mb_size):
                mb_chunks = chunks[mb_start:mb_start + mb_size]
                pl, vl, ent = self._update_minibatch(mb_chunks)
                total_policy_loss += pl
                total_value_loss += vl
                total_entropy += ent
                n_updates += 1

        n_updates = max(n_updates, 1)
        return {
            "policy_loss": total_policy_loss / n_updates,
            "value_loss": total_value_loss / n_updates,
            "entropy": total_entropy / n_updates,
        }

    def _update_minibatch(self, chunks):
        """Process one mini-batch of chunks."""
        cfg = self.config
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        total_valid = 0

        # Group chunks by unit type so we can batch them through the right head
        by_type = {}
        for c in chunks:
            ut = c["unit_type"]
            if ut not in by_type:
                by_type[ut] = []
            by_type[ut].append(c)

        dev = next(self.model.parameters()).device

        for unit_type, type_chunks in by_type.items():
            # Stack chunks into batch tensors
            obs_batch = torch.stack([c["obs"] for c in type_chunks]).to(dev)
            # (n_chunks, chunk_len, obs_dim)
            hidden_batch = torch.cat([c["hidden"] for c in type_chunks], dim=1).to(dev)
            # (1, n_chunks, hidden_dim)

            move_act = torch.stack([c["move_action"] for c in type_chunks]).to(dev)
            attack_act = torch.stack([c["attack_action"] for c in type_chunks]).to(dev)
            old_move_lp = torch.stack([c["old_move_lp"] for c in type_chunks]).to(dev)
            old_attack_lp = torch.stack([c["old_attack_lp"] for c in type_chunks]).to(dev)
            advantages = torch.stack([c["advantage"] for c in type_chunks]).to(dev)
            returns = torch.stack([c["ret"] for c in type_chunks]).to(dev)
            mask = torch.stack([c["mask"] for c in type_chunks]).to(dev)

            # Forward through model (sequence mode)
            move_logits, attack_logits, values = self.model.forward_sequence(
                obs_batch, hidden_batch, unit_type
            )
            # move_logits: (n_chunks, chunk_len, n_move)
            # values: (n_chunks, chunk_len, 1)
            values = values.squeeze(-1)

            # Compute new log probs
            move_dist = torch.distributions.Categorical(logits=move_logits)
            attack_dist = torch.distributions.Categorical(logits=attack_logits)

            new_move_lp = move_dist.log_prob(move_act)
            new_attack_lp = attack_dist.log_prob(attack_act)

            # Combined ratio (move and attack are independent)
            old_lp = old_move_lp + old_attack_lp
            new_lp = new_move_lp + new_attack_lp
            ratio = torch.exp(new_lp - old_lp)

            # Clipped surrogate
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * advantages
            policy_loss = -torch.min(surr1, surr2)

            # Value loss
            value_loss = F.mse_loss(values, returns, reduction="none")

            # Entropy bonus
            entropy = move_dist.entropy() + attack_dist.entropy()

            # Apply mask and sum
            policy_loss = (policy_loss * mask).sum()
            value_loss = (value_loss * mask).sum()
            entropy = (entropy * mask).sum()
            valid_count = mask.sum()

            total_policy_loss = total_policy_loss + policy_loss
            total_value_loss = total_value_loss + value_loss
            total_entropy = total_entropy + entropy
            total_valid = total_valid + valid_count.item()

        if total_valid == 0:
            return 0.0, 0.0, 0.0

        # Normalize by total valid steps
        avg_policy = total_policy_loss / total_valid
        avg_value = total_value_loss / total_valid
        avg_entropy = total_entropy / total_valid

        loss = avg_policy + cfg.value_coef * avg_value - cfg.entropy_coef * avg_entropy

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
        self.optimizer.step()

        return avg_policy.item(), avg_value.item(), avg_entropy.item()
