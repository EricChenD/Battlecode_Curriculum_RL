"""
RLPolicy — GRU + shared trunk + 3 unit-type heads.

Architecture
------------
obs(105) -> Linear(105,128) -> ReLU -> Linear(128,128) -> ReLU  [shared trunk]
        -> GRU(128,128)                                         [recurrent core]
        -> UnitHead_k: Linear(128,64) -> ReLU                  [per unit type k]
            |-- actor_move:   Linear(64, 9)
            |-- actor_attack: Linear(64, 2)
            +-- critic:       Linear(64, 1)

Three heads for k in {soldier=0, mopper=1, splasher=2}.
During forward, unit_type selects which head to use.

Attack action space — binary for all unit types:
  Index 0 = no-engage
  Index 1 = engage (bot.py scripted logic picks the best target)

  Tile targeting and refill are scripted in rl_bot/bot.py.
  All three heads share n_attack=2; selected by unit_type at forward time.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class UnitHead(nn.Module):
    """Actor-critic head for one unit type."""

    def __init__(self, input_dim: int, head_hidden: int,
                 n_move: int, n_attack: int):
        super().__init__()
        self.fc = nn.Linear(input_dim, head_hidden)
        self.actor_move = nn.Linear(head_hidden, n_move)
        self.actor_attack = nn.Linear(head_hidden, n_attack)
        self.critic = nn.Linear(head_hidden, 1)

    def forward(self, x):
        h = F.relu(self.fc(x))
        return self.actor_move(h), self.actor_attack(h), self.critic(h)


class RLPolicy(nn.Module):
    def __init__(self, obs_dim: int = 105, hidden_dim: int = 128,
                 head_hidden: int = 64, n_move: int = 9,
                 n_attack_per_type=None, n_unit_types: int = 3):
        super().__init__()
        if n_attack_per_type is None:
            n_attack_per_type = [2, 2, 2]  # binary engage per unit type
        self.hidden_dim = hidden_dim

        # Shared trunk
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # GRU recurrent core
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)

        # Per-unit-type heads — each has its own actor_attack output size
        self.heads = nn.ModuleList([
            UnitHead(hidden_dim, head_hidden, n_move, n_attack_per_type[k])
            for k in range(n_unit_types)
        ])

    def initial_hidden(self, batch_size: int = 1) -> torch.Tensor:
        """Zero-initialized GRU hidden state: (1, batch, hidden_dim)."""
        dev = next(self.parameters()).device
        return torch.zeros(
            1, batch_size, self.hidden_dim, device=dev, dtype=torch.float32)

    def forward(self, obs: torch.Tensor, hidden: torch.Tensor,
                unit_type: int):
        """
        Single-step forward (used during data collection).

        Parameters
        ----------
        obs : (1, obs_dim) or (batch, obs_dim)
        hidden : (1, batch, hidden_dim)  GRU hidden state
        unit_type : int  0=soldier, 1=mopper, 2=splasher

        Returns
        -------
        move_logits : (batch, n_move)
        attack_logits : (batch, n_attack)
        value : (batch, 1)
        new_hidden : (1, batch, hidden_dim)
        """
        x = self.trunk(obs)                    # (batch, hidden_dim)
        x = x.unsqueeze(1)                     # (batch, 1, hidden_dim)
        gru_out, new_hidden = self.gru(x, hidden)
        gru_out = gru_out.squeeze(1)           # (batch, hidden_dim)
        move_logits, attack_logits, value = self.heads[unit_type](gru_out)
        return move_logits, attack_logits, value, new_hidden

    def forward_sequence(self, obs_seq: torch.Tensor,
                         hidden: torch.Tensor, unit_type: int):
        """
        Multi-step forward over a chunk (used during PPO update).

        Parameters
        ----------
        obs_seq : (batch, seq_len, obs_dim)
        hidden : (1, batch, hidden_dim)
        unit_type : int

        Returns
        -------
        move_logits : (batch, seq_len, n_move)
        attack_logits : (batch, seq_len, n_attack)
        values : (batch, seq_len, 1)
        """
        x = self.trunk(obs_seq)                # (batch, seq_len, hidden_dim)
        gru_out, _ = self.gru(x, hidden)       # (batch, seq_len, hidden_dim)

        # Apply the head at each timestep
        batch, seq_len, hdim = gru_out.shape
        flat = gru_out.reshape(batch * seq_len, hdim)
        ml, al, v = self.heads[unit_type](flat)
        ml = ml.view(batch, seq_len, -1)
        al = al.view(batch, seq_len, -1)
        v = v.view(batch, seq_len, 1)
        return ml, al, v
