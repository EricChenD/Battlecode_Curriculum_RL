"""
Bridge between the RL bot (RestrictedPython) and the training loop (PyTorch).

The engine's restricted __import__ only whitelists random/math/enum plus the
bot's own package files.  env.py monkey-patches RobotRunner.import_call so that
`import rl_bridge` inside the bot returns this live module directly, bypassing
the whitelist.  The model and buffer globals are set by train.py before each
game, so get_action() has full access to the trained policy.

Global state
------------
model       : RLPolicy   — set by train.py before each batch
hidden_states : dict      — robot_id -> (1,1,hidden_dim) GRU state (carries across turns;
                             reset in bridge.reset() each new game)
buffer      : RolloutBuffer
"""
import torch
import torch.nn.functional as F

# ---- globals set by train.py ----
model = None                # RLPolicy instance
hidden_states = {}          # int -> Tensor(1, 1, hidden_dim)
buffer = None               # RolloutBuffer instance

# ---- micro modes (towers spawn at most one chosen unit per team) ----
single_soldier_mode = False
single_splasher_mode = False
single_mopper_mode = False
# Team A = index 0, Team B = index 1 (set by tower code when a soldier is built)
soldier_spawned = [False, False]
splasher_spawned = [False, False]
mopper_spawned = [False, False]

# Incremented in reset() so RestrictedPython bot code can drop stale policy caches.
game_epoch = 0

# ---- diagnostic stats (only collected when collect_stats=True) ----
# Flag-gated so training is not slowed by per-turn dict allocation.
# Set bridge.collect_stats = True to collect per-turn diagnostics.
collect_stats = False
game_stats = []             # list of per-turn dicts, one per robot per round

# ---- unit-type index mapping (matches obs.py in rl_bot) ----
UNIT_SOLDIER = 0
UNIT_MOPPER = 1
UNIT_SPLASHER = 2


class Transition:
    """One robot's single-turn data."""
    __slots__ = ("obs", "move_action", "attack_action",
                 "move_logprob", "attack_logprob", "value",
                 "reward", "done", "robot_id", "unit_type",
                 "hidden", "round_num",
                 "advantage", "ret")

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class RolloutBuffer:
    """Collects transitions from one or more games."""

    def __init__(self):
        self.transitions = []
        self.game_boundaries = []   # index where each game starts

    def add(self, t: Transition):
        self.transitions.append(t)

    def mark_game_start(self):
        self.game_boundaries.append(len(self.transitions))

    def clear(self):
        self.transitions.clear()
        self.game_boundaries.clear()

    def finalize_game(self, reward: float):
        """Assign terminal reward to the last turn of every robot in the most
        recent game."""
        start = self.game_boundaries[-1] if self.game_boundaries else 0
        # Find the last transition for each robot
        last_idx = {}
        for i in range(start, len(self.transitions)):
            rid = self.transitions[i].robot_id
            last_idx[rid] = i
        for i in last_idx.values():
            self.transitions[i].reward = reward
            self.transitions[i].done = True

    def __len__(self):
        return len(self.transitions)


def reset():
    """Call before each game to clear per-robot hidden states and stat buffer."""
    global hidden_states, soldier_spawned, splasher_spawned, mopper_spawned
    global game_epoch, game_stats
    hidden_states = {}
    soldier_spawned = [False, False]
    splasher_spawned = [False, False]
    mopper_spawned = [False, False]
    game_epoch += 1
    if collect_stats:
        game_stats = []


def is_single_soldier_mode() -> bool:
    """Called from RestrictedPython tower/bot code — avoid getattr(br,'single_soldier_mode')."""
    return single_soldier_mode


def is_single_splasher_mode() -> bool:
    """Called from RestrictedPython tower/bot code — avoid getattr(br,'single_splasher_mode')."""
    return single_splasher_mode


def is_single_mopper_mode() -> bool:
    """Called from RestrictedPython tower/bot code."""
    return single_mopper_mode


def skip_normal_heuristic_spawn_cycle() -> bool:
    """If True, try_spawn must not run the default S-M cycle (micro / team streams handle it)."""
    return (
        single_soldier_mode
        or single_splasher_mode
        or single_mopper_mode
    )


def read_game_epoch() -> int:
    """Policy cache reset in bot.py — avoid getattr(br,'game_epoch')."""
    return game_epoch


def micro_team_index(team) -> int:
    """Map Battlecode Team → 0 (A) or 1 (B).

    Do not import Team inside this function: RestrictedPython tower code calls this
    from the robot runner, and a failing inner import used to fall through and return
    1 for *both* teams (shared spawn slot → one side never spawns, rl_agent gets 0 ML steps).
    """
    try:
        v = team.value
        if v == 0:
            return 0
        if v == 1:
            return 1
    except Exception:
        pass
    return 1


def micro_spawn_already(idx: int, unit_type_idx: int = 0) -> bool:
    spawned = soldier_spawned
    if unit_type_idx == UNIT_MOPPER:
        spawned = mopper_spawned
    elif unit_type_idx == UNIT_SPLASHER:
        spawned = splasher_spawned
    if idx == 0:
        return spawned[0]
    return spawned[1]


def micro_mark_spawned(idx: int, unit_type_idx: int = 0) -> None:
    """RestrictedPython blocks assigning to rl_bridge.soldier_spawned[...]; call this instead."""
    global soldier_spawned, splasher_spawned, mopper_spawned
    spawned = soldier_spawned
    if unit_type_idx == UNIT_MOPPER:
        spawned = mopper_spawned
    elif unit_type_idx == UNIT_SPLASHER:
        spawned = splasher_spawned
    if idx == 0:
        spawned[0] = True
    elif idx == 1:
        spawned[1] = True


def get_action(obs_list, robot_id, unit_type_idx, move_mask, attack_mask,
               round_num=0):
    """Called from rl_bot/bot.py every turn for each mobile robot.

    Parameters
    ----------
    obs_list    : list[float]  — 105 floats built by obs.py (must match Config.obs_dim)
    robot_id    : int          — from get_id()
    unit_type_idx : int        — 0=soldier, 1=mopper, 2=splasher
    move_mask   : list[int]    — 9 ints, 1 = legal
    attack_mask : list[int]    — 2 ints [no-engage, engage], 1 = legal
    round_num   : int          — current game round

    Returns
    -------
    (move_idx, attack_idx) : tuple[int, int]
    """
    global model, hidden_states, buffer

    if model is None:
        raise RuntimeError(
            "rl_bridge.model is None — run train.py / evaluate.py (or set rl.bridge.model) "
            "before run_game; RL mobile units call get_action every turn."
        )
    _fwd = getattr(model, "forward", None)
    if _fwd is None or not callable(_fwd):
        raise RuntimeError(
            "rl_bridge.model has no callable forward() — model may be corrupted or not an "
            "RLPolicy instance."
        )

    dev = next(model.parameters()).device
    ut = int(unit_type_idx)
    obs_t = torch.tensor(obs_list, dtype=torch.float32, device=dev).unsqueeze(0)

    # Retrieve or initialize hidden state for this robot
    if robot_id not in hidden_states:
        hidden_states[robot_id] = model.initial_hidden(batch_size=1)
    h = hidden_states[robot_id]

    with torch.no_grad():
        move_logits, attack_logits, value, new_h = model(obs_t, h, ut)

    hidden_states[robot_id] = new_h

    # Mask invalid actions (set logits to -inf)
    move_mask_t = torch.tensor(move_mask, dtype=torch.bool, device=dev)
    attack_mask_t = torch.tensor(attack_mask, dtype=torch.bool, device=dev)

    move_logits[0, ~move_mask_t] = -1e8
    attack_logits[0, ~attack_mask_t] = -1e8

    move_dist = torch.distributions.Categorical(logits=move_logits[0])
    attack_dist = torch.distributions.Categorical(logits=attack_logits[0])
    move_idx = move_dist.sample().item()
    attack_idx = attack_dist.sample().item()
    idx_t = torch.tensor(move_idx, device=dev)
    idx_a = torch.tensor(attack_idx, device=dev)
    move_lp = move_dist.log_prob(idx_t).item()
    attack_lp = attack_dist.log_prob(idx_a).item()

    # Collect per-turn diagnostic stats (only when explicitly enabled)
    if collect_stats:
        game_stats.append({
            "round":       round_num,
            "robot_id":    robot_id,
            "unit_type":   ut,
            "obs":         obs_list[:],
            "move_action": move_idx,
            "attack_action": attack_idx,
            "value":       value.item(),
        })

    # Store transition (reward and done filled in later by finalize_game)
    if buffer is not None:
        buffer.add(Transition(
            obs=obs_list[:],
            move_action=move_idx,
            attack_action=attack_idx,
            move_logprob=move_lp,
            attack_logprob=attack_lp,
            value=value.item(),
            reward=0.0,
            done=False,
            robot_id=robot_id,
            unit_type=ut,
            hidden=h.clone(),
            round_num=round_num,
        ))

    return (move_idx, attack_idx)
