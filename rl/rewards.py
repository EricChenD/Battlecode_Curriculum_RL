"""
Pluggable reward functions for Battlecode 2025 RL training.

Each reward function takes the rollout buffer transitions and game metadata,
then assigns per-transition rewards.  The sparse win/loss signal is always
applied; reward functions add ADDITIONAL shaping on top.

HOW TO ADD A NEW REWARD FUNCTION
---------------------------------
1. Write a function with signature:
       def my_reward(transitions, game_meta, config) -> None
   It should modify each transition's .reward field IN PLACE.

2. Register it:
       @register("my_reward")
       def my_reward(transitions, game_meta, config):
           ...

3. Use it:
       python -m rl.train --reward my_reward

All reward functions are POTENTIAL-BASED to prevent reward hacking:
       F(s, s') = gamma * Phi(s') - Phi(s)
where Phi(s) is a scalar potential over the current state.  This guarantees
the total shaped reward over an episode is bounded and the optimal policy is
unchanged regardless of trajectory length.

game_meta dict contains:
    win       : bool   — did the RL agent win?
    map       : str    — map name
    n_rounds  : int    — how many rounds the game lasted (up to 2000)

Observation vector: 105 floats — full index map in rl_bot/obs.py build_observation().
    Baseline features [0–54] match the older 55-float prefix, except SRP moved:
    [52] is_adjacent_to_tower   [53] nearest_ally_tower_paint_ratio
    [54] nearest_srp_center_dist/60
    [55–104] 5×5 local terrain/paint + entity channels (row-major).

attack_action indices (binary RL — tile targeting scripted in bot.py):
    0 = no-engage   1 = engage (refill / attack chosen by scripted_engage)
"""
from typing import List, Callable, Dict, Any

from rl.bridge import Transition


# ---- registry ----

REWARD_REGISTRY: Dict[str, Callable] = {}


def register(name: str):
    """Decorator to register a reward function by name."""
    def decorator(fn):
        REWARD_REGISTRY[name] = fn
        return fn
    return decorator


def get_reward_fn(name: str) -> Callable:
    if name not in REWARD_REGISTRY:
        available = ", ".join(sorted(REWARD_REGISTRY.keys()))
        raise ValueError(f"Unknown reward function '{name}'. "
                         f"Available: {available}")
    return REWARD_REGISTRY[name]


def list_reward_fns() -> List[str]:
    return sorted(REWARD_REGISTRY.keys())


# ---- helpers ----

def _by_robot(transitions: List[Transition]) -> Dict[int, List[int]]:
    """Group transition indices by robot id."""
    groups: Dict[int, List[int]] = {}
    for i in range(len(transitions)):
        rid = transitions[i].robot_id
        if rid not in groups:
            groups[rid] = []
        groups[rid].append(i)
    return groups


def _clamp01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _local_enemy_paint_adjacent_ruin(obs: List[float]) -> float:
    """How much enemy-painted turf sits orthogonally next to a visible ruin cell (5×5 grid).

    Terrain channel [55-79]: 1.0 = ruin, ~0.75 = enemy paint. Used to reward clearing
    around an uncompleted ruin without adding observation dimensions.
    """
    if len(obs) < 105:
        return 0.0
    hits = 0.0
    for ci in range(25):
        if obs[55 + ci] < 0.92:
            continue
        cy = ci // 5
        cx = ci % 5
        for ni in range(25):
            ny = ni // 5
            nx = ni % 5
            manh = abs(ny - cy) + abs(nx - cx)
            if manh != 1:
                continue
            te = obs[55 + ni]
            if te > 0.70 and te < 0.82:
                hits = hits + 1.0
    if hits > 4.0:
        hits = 4.0
    return hits / 4.0


def _soldier_opposite_moves(move_a: int, move_b: int) -> bool:
    """True if move indices are opposite directions (rl_bot MOVE_DIRS: 1=N .. 8=NW).

    Used to penalize ping-ponging between two tiles. Index 0 is CENTER — never
    opposite another move here.
    """
    if move_a <= 0 or move_a > 8:
        return False
    if move_b <= 0 or move_b > 8:
        return False
    opposites = {
        1: 5, 5: 1,
        2: 6, 6: 2,
        3: 7, 7: 3,
        4: 8, 8: 4,
    }
    return opposites.get(move_a, -1) == move_b


# rl_bot MOVE_DIRS index 1..8: N, NE, E, SE, S, SW, W, NW (same frame as obs [28-33]).
_MOVE_DX = [0, 0, 1, 1, 1, 0, -1, -1, -1]
_MOVE_DY = [0, 1, 1, 0, -1, -1, -1, 0, 1]


def _bearing_dot_to_threat(obs: List[float], move_action: int) -> float:
    """Alignment of chosen move with vector toward the closer of enemy robot or enemy paint.

    obs [28-30] nearest enemy robot dx,dy,dist/60; [31-33] nearest enemy paint dx,dy,dist/60.
    Returns value in [-~2, ~2]; positive => step points toward the nearer threat.
    """
    if move_action <= 0 or move_action > 8:
        return 0.0
    er = obs[30]
    ep = obs[33]
    if er < 0.995 and er <= ep:
        dx = obs[28]
        dy = obs[29]
    else:
        dx = obs[31]
        dy = obs[32]
    return dx * _MOVE_DX[move_action] + dy * _MOVE_DY[move_action]


def _neutral_wasteland_gate(t: Transition) -> float:
    """How much local vision is 'empty frontier' (mostly neutral, little ally/enemy paint).

    Returns ~1.0 in the failure mode the user described: meandering in neutral with
    almost no contest paint visible — used to gate march vs zig-zag penalties.
    """
    n = t.obs[8]
    e = t.obs[7]
    a = t.obs[6]
    if n < 0.54:
        return 0.0
    if e > 0.17:
        return 0.0
    if a > 0.40:
        return 0.0
    g = (n - 0.54) / 0.46
    if g > 1.0:
        g = 1.0
    g = g * (0.17 - e) / 0.17
    g = g * (0.40 - a) / 0.40
    if g < 0.0:
        return 0.0
    if g > 1.0:
        return 1.0
    return g


def _apply_exploration_pressure(transitions: List[Transition], config,
                              exploration_scale: float = 1.0,
                              unit_type_filter: Any = None) -> None:
    """Reward novelty and penalize stall loops across all curriculum stages.

    The pressure is intentionally strong: repeated no-progress/no-engage behavior
    accumulates quickly, with extra penalty when hiding on already-safe ally paint.

    exploration_scale: scales novelty bonus and ally-hide stall extra (soldier micro ~1.45).
    unit_type_filter: if set (0=soldier, 1=mopper, 2=splasher), only apply to that unit type.
    """
    w = getattr(config, "dense_reward_weight", 0.05)
    groups = _by_robot(transitions)

    # Grid quantization for novelty bonus (obs map_x/map_y in [0, 1]).
    grid_bins = 8
    novel_cell_bonus = w * 2.0 * exploration_scale

    # Stall detection parameters.
    stationary_eps = 0.008
    stall_start = 3
    stall_base = w * 2.8
    stall_growth = w * 0.9
    ally_hide_extra = w * 2.3 * exploration_scale

    for _, indices in groups.items():
        if not indices:
            continue
        if unit_type_filter is not None:
            if transitions[indices[0]].unit_type != unit_type_filter:
                continue

        visited = set()
        stall_streak = 0

        first = transitions[indices[0]]
        fx = first.obs[37]
        fy = first.obs[38]
        fcell = (int(fx * grid_bins), int(fy * grid_bins))
        visited.add(fcell)

        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]

            x = curr.obs[37]
            y = curr.obs[38]
            cell = (int(x * grid_bins), int(y * grid_bins))
            if cell not in visited:
                visited.add(cell)
                # Early-game novelty is most valuable; keep a floor so late game still explores.
                early = 1.0 - curr.obs[2]
                if early < 0.25:
                    early = 0.25
                curr.reward = curr.reward + novel_cell_bonus * early

            dx = x - prev.obs[37]
            dy = y - prev.obs[38]
            stationary = abs(dx) <= stationary_eps and abs(dy) <= stationary_eps
            idle_engage = curr.attack_action == 0

            if stationary and idle_engage:
                stall_streak = stall_streak + 1
            else:
                stall_streak = 0

            if stall_streak >= stall_start:
                growth = stall_streak - stall_start
                penalty = stall_base + stall_growth * growth
                if curr.obs[42] >= 0.5:
                    penalty = penalty + ally_hide_extra
                curr.reward = curr.reward - penalty


def _phi_territory(t: Transition, w: float) -> float:
    """Potential for Strategy 1 — exploratory / territory capturing.

    Per-unit weights (from specs):
      paint_ratio : splasher 1.5x (300 cap, 50 paint/action — must conserve)
                    mopper   0.3x (100 cap, less critical)
                    soldier  0.5x (200 cap, efficient painter)
      hp_ratio    : mopper   3.0x (50 HP — dies in 1-2 hits)
                    soldier  0.5x (250 HP — more resilient)
                    splasher 1.0x (150 HP — moderate)
      territory   : soldier + splasher 1.0x (primary painters)
                    mopper   0.5x (support role)
      neutral_frac: splasher 2.0x (AoE best at clearing large neutral zones)
                    soldier  1.0x (efficient per-tile painter)
                    mopper   0.3x (not a painter)
    """
    is_s = t.obs[3]  # soldier
    is_m = t.obs[4]  # mopper
    is_x = t.obs[5]  # splasher

    territory   = w * (1.0*is_s + 0.5*is_m + 1.0*is_x) * (t.obs[6] - t.obs[7])
    paint_cons  = w * (0.5*is_s + 0.3*is_m + 1.5*is_x) * t.obs[0]
    survival    = w * (0.5*is_s + 3.0*is_m + 1.0*is_x) * t.obs[1]
    neutral     = w * (1.0*is_s + 0.3*is_m + 2.0*is_x) * t.obs[8]

    return territory + paint_cons + survival + neutral


def _phi_stigmergic(t: Transition, w: float) -> float:
    """Potential for Strategy 2 — stigmergic / tower building.

    Per-unit weights:
      ruin_prox  : soldier only (only soldiers run the scripted build)
      enemy_deny : mopper 2x (clears enemy paint blocking pattern tiles)
                   splasher 1.5x (AoE can clear large patches)
      ally_towers: all units equally (infrastructure benefits everyone)
      paint_cons : soldier 1.5x (needs 80+ paint to commit to a build)
    """
    is_s = t.obs[3]
    is_m = t.obs[4]
    is_x = t.obs[5]

    ruin_prox   = w * 2.0 * is_s * (1.0 - t.obs[36])       # dist=1.0 when not found
    ally_towers = w * 0.5 * (t.obs[13] + t.obs[14] + t.obs[15])  # all ally tower types / 20
    enemy_deny  = w * (0.5*is_s + 2.0*is_m + 1.5*is_x) * (1.0 - t.obs[7])
    paint_cons  = w * (1.5*is_s + 0.3*is_m + 1.0*is_x) * t.obs[0]

    return ruin_prox + ally_towers + enemy_deny + paint_cons


def _phi_combat(t: Transition, w: float) -> float:
    """Potential for Strategy 3 — combat / attack heavy.

    Per-unit weights:
      enemy_deny  : mopper 2x (mop swing + mop tile speciality)
                    splasher 1.5x (can overwrite enemy paint in inner radius)
      tower_prox  : soldier 1.5x (50 dmg/attack to towers)
                    mopper  0.0x (too fragile to be near towers)
                    splasher 1.0x (100 dmg/attack to towers)
      robot_prox  : mopper  2.0x (mop swing hits up to 6 nearby robots)
                    soldier + splasher 0.3x (not their forte)
      hp_ratio    : mopper  4.0x (50 HP = one mistake = dead)
    """
    is_s = t.obs[3]
    is_m = t.obs[4]
    is_x = t.obs[5]

    # Proximity: dist stored as dist/60 so lower = closer, 1.0 = not found
    enemy_tower_prox = 1.0 - t.obs[27]   # nearest enemy tower dist/60
    enemy_robot_count = t.obs[16] + t.obs[17] + t.obs[18]  # enemy soldier+mopper+splasher /20

    enemy_deny  = w * (1.0*is_s + 2.0*is_m + 1.5*is_x) * (1.0 - t.obs[7])
    tower_prox  = w * (1.5*is_s + 0.0*is_m + 1.0*is_x) * enemy_tower_prox
    robot_prox  = w * (0.3*is_s + 2.0*is_m + 0.3*is_x) * enemy_robot_count
    survival    = w * (0.5*is_s + 4.0*is_m + 1.0*is_x) * t.obs[1]

    return enemy_deny + tower_prox + robot_prox + survival


def _phi_soldier_paint_micro(t: Transition, w: float) -> float:
    """Coverage + carrying paint + low-paint safety + ruin/mark/SRP + tower refill pull."""
    ally = t.obs[6]
    neutral = t.obs[8]
    enemy = t.obs[7]
    paint_r = t.obs[0]
    ally_tile = t.obs[42]
    enemy_tile = t.obs[43]
    non_ally_tile = 1.0 - ally_tile
    # Encourage escaping unsafe terrain when paint gets low.
    # low_paint \in [0,1] once paint_ratio drops below 0.35.
    low_paint = 0.35 - paint_r
    if low_paint < 0.0:
        low_paint = 0.0
    if low_paint > 0.35:
        low_paint = 0.35
    low_paint = low_paint / 0.35
    # Softer generic map painting so ruin/SRP/marks + refill compete (was drowning objectives).
    coverage = w * (1.2 * ally + 0.85 * (1.0 - neutral) - 0.35 * enemy)
    paint_carry = w * 0.22 * paint_r
    # Standing on ally paint: repainting here wastes inventory (common failure mode).
    ally_tile_waste = w * 1.15 * ally_tile * (0.5 + 0.5 * paint_r)
    # Enemy tile is riskier than neutral; weight it higher.
    low_paint_risk = w * low_paint * (0.7 * non_ally_tile + 0.6 * enemy_tile)
    # Tower pull uses a wider low-paint band than risk — refill route matters before crisis.
    ally_tower_dist = t.obs[24]
    ally_tow_prox = _clamp01(1.0 - ally_tower_dist)
    low_refill = 0.48 - paint_r
    if low_refill < 0.0:
        low_refill = 0.0
    if low_refill > 0.48:
        low_refill = 0.48
    low_refill = low_refill / 0.48
    refill_seek = w * low_refill * ally_tow_prox * 2.85
    # Ruins / resource patterns / marks — primary structured objectives (tower line).
    ruin_dist = t.obs[36]
    ruin_pull = w * 1.65 * _clamp01(1.0 - ruin_dist)
    srp_dist = t.obs[54]
    srp_pull = w * 1.45 * _clamp01(1.0 - srp_dist)
    mark_here = t.obs[44] + t.obs[45]
    mark_bonus = w * 1.25 * mark_here
    ruin_near = _clamp01(1.0 - ruin_dist)
    ruin_mark_boost = w * 1.05 * ruin_near * _clamp01(mark_here)
    # Near a ruin but vision is mostly enemy paint — still penalize, but milder so units
    # can contest patterns instead of only fleeing.
    ruin_contested = w * 0.42 * ruin_near * enemy
    return (coverage + paint_carry + refill_seek + ruin_pull + srp_pull + mark_bonus
            + ruin_mark_boost - ally_tile_waste - low_paint_risk - ruin_contested)


def _phi_paint_coverage_micro(t: Transition, w: float) -> float:
    """Compress neutral → ally paint using local vision fractions only."""
    ally = t.obs[6]
    neutral = t.obs[8]
    enemy = t.obs[7]
    return w * (2.0 * ally + 1.0 * (1.0 - neutral) - 0.5 * enemy)


def _phi_splasher_paint_micro(t: Transition, w: float) -> float:
    """Splasher micro: reward net new coverage and paint economy."""
    ally = t.obs[6]
    enemy = t.obs[7]
    neutral = t.obs[8]
    paint_r = t.obs[0]
    ally_tile = t.obs[42]
    enemy_tile = t.obs[43]
    enemy_def_tower_seen = t.obs[21]  # enemy defense towers / 20
    enemy_tower_dist = t.obs[27]      # nearest enemy tower dist / 60 (1.0 => not found)

    # Splashers should favor converting enemy/neutral paint while avoiding
    # allied-overwrite behavior (proxied by high-ally local vision).
    coverage = w * (2.0 * ally + 1.8 * enemy + 1.3 * (1.0 - neutral))
    ally_overwrite_proxy = w * 2.2 * ally

    # Splasher attacks are expensive (50 paint), so remaining paint matters.
    paint_carry = w * 1.4 * paint_r

    # Being on enemy paint while low paint is especially dangerous.
    low_paint = 0.40 - paint_r
    if low_paint < 0.0:
        low_paint = 0.0
    if low_paint > 0.40:
        low_paint = 0.40
    low_paint = low_paint / 0.40
    low_paint_risk = w * low_paint * (0.8 * (1.0 - ally_tile) + 0.9 * enemy_tile)
    neutral_under = (1.0 - ally_tile) * (1.0 - enemy_tile)
    neutral_starve = w * low_paint * neutral_under * 2.0

    # When paint is low, steer toward nearest ally tower for refill (obs [22-24] dist in [24]).
    ally_tower_dist = t.obs[24]
    ally_tow_prox = _clamp01(1.0 - ally_tower_dist)
    refill_seek = w * low_paint * ally_tow_prox * 1.25

    # Encourage backing out of defense-tower zones while still allowing pressure elsewhere.
    tower_prox = _clamp01(1.0 - enemy_tower_dist)
    tower_w = 0.8
    tower_danger = w * tower_w * enemy_def_tower_seen * tower_prox

    return (coverage + paint_carry + refill_seek - ally_overwrite_proxy
            - low_paint_risk - neutral_starve - tower_danger)


def _phi_mopper_clear_micro(t: Transition, w: float,
                            support_aggro: bool = False) -> float:
    """Single-mopper micro: reach enemy-painted tiles (map center patches) and clear them.

    Uses vision enemy fraction [7], nearest enemy paint features [31-33], current tile [42-43].

    support_aggro: when True (mopper_soldier_support_micro only), weight seeking enemy
    paint / leaving the ally bubble much more heavily — discourages turtling on spawn.
    """
    ally = t.obs[6]
    enemy = t.obs[7]
    neutral = t.obs[8]
    paint_r = t.obs[0]
    ally_tile = t.obs[42]
    enemy_tile = t.obs[43]

    # Pull toward nearest sensed enemy paint (dist/60 in [33]; 1.0 => none sensed).
    en_paint_dist = t.obs[33]
    near_ep = _clamp01(1.0 - en_paint_dist)
    enemy_paint_sensed = 1.0 if en_paint_dist < 0.999 else 0.0

    # Strong shaping once opponent paint enters vision (sqrt(20)): PBRS rewards *closing*
    # distance aggressively without scripting moves in rl_bridge.
    rush_visible = enemy_paint_sensed * near_ep

    # Strong incentive to shrink local enemy paint footprint and convert contested area.
    # Prefer **seeing** opponent territory (`enemy`); rewarding (1−enemy) peaks on empty /
    # neutral scans and discouraged rushing from spawn.
    ew = 4.35 if support_aggro else 2.95
    nw = 1.08 if support_aggro else 1.0
    if support_aggro:
        ew_term = ew * enemy
    else:
        ew_term = ew * max(enemy, 0.07)
    clear_field = w * (2.0 * ally + ew_term + nw * (1.0 - neutral))

    sk = 6.35 if support_aggro else 5.85
    rush_scale = 20.5 if support_aggro else 24.5
    ah = 0.68 if support_aggro else 0.35
    oeb = 2.05 if support_aggro else 0.95

    # Navigate toward visible enemy paint blobs; ``rush_visible`` dominates once sensed.
    paint_seek = w * (sk * near_ep + rush_scale * rush_visible)

    # Mild paint inventory (moppers stall when empty).
    paint_carry = w * 0.35 * paint_r

    # Bonus when standing on enemy paint (mop / swing clears from this tile).
    on_enemy_bonus = w * oeb * enemy_tile

    # Small waste penalty on pure ally turf when local contest exists elsewhere.
    contest = enemy + (1.0 - neutral)
    if contest > 1.0:
        contest = 1.0
    ally_hide = w * ah * ally_tile * ally * contest

    out = clear_field + paint_seek + paint_carry + on_enemy_bonus - ally_hide

    if support_aggro:
        # Stay in the fight: potential is high while enemy paint is visible AND we're on it
        # or closing on the blob — discourages wandering off after contact.
        contest_stay = w * 3.15 * enemy * (0.52 * enemy_tile + 0.48 * near_ep)
        out = out + contest_stay

        # "Blind home" — mostly ally paint in vision and standing on ally tile: leave.
        blind_home = w * 0.72 * ally_tile * ally * max(0.0, 0.42 - enemy)
        out = out - blind_home
        # Corner pockets (far from center + almost no enemy paint in sight) — penalise
        # camping on decorative / spawn-adjacent turf instead of contesting.
        mx_c = t.obs[37]
        my_c = t.obs[38]
        edge = abs(mx_c - 0.5) + abs(my_c - 0.5)
        corner_hide = (
            w * 0.88
            * max(0.0, edge - 0.52)
            * max(0.0, 0.25 - enemy)
            * (0.35 + 0.65 * ally)
        )
        out = out - corner_hide

        # Ruin contest: extra pull when a ruin is close but no enemy tower is in sensing
        # range on that approach (obs[27]→1 = far or unseen). Encourages racing to clear
        # surrounding paint before a tower comes online. Uses local grid to spot enemy
        # paint orthogonal to a ruin cell (moppers cannot mop ruin squares themselves).
        ruin_near = _clamp01(1.0 - t.obs[36])
        enemy_tower_dist_n = t.obs[27]
        tower_far_or_absent = enemy_tower_dist_n
        open_ruin = ruin_near * tower_far_or_absent
        adj_enemy = _local_enemy_paint_adjacent_ruin(t.obs)
        broad_contest = enemy + 0.62 * enemy_tile
        if broad_contest > 1.0:
            broad_contest = 1.0
        contest_sig = broad_contest
        if adj_enemy > contest_sig:
            contest_sig = adj_enemy
        ruin_prebuild_bonus = w * 1.42 * open_ruin * contest_sig

        # Enemy tower already up: penalize staying under tower fire while fragile.
        tower_close = _clamp01(1.0 - enemy_tower_dist_n)
        hp_r = t.obs[1]
        vuln = _clamp01(1.0 - hp_r)
        # Per-type counts are /20 — stretch so one tower-in-vision registers strongly.
        tower_presence = (t.obs[19] + t.obs[20] + t.obs[21]) * 14.0
        if tower_presence > 1.0:
            tower_presence = 1.0
        def_bias = 1.0 + 2.4 * t.obs[21]
        hanging_under_tower = (
            w * 1.48 * tower_close * vuln * tower_presence * def_bias
        )

        # Neutral desert / unexplored band: discourage lingering where neither team paints.
        neutral_slosh = (
            w * 6.0
            * max(0.0, neutral - 0.53)
            * max(0.0, 0.20 - enemy)
            * max(0.0, 0.40 - ally)
        )

        out = out + ruin_prebuild_bonus - hanging_under_tower - neutral_slosh

    return out


def _ally_seek_from_local_entity_grid(t: Transition) -> float:
    """Approximate 'move toward ally' using only existing obs [80-104] entity channel.

    Same 105-dim obs for all unit types (IPPO shared trunk).
    Ally cells encode as ~0.5; we take the closest ally cell to the local center.
    """
    obs = t.obs
    if len(obs) < 105:
        return 0.0
    best_d2 = 9999
    for i in range(25):
        v = obs[80 + i]
        if v < 0.45 or v > 0.55:
            continue
        dy = i // 5 - 2
        dx = i % 5 - 2
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
    if best_d2 >= 9999:
        return 0.0
    dist = best_d2 ** 0.5
    return _clamp01(1.0 - dist / 6.0)


def _phi_mopper_support_bonus(t: Transition, w: float) -> float:
    """Extra potential for mopper_soldier_support_micro — meaningful pursuits.

    1) Chase enemy *units* — nearest enemy robot distance [30].
    2) Chase enemy *territory* — nearest enemy-painted tile [33].
    3) Chase *allies* — proxy from 5×5 **entity** channel [80-104] (ally≈0.5), gated
       by paint stash for delivery trips.
    4) **Pull toward map center** when sensors are blind — HIGH near mid, LOW in corners,
       using ``map_x`` / ``map_y`` [37-38]. (Earlier we mistakenly rewarded *distance from*
       center, which peaked in corners and encouraged parking there.)
    """
    paint_r = t.obs[0]
    chase_enemy = _clamp01(1.0 - t.obs[30])
    chase_enemy_paint = _clamp01(1.0 - t.obs[33])
    chase_ally = _ally_seek_from_local_entity_grid(t)
    share_gate = 0.18 + 0.82 * _clamp01(paint_r)
    mx = t.obs[37]
    my = t.obs[38]
    enemy_vis = t.obs[7]
    # Near map center => high; corners => low — only when **not** already in a contest:
    # suppress “march to mid” once enemy paint or enemy fraction is in view.
    center_pull = _clamp01(1.0 - (abs(0.5 - mx) + abs(0.5 - my)))
    if t.obs[33] >= 0.98:
        march_gate = 1.0
    else:
        march_gate = 0.28
    near_paint_open = _clamp01(1.0 - t.obs[33])
    contest_sig = enemy_vis * 6.0
    if contest_sig > 1.0:
        contest_sig = 1.0
    np_gate = near_paint_open * 0.95
    if np_gate > contest_sig:
        contest_sig = np_gate
    explore_suppress = 1.0 - 0.82 * contest_sig

    return w * (
        2.75 * chase_enemy
        + 3.05 * chase_enemy_paint
        + 0.72 * chase_ally * share_gate
        + 0.38 * center_pull * march_gate * explore_suppress
    )


def _phi_territory_engaged(t: Transition, w: float) -> float:
    """Territory potential weighted up when vision shows neutral/enemy (contested)."""
    gate = 0.35 + 0.65 * max(t.obs[8], t.obs[7])
    return gate * _phi_territory(t, w)


def _mopper_passive_near_threat_penalty(t: Transition, w: float) -> float:
    """Direct penalty (return value to **subtract** from reward) when a mopper skips a mop.

    Fires when:
      - ``attack_action == 0`` (chose not to engage),
      - action cooldown is low (``obs[40]`` — normalized; **small** = ready to act),
      - movement is not hard-locked (``obs[39]``),
      - not out of paint (``obs[51]``),
      - an enemy **robot** or **enemy-painted tile** is close (``obs[30]``, ``obs[33]``),
      - there is visible enemy paint to care about (``obs[7]`` and/or standing on enemy
        tile ``obs[43]``).

    Uses the same 105-dim layout as ``rl_bot/obs.py``; no mask snapshot — approximate
    legality via proximity + cooldown only.
    """
    if t.unit_type != 1:
        return 0.0
    o = t.obs
    if len(o) < 54:
        return 0.0
    if t.attack_action != 0:
        return 0.0
    if o[51] > 0.5:
        return 0.0
    # Action ready: low fraction == little cooldown remaining.
    if o[40] > 0.14:
        return 0.0
    if o[39] > 0.52:
        return 0.0
    er = o[30]
    ep = o[33]
    if er > 0.97 and ep > 0.97:
        return 0.0
    d_threat = er
    if ep < d_threat:
        d_threat = ep
    if d_threat > 0.34:
        return 0.0
    on_enemy_tile = 1.0 if o[43] > 0.5 else 0.0
    contest = o[7] + 0.9 * on_enemy_tile
    if contest < 0.07:
        return 0.0
    if contest > 1.0:
        contest = 1.0
    urgency = _clamp01((0.34 - d_threat) / 0.34)
    return w * 3.35 * urgency * contest


def _behavioral_bonus(t: Transition, w: float) -> float:
    """Direct action-based reward signal (NOT potential-based).

    Potential-based shaping provides zero gradient for the choice to move vs.
    stay or engage vs. not — it only rewards the resulting state.  These direct
    bonuses give the policy an immediate signal that movement and engagement
    are good, and that running out of paint is bad.

    Components (all scaled by w):
      +0.4  moved this step (move_action != 0) — any movement is good
      +0.4  engaged this step (attack_action == 1) — attacking/painting is good
      -2.0  out of paint (obs[51]=1) — 20 HP/turn damage, can't act
      -0.5  standing on enemy paint without engaging — passively ceding territory
    """
    bonus = 0.0

    # Reward movement
    if t.move_action != 0:
        bonus = bonus + w * 0.4

    # Reward engagement (scripted targeting picks optimal target)
    if t.attack_action == 1:
        bonus = bonus + w * 0.4

    # Heavy penalty for running out of paint — this kills robots
    if t.obs[51] > 0.5:
        bonus = bonus - w * 2.0

    # Mild penalty for passively standing on enemy paint (ceding territory)
    if t.obs[43] > 0.5 and t.attack_action == 0:
        bonus = bonus - w * 0.5

    return bonus


# ---- registered reward functions ----

def reward_engaged_territory(transitions: List[Transition], game_meta: dict,
                             config) -> None:
    """Territory shaping with contested-vision gate + binary engage bonus."""
    w = getattr(config, "dense_reward_weight", 0.05)
    gamma = getattr(config, "gamma", 0.99)
    engage_bonus = w * 3.0
    n_attack = getattr(config, "n_attack_per_type", [2, 2, 2])

    groups = _by_robot(transitions)
    for _, indices in groups.items():
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]
            shaped = (gamma * _phi_territory_engaged(curr, w)
                      - _phi_territory_engaged(prev, w))
            transitions[indices[j]].reward = transitions[indices[j]].reward + shaped

    for t in transitions:
        ut = t.unit_type
        if 0 <= ut < len(n_attack):
            na = n_attack[ut]
            if na == 2 and t.attack_action == 1:
                t.reward = t.reward + engage_bonus
            elif na > 2 and t.attack_action == na - 1:
                t.reward = t.reward + engage_bonus
    _apply_exploration_pressure(transitions, config)


def reward_paint_coverage_micro(transitions: List[Transition], game_meta: dict,
                                config) -> None:
    """Micro-map paint coverage + binary engage bonus (weak opponent smoke tests)."""
    w = getattr(config, "dense_reward_weight", 0.05)
    gamma = getattr(config, "gamma", 0.99)
    engage_bonus = w * 2.0
    n_attack = getattr(config, "n_attack_per_type", [2, 2, 2])

    groups = _by_robot(transitions)
    for _, indices in groups.items():
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]
            shaped = (gamma * _phi_paint_coverage_micro(curr, w)
                      - _phi_paint_coverage_micro(prev, w))
            transitions[indices[j]].reward = transitions[indices[j]].reward + shaped

    for t in transitions:
        ut = t.unit_type
        if 0 <= ut < len(n_attack) and n_attack[ut] == 2 and t.attack_action == 1:
            t.reward = t.reward + engage_bonus
    _apply_exploration_pressure(transitions, config)


@register("soldier_paint_micro")
def reward_soldier_paint_micro(transitions: List[Transition], game_meta: dict,
                                config) -> None:
    """Single-soldier micro curriculum: paint coverage + refill + ruins/mark/SRP + penalties.

    Uses obs paint_ratio [0], vision fractions [6–9], cur ally tile [42], ally tower
    dist [24], ruin dist [36], marks [44–45], SRP center dist [54].
    Engage bonus only when not standing on ally paint; ally-tile + engage is heavily
    penalized (useless repaint / paint dump on already-owned tile).
    Also penalizes opposite-direction consecutive moves (corner ping-pong; severe on ally).
    Extra engage bonus on neutral underfoot ([42][43] both low). Exploration/novelty via
    _apply_exploration_pressure (scaled). Refill: Phi tower proximity; delta paint spikes;
    larger refill_click near towers; penalty for engage while low reserve and not adjacent
    to a refill tower (obs[52]).     Penalize moving (no engage) with high paint when local vision has little neutral+enemy
    to explain the trip. Ruin+enemy paint overlap pulls potential down (weaker than before).
    Direct bonuses: progress toward nearest ruin and toward tower when paint is subcritical.
    Wasteful-engage penalty skipped when hugging a ruin (pattern work while moderately dry).
    """
    w = getattr(config, "dense_reward_weight", 0.05)
    gamma = getattr(config, "gamma", 0.99)
    engage_bonus_hi = w * 2.5
    engage_bonus_lo = w * 1.25
    # Penalize burning turns while low on paint and not on ally paint.
    idle_unsafe_penalty = w * 2.0
    idle_paint_thresh = 0.30
    paint_thresh = 0.45
    # Engaging while on ally-painted tile → scripted attack repaints own turf (wastes paint).
    ally_overpaint_penalty = w * 14.0
    # N/S or E/W ping-pong between two tiles (corner stall); stronger if still on ally paint.
    oscillation_penalty = w * 14.0
    # Extra click when engaging next to an ally tower with low paint (refill path).
    refill_click_bonus = w * 4.0
    # Engage while paint reserve is low and not next to a refill-capable tower (obs[52]):
    # discourages painting/combat instead of moving toward a tower first.
    low_reserve_eng_thresh = 0.40  # 80/200 soldier — ~BUILD pause band
    low_paint_wasteful_engage = w * 4.2
    ruin_hug_for_pattern = 0.11  # obs[36] dist/60 — inside this, allow low-paint engage
    # Engage while standing on neutral (empty / unpainted) ground — conversion bonus.
    neutral_engage_bonus = w * 3.2
    # Moving while stocked but not engaging — wasted coverage turns (gate when no frontier ahead).
    high_paint_wander_penalty = w * 3.8
    paint_hi_wander = 0.48
    frontier_gate = 0.14
    n_attack = getattr(config, "n_attack_per_type", [2, 2, 2])

    groups = _by_robot(transitions)
    for _, indices in groups.items():
        if transitions[indices[0]].unit_type != 0:
            continue
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]
            shaped = (gamma * _phi_soldier_paint_micro(curr, w)
                      - _phi_soldier_paint_micro(prev, w))
            transitions[indices[j]].reward = transitions[indices[j]].reward + shaped
            if _soldier_opposite_moves(prev.move_action, curr.move_action):
                ping = oscillation_penalty
                if curr.obs[42] >= 0.5:
                    ping = ping * 3.2
                if prev.obs[42] >= 0.5 and curr.obs[42] >= 0.5:
                    ping = ping * 1.45
                transitions[indices[j]].reward = transitions[indices[j]].reward - ping
            delta_p = curr.obs[0] - prev.obs[0]
            if delta_p > 0.012:
                scale = delta_p * 45.0
                if scale > 2.5:
                    scale = 2.5
                spike = w * 6.5 * scale
                # Bigger credit for refill spikes when already in the low-paint band.
                if prev.obs[0] < 0.35:
                    spike = spike * 1.45
                transitions[indices[j]].reward = transitions[indices[j]].reward + spike
            # Direct shaping: movement that closes distance to a ruin (found in obs [36]).
            delta_ruin = prev.obs[36] - curr.obs[36]
            if delta_ruin > 0.006:
                rw = w * 5.5 * delta_ruin * 25.0
                if rw > w * 8.5:
                    rw = w * 8.5
                transitions[indices[j]].reward = transitions[indices[j]].reward + rw
            # Closing on ally tower when inventory is not healthy (encourages refill runs).
            delta_tower = prev.obs[24] - curr.obs[24]
            if delta_tower > 0.006 and prev.obs[0] < 0.46:
                rwt = w * 4.8 * delta_tower * 22.0
                if rwt > w * 7.5:
                    rwt = w * 7.5
                transitions[indices[j]].reward = transitions[indices[j]].reward + rwt

    for t in transitions:
        if t.unit_type != 0:
            continue
        if len(n_attack) > 0 and n_attack[0] == 2 and t.attack_action == 1:
            neutral_under = t.obs[42] < 0.5 and t.obs[43] < 0.5
            if t.obs[42] >= 0.5:
                t.reward = t.reward - ally_overpaint_penalty
            else:
                if neutral_under:
                    t.reward = t.reward + neutral_engage_bonus
                if t.obs[0] >= paint_thresh:
                    t.reward = t.reward + engage_bonus_hi
                else:
                    t.reward = t.reward + engage_bonus_lo
            paint_r = t.obs[0]
            tow_near = t.obs[24]
            adj_refill_tower = t.obs[52] >= 0.5
            if tow_near <= 0.06 and paint_r <= paint_thresh:
                urgency = _clamp01((paint_thresh - paint_r) / paint_thresh)
                t.reward = (
                    t.reward + refill_click_bonus * (1.0 + 1.75 * urgency))
            elif (
                paint_r <= low_reserve_eng_thresh
                and not adj_refill_tower
                and t.obs[36] > ruin_hug_for_pattern
            ):
                u = _clamp01(
                    (low_reserve_eng_thresh - paint_r) / low_reserve_eng_thresh
                )
                t.reward = t.reward - low_paint_wasteful_engage * (
                    0.35 + 0.65 * u
                )
            # Extra signal for painting / pattern work next to a ruin (tower pipeline).
            if t.obs[36] < 0.115:
                t.reward = t.reward + w * 3.85
        if (
            t.obs[0] <= idle_paint_thresh
            and t.obs[42] < 0.5
            and t.move_action == 0
            and t.attack_action == 0
        ):
            t.reward = t.reward - idle_unsafe_penalty
        frontier_vis = t.obs[7] + t.obs[8]
        if (
            t.obs[0] >= paint_hi_wander
            and t.obs[51] < 0.5
            and t.attack_action == 0
            and t.move_action != 0
            and frontier_vis < frontier_gate
        ):
            scale = (t.obs[0] - paint_hi_wander) / (1.0 - paint_hi_wander)
            if scale > 1.0:
                scale = 1.0
            if scale < 0.0:
                scale = 0.0
            t.reward = t.reward - high_paint_wander_penalty * scale
    _apply_exploration_pressure(transitions, config, exploration_scale=1.22)


@register("splasher_paint_micro")
def reward_splasher_paint_micro(transitions: List[Transition], game_meta: dict,
                                config) -> None:
    """Single-splasher micro curriculum: net paint coverage + economy + unsafe-idle penalty.

    Engage bonus mirrors soldier_paint_micro: higher when well-stocked (paint attacks),
    lower tier when paint is down (still rewards refill via scripted_engage).
    Refill stack scales up as paint_ratio falls so starving near tower is strongly rewarded.

    AoE waste: vision fractions before/after an engage approximate splash benefit — converting
    enemy+neutral tiles is good; ally-heavy views with almost no measured conversion are
    penalized (not per-tile AoE; same-window coarse proxy + movement blur).
    """
    w = getattr(config, "dense_reward_weight", 0.05)
    gamma = getattr(config, "gamma", 0.99)
    engage_bonus_hi = w * 1.8
    engage_bonus_lo = w * 0.8
    refill_bonus_low = w * 2.8
    repaint_penalty = w * 2.4
    paint_thresh = 0.45
    idle_unsafe_penalty = w * 2.5
    idle_paint_thresh = 0.35
    n_attack = getattr(config, "n_attack_per_type", [2, 2, 2])

    groups = _by_robot(transitions)
    for _, indices in groups.items():
        if transitions[indices[0]].unit_type != 2:
            continue
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]
            shaped = (gamma * _phi_splasher_paint_micro(curr, w)
                      - _phi_splasher_paint_micro(prev, w))
            transitions[indices[j]].reward = transitions[indices[j]].reward + shaped
            # Direct signal when paint goes up (almost always refill); complements engage shaping.
            delta_p = curr.obs[0] - prev.obs[0]
            if delta_p > 0.012:
                scale = delta_p * 45.0
                if scale > 2.5:
                    scale = 2.5
                transitions[indices[j]].reward = transitions[indices[j]].reward + w * 8.0 * scale
            # Pattern waste: marginal enemy+neutral cleared in vision vs ally-heavy prior view.
            if curr.attack_action == 1:
                refillish = curr.obs[24] <= 0.07 and curr.obs[0] <= 0.38
                if not refillish:
                    de = prev.obs[7] - curr.obs[7]
                    if de < 0.0:
                        de = 0.0
                    dn = prev.obs[8] - curr.obs[8]
                    if dn < 0.0:
                        dn = 0.0
                    useful = de + dn * 0.9
                    pre_nonally = prev.obs[7] + prev.obs[8]
                    ally_bias = prev.obs[6]
                    if ally_bias >= 0.50 and pre_nonally <= 0.38 and useful < 0.035:
                        inefficiency = (0.035 - useful) / 0.035
                        waste_w = (
                            w * 2.5 * inefficiency * (ally_bias - 0.45) * (0.43 - pre_nonally)
                        )
                        if waste_w > 0.0:
                            transitions[indices[j]].reward = (
                                transitions[indices[j]].reward - waste_w
                            )

    for t in transitions:
        if t.unit_type != 2:
            continue
        if len(n_attack) > 2 and n_attack[2] == 2 and t.attack_action == 1:
            paint_r = t.obs[0]
            if paint_r >= paint_thresh:
                t.reward = t.reward + engage_bonus_hi
            else:
                t.reward = t.reward + engage_bonus_lo
            # Refill: extra reward near ally tower; scales up as paint drops (like soldier
            # micro emphasizing sustain — emptier => stronger refill click incentive).
            tow_near = t.obs[24]
            if tow_near <= 0.06 and paint_r <= paint_thresh:
                urgency = _clamp01((paint_thresh - paint_r) / paint_thresh)
                t.reward = t.reward + refill_bonus_low * (1.0 + 1.75 * urgency)
            # Penalize likely overpainting: engage while local area is mostly ally paint.
            if t.obs[6] >= 0.70 and (t.obs[7] + t.obs[8]) <= 0.25:
                t.reward = t.reward - repaint_penalty
        if (
            t.obs[0] <= idle_paint_thresh
            and t.obs[42] < 0.5
            and t.move_action == 0
            and t.attack_action == 0
        ):
            t.reward = t.reward - idle_unsafe_penalty
    _apply_exploration_pressure(transitions, config)


def _apply_mopper_clear_micro_shaping(transitions: List[Transition], config,
                                      support_aggro: bool) -> None:
    """Per-step mopper dense terms shared by mopper_clear_micro and support_micro."""
    w = getattr(config, "dense_reward_weight", 0.05)
    gamma = getattr(config, "gamma", 0.99)
    engage_bonus_hi = w * (3.9 if support_aggro else 2.2)
    engage_bonus_lo = w * (1.85 if support_aggro else 1.0)
    refill_bonus_low = w * 2.5
    paint_thresh = 0.35
    idle_unsafe_penalty = w * 2.2
    idle_paint_thresh = 0.28
    n_attack = getattr(config, "n_attack_per_type", [2, 2, 2])

    groups = _by_robot(transitions)
    for _, indices in groups.items():
        if transitions[indices[0]].unit_type != 1:
            continue
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]
            shaped = (
                gamma * _phi_mopper_clear_micro(curr, w, support_aggro)
                - _phi_mopper_clear_micro(prev, w, support_aggro)
            )
            transitions[indices[j]].reward = transitions[indices[j]].reward + shaped

    for t in transitions:
        if t.unit_type != 1:
            continue
        if len(n_attack) > 1 and n_attack[1] == 2 and t.attack_action == 1:
            if t.obs[0] >= paint_thresh:
                t.reward = t.reward + engage_bonus_hi
            else:
                t.reward = t.reward + engage_bonus_lo
            if support_aggro and t.obs[43] > 0.5:
                t.reward = t.reward + w * 4.6
            if t.obs[0] <= 0.28 and t.obs[24] <= 0.03:
                t.reward = t.reward + refill_bonus_low
        if (
            t.obs[0] <= idle_paint_thresh
            and t.obs[42] < 0.5
            and t.move_action == 0
            and t.attack_action == 0
        ):
            t.reward = t.reward - idle_unsafe_penalty
        t.reward = t.reward - _mopper_passive_near_threat_penalty(t, w)


@register("mopper_clear_micro")
def reward_mopper_clear_micro(transitions: List[Transition], game_meta: dict,
                              config) -> None:
    """Single-mopper micro: clear enemy paint (center patches) + approach nearest blob."""
    _apply_mopper_clear_micro_shaping(transitions, config, support_aggro=False)
    _apply_exploration_pressure(transitions, config)


def reward_mopper_vs_soldier_micro(transitions: List[Transition], game_meta: dict,
                                   config) -> None:
    """RL mopper (P1) vs one heuristic soldier (P2); same dense shaping as mopper_clear_micro."""
    reward_mopper_clear_micro(transitions, game_meta, config)


def reward_mopper_soldier_support_micro(transitions: List[Transition], game_meta: dict,
                                        config) -> None:
    """P1 mopper + ally RL soldier vs P2 one port soldier.

    Uses an **aggressive** mopper potential (``support_aggro=True``): stronger chase of
    enemy paint / robots and a penalty for sitting on ally turf when almost no enemy paint
    is visible — reduces spawn camping vs plain ``mopper_clear_micro``.

    Extra bonuses use observation deltas (105-dim obs shared by all units; ally [80-104]):

    **Steal proxy** — mopper ``attack_action==1`` on the prior step, nearest enemy robot
    close (``obs[30]`` dist proxy low), and paint ratio rises by ~5/100 next step (engine
    steals 10 / adds 5 to mopper stash). Large jumps are skipped so tower refills are not
    mistaken for steals.

    **Share proxy** — stash drops while ``attack_action==0``, adjacent ally ``obs[46]``, and
    the mopper still had surplus stash (pairs with scripted ``transfer_paint`` to soldiers
    in ``rl_bot/bot.py``).

    **Ruin pre-build** — extra ``Phi`` when ruin is near ([36]), nearest enemy tower is
    absent/far ([27]→1), and enemy paint is contested (vision / tile / local 5×5 ruin
    neighbors). **Tower danger** — subtract ``Phi`` when close to an enemy tower ([27]→0),
    HP is low ([1]), and enemy towers are visible ([19–21]), weighted heavier if defense
    towers ([21]) appear to be shooting.

    **Neutral wasteland** — ``Phi`` penalizes mostly-neutral vision with almost no ally/enemy
    paint; ``clear_field`` rewards **seeing** enemy tiles (not hiding). **Trajectory**: in
    wasteland + blind to nearest enemy paint tile ([33]), ping-pong opposite moves are
    penalized and repeating the same move direction is rewarded; **delta [7]** bonuses when
    enemy-painted fraction in vision drops (actual clearance signal).

    **Straight-line hunt** — **bearing / close_threat** are scaled **down** when enemy vision
    fraction [7] is high so clearing/staying on contested turf beats “go explore elsewhere”.
    **Removal-first**: ``clear_de_w``, engage-on-enemy-tile bonus, ``contest_stay`` Φ, and
    boosted engage weights outweigh march/novelty. **Center march** Φ is suppressed once a
    contest is visible (enemy tiles or close enemy-paint sensor [33]).
    """
    _apply_mopper_clear_micro_shaping(transitions, config, support_aggro=True)
    _apply_exploration_pressure(transitions, config)

    w = getattr(config, "dense_reward_weight", 0.05)
    gamma = getattr(config, "gamma", 0.99)
    steal_w = w * 1.1
    share_w = w * 0.95

    groups = _by_robot(transitions)
    for _, indices in groups.items():
        if transitions[indices[0]].unit_type != 1:
            continue
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]
            shaped_b = (gamma * _phi_mopper_support_bonus(curr, w)
                        - _phi_mopper_support_bonus(prev, w))
            transitions[indices[j]].reward += shaped_b

            dp = curr.obs[0] - prev.obs[0]
            if (
                prev.attack_action == 1
                and 0.035 <= dp <= 0.09
                and prev.obs[30] < 0.22
            ):
                transitions[indices[j - 1]].reward += steal_w
            if (
                prev.attack_action == 0
                and dp <= -0.025
                and prev.obs[46] >= 0.125
                and prev.obs[0] > 0.42
            ):
                transitions[indices[j - 1]].reward += share_w

    # Exploration bearings kept **below** clearing rewards; suppressed further while contest
    # paint is visible ([7]) so the bot finishes the job instead of marching away.
    zigzag_w = w * 4.0
    turn_wobble_w = w * 3.35
    march_w = w * 0.52
    stride_w = w * 0.42
    clear_de_w = w * 13.5
    bearing_w = w * 2.85
    close_threat_w = w * 3.55
    blind_idle_w = w * 2.35

    groups2 = _by_robot(transitions)
    for _, indices in groups2.items():
        if transitions[indices[0]].unit_type != 1:
            continue
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]
            g_prev = _neutral_wasteland_gate(prev)
            blind_long = prev.obs[33] >= 0.93

            de_paint = prev.obs[7] - curr.obs[7]
            if de_paint > 0.003:
                transitions[indices[j]].reward += clear_de_w * de_paint * 118.0

            # Reward moving *toward* threats only when not already in dense enemy paint —
            # ``bearing_scale`` shrinks so clearing / staying on enemy turf dominates.
            bd = _bearing_dot_to_threat(curr.obs, curr.move_action)
            if bd > 0.008:
                gate_b = 1.0
                if min(curr.obs[30], curr.obs[33]) > 0.94:
                    gate_b = 0.35
                stay_focus = _clamp01(curr.obs[7] * 5.5)
                bearing_scale = 1.0 - 0.78 * stay_focus
                transitions[indices[j]].reward += bearing_w * bd * gate_b * bearing_scale

            prev_threat = min(prev.obs[30], prev.obs[33])
            curr_threat = min(curr.obs[30], curr.obs[33])
            closer = prev_threat - curr_threat
            if closer > 0.004:
                stay_focus_c = _clamp01(curr.obs[7] * 5.5)
                closer_scale = 1.0 - 0.72 * stay_focus_c
                transitions[indices[j]].reward += (
                    close_threat_w * closer * 95.0 * closer_scale
                )

            # Neutral wasteland + no paint ping yet: **any** heading flip is bad — commit.
            if g_prev > 0.22 and blind_long:
                if _soldier_opposite_moves(prev.move_action, curr.move_action):
                    transitions[indices[j]].reward -= zigzag_w * g_prev
                elif (
                    prev.move_action > 0
                    and curr.move_action > 0
                    and prev.move_action != curr.move_action
                ):
                    transitions[indices[j]].reward -= turn_wobble_w * g_prev
                if prev.move_action != 0 and curr.move_action == prev.move_action:
                    transitions[indices[j]].reward += march_w * g_prev
                if (
                    j >= 2
                    and blind_long
                    and transitions[indices[j - 2]].move_action == prev.move_action
                    and curr.move_action == prev.move_action
                    and curr.move_action != 0
                ):
                    transitions[indices[j]].reward += stride_w * g_prev
                if curr.move_action == 0:
                    transitions[indices[j]].reward -= blind_idle_w * g_prev

    # Novelty — weaker than paint-removal / contest shaping.
    _apply_exploration_pressure(
        transitions, config, exploration_scale=0.88, unit_type_filter=1)


class _DenseWeightOverride:
    """Forward all config attrs except dense_reward_weight (anti-army scaling)."""

    __slots__ = ("_cfg", "dense_reward_weight")

    def __init__(self, cfg: Any, dense_reward_weight: float):
        self._cfg = cfg
        self.dense_reward_weight = dense_reward_weight

    def __getattr__(self, name: str):
        return getattr(self._cfg, name)


def reward_mopper_clear_anti_army(transitions: List[Transition], game_meta: dict,
                                  config) -> None:
    """Solo mopper vs opponent soldier stream: micro shaping + survival + anti-soldier engage."""
    w0 = getattr(config, "dense_reward_weight", 0.05)
    gamma = getattr(config, "gamma", 0.99)
    # Harsh MDP: amplify micro potential + per-step bonuses (still potential-safe extras below).
    reward_mopper_clear_micro(
        transitions, game_meta, _DenseWeightOverride(config, w0 * 1.65))

    w_ex = w0 * 0.85
    groups = _by_robot(transitions)
    for _, indices in groups.items():
        if transitions[indices[0]].unit_type != 1:
            continue
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]
            # Potential: keep HP and survive deeper into the round (discourages yolo).
            phi_prev = w_ex * (0.5 * prev.obs[1] + 0.4 * prev.obs[2])
            phi_curr = w_ex * (0.5 * curr.obs[1] + 0.4 * curr.obs[2])
            curr_t = transitions[indices[j]]
            curr_t.reward = curr_t.reward + (gamma * phi_curr - phi_prev)

    eng_s = w0 * 0.5
    for t in transitions:
        if t.unit_type != 1:
            continue
        # Direct bonus: engaging while nearest visible enemy is a soldier (obs[48]).
        if t.attack_action == 1 and t.obs[48] > 0.5:
            t.reward = t.reward + eng_s


@register("sparse")
def reward_sparse(transitions: List[Transition], game_meta: dict, config) -> None:
    """Pure sparse reward: +1 win, -1 loss.  Zero intermediate signal.

    Baseline — no human priors, hardest to train on.
    finalize_game() already set +1/-1 on the last transition per robot.
    """
    pass


def reward_territory(transitions: List[Transition], game_meta: dict, config) -> None:
    """Strategy 1 — exploratory / territory capturing.

    Potential-based shaping using Phi_territory per robot per step, plus a
    direct bonus every time a robot executes attack(CENTER) — the painting
    action.  The direct bonus bypasses the one-step obs delay and gives an
    immediate signal that painting is good regardless of local tile density.

    Phi(s) components (all weighted per unit type from specs):
      - territory advantage   (ally_frac - enemy_frac)
      - paint conservation    (paint_ratio, splasher-weighted)
      - survival              (hp_ratio, mopper-weighted 3x)
      - neutral area presence (neutral_frac — being in unexplored zones)

    """
    w = getattr(config, "dense_reward_weight", 0.05)
    gamma = getattr(config, "gamma", 0.99)

    groups = _by_robot(transitions)

    for _, indices in groups.items():
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]
            shaped = gamma * _phi_territory(curr, w) - _phi_territory(prev, w)
            shaped = shaped + _behavioral_bonus(curr, w)
            transitions[indices[j]].reward = transitions[indices[j]].reward + shaped
    _apply_exploration_pressure(transitions, config)


def reward_stigmergic_build(transitions: List[Transition],
                             game_meta: dict, config) -> None:
    """Strategy 2 — stigmergic / tower building.

    Potential-based shaping using Phi_stigmergic per robot per step.
    Rewards soldiers approaching ruins, all units benefiting from tower
    presence, moppers clearing enemy paint near ruins, and paint conservation
    for soldiers who need 80+ paint to commit to a build.

    Tower building itself is scripted outside RL (see rl_bot/bot.py) so this
    reward shapes the conditions that make building happen, not the build act.
    """
    w = getattr(config, "dense_reward_weight", 0.05)
    gamma = getattr(config, "gamma", 0.99)

    groups = _by_robot(transitions)

    for _, indices in groups.items():
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]
            shaped = gamma * _phi_stigmergic(curr, w) - _phi_stigmergic(prev, w)
            shaped = shaped + _behavioral_bonus(curr, w)
            transitions[indices[j]].reward = transitions[indices[j]].reward + shaped
    _apply_exploration_pressure(transitions, config)


def reward_combat(transitions: List[Transition], game_meta: dict, config) -> None:
    """Strategy 3 — combat / attack heavy.

    Potential-based shaping using Phi_combat per robot per step.
    Rewards soldiers approaching enemy towers (50 dmg/attack), moppers
    near enemy robots for mop swing (up to 6 robots, 5 paint drain each),
    splashers overwriting enemy paint, and mopper survival (50 HP, critical).
    """
    w = getattr(config, "dense_reward_weight", 0.05)
    gamma = getattr(config, "gamma", 0.99)

    groups = _by_robot(transitions)

    for _, indices in groups.items():
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]
            shaped = gamma * _phi_combat(curr, w) - _phi_combat(prev, w)
            shaped = shaped + _behavioral_bonus(curr, w)
            transitions[indices[j]].reward = transitions[indices[j]].reward + shaped
    _apply_exploration_pressure(transitions, config)


def reward_combined(transitions: List[Transition], game_meta: dict, config) -> None:
    """Strategy 4 — combined full spectrum, potential-based with phase weighting.

    Blends all three strategies with time-varying weights:
      early game (rounds 0-800):   territory — paint to survive, expand
      mid game   (rounds 400-1600): stigmergic — build tower infrastructure
      late game  (rounds 1000-2000): combat — deny, attack, close out

    Phase weights:
      early_w = max(0, 1 - round_frac * 2.5)    full at round 0, zero by round 800
      mid_w   = round_frac * (1 - round_frac)    bell curve peaking at round 1000
      late_w  = max(0, round_frac - 0.5) * 2    zero until round 1000, full at 2000

    Moppers: direct penalty when action-ready and near enemy/paint but not engaging
    (``_mopper_passive_near_threat_penalty``).

    """
    w = getattr(config, "dense_reward_weight", 0.05)
    gamma = getattr(config, "gamma", 0.99)

    groups = _by_robot(transitions)

    for _, indices in groups.items():
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]

            rf = curr.obs[2]  # round_frac in [0, 1]

            # Phase weights — clamp to [0, 1]
            early_w = max(0.0, 1.0 - rf * 2.5)
            mid_w   = rf * (1.0 - rf)
            late_w  = max(0.0, (rf - 0.5) * 2.0)

            phi_prev = (early_w * _phi_territory(prev, w)
                        + mid_w  * _phi_stigmergic(prev, w)
                        + late_w * _phi_combat(prev, w))
            phi_curr = (early_w * _phi_territory(curr, w)
                        + mid_w  * _phi_stigmergic(curr, w)
                        + late_w * _phi_combat(curr, w))

            shaped = gamma * phi_curr - phi_prev
            shaped = shaped + _behavioral_bonus(curr, w)
            if curr.unit_type == 1:
                shaped = shaped - _mopper_passive_near_threat_penalty(curr, w)
            transitions[indices[j]].reward = transitions[indices[j]].reward + shaped
    _apply_exploration_pressure(transitions, config)


@register("combined_marl_curriculum")
def reward_combined_marl_curriculum(transitions: List[Transition], game_meta: dict,
                                    config) -> None:
    """MARL blend: old combined strategy + unit micro priors.

    Why:
      - Keep the proven full-game shaping from `combined`
      - Preserve behaviors learned in 1v1 micro pretraining (soldier/mopper/splasher)
        as an early-game prior, then decay this prior so team-level objectives dominate.

    Formula (potential-based):
      Phi = (1-mix) * Phi_combined + mix * Phi_unit_micro
      mix = max(0, 1 - 2*round_frac)   # 1.0 at round 0, 0.0 by ~round 1000

    Moppers: extra direct penalty when action-ready and near enemy/paint but ``attack`` off
    (see ``_mopper_passive_near_threat_penalty``), same as ``combined``.
    """
    w = getattr(config, "dense_reward_weight", 0.05)
    gamma = getattr(config, "gamma", 0.99)

    groups = _by_robot(transitions)

    for _, indices in groups.items():
        for j in range(1, len(indices)):
            prev = transitions[indices[j - 1]]
            curr = transitions[indices[j]]

            rf = curr.obs[2]  # round_frac in [0, 1]
            early_w = max(0.0, 1.0 - rf * 2.5)
            mid_w = rf * (1.0 - rf)
            late_w = max(0.0, (rf - 0.5) * 2.0)

            # Original combined potential
            phi_comb_prev = (early_w * _phi_territory(prev, w)
                             + mid_w * _phi_stigmergic(prev, w)
                             + late_w * _phi_combat(prev, w))
            phi_comb_curr = (early_w * _phi_territory(curr, w)
                             + mid_w * _phi_stigmergic(curr, w)
                             + late_w * _phi_combat(curr, w))

            # Unit-specific micro potential (from pretraining objectives)
            if curr.unit_type == 0:
                phi_micro_prev = _phi_soldier_paint_micro(prev, w)
                phi_micro_curr = _phi_soldier_paint_micro(curr, w)
            elif curr.unit_type == 1:
                phi_micro_prev = _phi_mopper_clear_micro(prev, w)
                phi_micro_curr = _phi_mopper_clear_micro(curr, w)
            else:
                phi_micro_prev = _phi_splasher_paint_micro(prev, w)
                phi_micro_curr = _phi_splasher_paint_micro(curr, w)

            # Fade out micro priors as game progresses.
            mix = _clamp01(1.0 - 2.0 * rf)

            phi_prev = (1.0 - mix) * phi_comb_prev + mix * phi_micro_prev
            phi_curr = (1.0 - mix) * phi_comb_curr + mix * phi_micro_curr

            shaped = gamma * phi_curr - phi_prev
            shaped = shaped + _behavioral_bonus(curr, w)
            if curr.unit_type == 1:
                shaped = shaped - _mopper_passive_near_threat_penalty(curr, w)
            transitions[indices[j]].reward = transitions[indices[j]].reward + shaped
    _apply_exploration_pressure(transitions, config)
