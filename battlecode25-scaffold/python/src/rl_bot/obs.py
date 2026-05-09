"""
Observation and action-mask builders for the RL bot.

ALL CODE HERE MUST BE RestrictedPython-SAFE:
  - No identifiers starting with _
  - No min() / max() / sorted() / any() / all() / sum()
  - No generators / yield
  - No augmented assignment on attributes (self.x += 1)
  - Use explicit for-loops for everything

Observation vector: 105 floats (see build_observation docstring for full index reference).
"""
from battlecode25.stubs import *


# Direction lists (used for masks)
MOVE_DIRS = [
    Direction.CENTER,
    Direction.NORTH, Direction.NORTHEAST,
    Direction.EAST, Direction.SOUTHEAST,
    Direction.SOUTH, Direction.SOUTHWEST,
    Direction.WEST, Direction.NORTHWEST,
]

# Max HP per unit type index (soldier=0, mopper=1, splasher=2)
MAX_HP_TABLE = [250, 50, 150]
PAINT_CAP_TABLE = [200, 100, 300]  # soldier=200, mopper=100, splasher=300

# Attack action space: binary engage/no-engage.
# Tile targeting and refill are scripted in bot.py; RL only decides whether to act.
# Index 0 = no-engage, Index 1 = engage (bot picks best target via scripted logic).
N_ATTACK_PER_TYPE = [2, 2, 2]   # soldier=0, mopper=1, splasher=2


def build_observation(unit_idx, max_hp, nearby_tiles, nearby_robots, known_towers=None):
    """Build a 55-float observation vector from current game state.

    Obs index reference:
      [0]    paint_ratio: own paint / paint_cap (0-1)
      [1]    hp_ratio: own HP / max_HP (0-1)
      [2]    round_frac: round / 2000 (0-1)
      [3]    is_soldier (one-hot)
      [4]    is_mopper  (one-hot)
      [5]    is_splasher (one-hot)
      [6]    ally_frac: fraction of visible passable tiles with ally paint
      [7]    enemy_frac: fraction of visible passable tiles with enemy paint
      [8]    neutral_frac: fraction of visible passable tiles unpainted
      [9]    wall_frac: fraction of visible tiles that are walls (impassable)
      [10]   ally_soldier_count / 20
      [11]   ally_mopper_count / 20
      [12]   ally_splasher_count / 20
      [13]   ally_paint_tower_count / 20
      [14]   ally_money_tower_count / 20
      [15]   ally_defense_tower_count / 20
      [16]   enemy_soldier_count / 20
      [17]   enemy_mopper_count / 20
      [18]   enemy_splasher_count / 20
      [19]   enemy_paint_tower_count / 20
      [20]   enemy_money_tower_count / 20
      [21]   enemy_defense_tower_count / 20
      [22]   nearest_ally_tower_dx / 60  (0 if not visible)
      [23]   nearest_ally_tower_dy / 60
      [24]   nearest_ally_tower_dist / 60  (1.0 = not visible sentinel)
      [25]   nearest_enemy_tower_dx / 60
      [26]   nearest_enemy_tower_dy / 60
      [27]   nearest_enemy_tower_dist / 60
      [28]   nearest_enemy_robot_dx / 60
      [29]   nearest_enemy_robot_dy / 60
      [30]   nearest_enemy_robot_dist / 60
      [31]   nearest_enemy_paint_tile_dx / 60
      [32]   nearest_enemy_paint_tile_dy / 60
      [33]   nearest_enemy_paint_tile_dist / 60
      [34]   nearest_ruin_dx / 60
      [35]   nearest_ruin_dy / 60
      [36]   nearest_ruin_dist / 60
      [37]   map_x: cur.x / map_width  (0-1 absolute position)
      [38]   map_y: cur.y / map_height
      [39]   movement_cooldown / 20  (0 = ready, 1 = max penalty)
      [40]   action_cooldown / 100   (0 = ready, 1 = max penalty)
      [41]   team_chips / 10000      (economy signal)
      [42]   cur_tile_is_ally: 1 if standing on ally-painted tile
      [43]   cur_tile_is_enemy: 1 if standing on enemy-painted tile
      [44]   cur_tile_mark_primary: 1 if tile marked ALLY_PRIMARY (build pattern)
      [45]   cur_tile_mark_secondary: 1 if tile marked ALLY_SECONDARY
      [46]   adj_ally_count / 8: ally robots at d²≤2 (grouping signal)
      [47]   nearest_enemy_hp_ratio: HP of closest visible enemy robot (0 if none)
      [48]   nearest_enemy_is_soldier (one-hot of closest enemy type)
      [49]   nearest_enemy_is_mopper
      [50]   nearest_enemy_is_splasher
      [51]   is_out_of_paint: 1 if paint==0 (taking 20 HP/turn, can't act)
      [52]   is_adjacent_to_tower: 1 if d²≤2 from ally tower with paint>0 (can refill NOW)
      [53]   nearest_ally_tower_paint_ratio: tower paint / 1000 (0 if no tower visible)
      [54]   nearest_srp_center_dist / 60: SRP center proximity (1.0 if none visible)

      [55-79]  5×5 local terrain+paint channel, row-major (dy=-2..+2, dx=-2..+2):
               0.00=wall/off-map  0.25=neutral  0.50=ally  0.75=enemy  1.00=ruin
      [80-104] 5×5 local entity channel, same cell order:
               0.00=no robot  0.50=ally robot  1.00=enemy robot

    Parameters
    ----------
    unit_idx     : int        0=soldier, 1=mopper, 2=splasher
    max_hp       : int        max HP for this unit type
    nearby_tiles : list       pre-computed sense_nearby_map_infos()
    nearby_robots: list       pre-computed sense_nearby_robots()
    known_towers : dict|None  (x,y)->cat_code accumulated from sensing+messages;
                              used to extend obs[22-24] beyond sensing radius
    """
    obs = []
    cur = get_location()
    my_team = get_team()
    opp_team = my_team.opponent()
    paint_cap = PAINT_CAP_TABLE[unit_idx]

    # Split pre-computed robots into ally / enemy (avoids two extra sense calls)
    ally_robots = []
    enemy_robots = []
    for r in nearby_robots:
        if r.get_team() == my_team:
            ally_robots.append(r)
        else:
            enemy_robots.append(r)

    # [0] paint ratio
    obs.append(get_paint() / paint_cap if paint_cap > 0 else 0.0)

    # [1] hp ratio
    obs.append(get_health() / max_hp if max_hp > 0 else 0.0)

    # [2] round fraction
    obs.append(get_round_num() / 2000.0)

    # [3-5] unit type one-hot
    for i in range(3):
        if i == unit_idx:
            obs.append(1.0)
        else:
            obs.append(0.0)

    # [6-9] paint fractions in vision
    tiles = nearby_tiles
    total_tiles = len(tiles)
    if total_tiles == 0:
        total_tiles = 1  # avoid division by zero

    ally_count = 0
    enemy_count = 0
    neutral_count = 0
    wall_count = 0

    for tile in tiles:
        if not tile.is_passable():
            wall_count = wall_count + 1
        else:
            p = tile.get_paint()
            if p.is_ally():
                ally_count = ally_count + 1
            elif p.is_enemy():
                enemy_count = enemy_count + 1
            else:
                neutral_count = neutral_count + 1

    obs.append(ally_count / total_tiles)
    obs.append(enemy_count / total_tiles)
    obs.append(neutral_count / total_tiles)
    obs.append(wall_count / total_tiles)

    # [10-21] robot counts: ally (soldier, mopper, splasher, paint_tower, money_tower,
    #                        defense_tower), enemy (same 6 types)
    a_sold = 0
    a_mopp = 0
    a_spla = 0
    a_paint_tow = 0
    a_money_tow = 0
    a_def_tow = 0
    e_sold = 0
    e_mopp = 0
    e_spla = 0
    e_paint_tow = 0
    e_money_tow = 0
    e_def_tow = 0

    for r in ally_robots:
        rt = r.get_type()
        if rt == UnitType.SOLDIER:
            a_sold = a_sold + 1
        elif rt == UnitType.MOPPER:
            a_mopp = a_mopp + 1
        elif rt == UnitType.SPLASHER:
            a_spla = a_spla + 1
        elif rt == UnitType.LEVEL_ONE_PAINT_TOWER or rt == UnitType.LEVEL_TWO_PAINT_TOWER or rt == UnitType.LEVEL_THREE_PAINT_TOWER:
            a_paint_tow = a_paint_tow + 1
        elif rt == UnitType.LEVEL_ONE_MONEY_TOWER or rt == UnitType.LEVEL_TWO_MONEY_TOWER or rt == UnitType.LEVEL_THREE_MONEY_TOWER:
            a_money_tow = a_money_tow + 1
        elif rt == UnitType.LEVEL_ONE_DEFENSE_TOWER or rt == UnitType.LEVEL_TWO_DEFENSE_TOWER or rt == UnitType.LEVEL_THREE_DEFENSE_TOWER:
            a_def_tow = a_def_tow + 1

    for r in enemy_robots:
        rt = r.get_type()
        if rt == UnitType.SOLDIER:
            e_sold = e_sold + 1
        elif rt == UnitType.MOPPER:
            e_mopp = e_mopp + 1
        elif rt == UnitType.SPLASHER:
            e_spla = e_spla + 1
        elif rt == UnitType.LEVEL_ONE_PAINT_TOWER or rt == UnitType.LEVEL_TWO_PAINT_TOWER or rt == UnitType.LEVEL_THREE_PAINT_TOWER:
            e_paint_tow = e_paint_tow + 1
        elif rt == UnitType.LEVEL_ONE_MONEY_TOWER or rt == UnitType.LEVEL_TWO_MONEY_TOWER or rt == UnitType.LEVEL_THREE_MONEY_TOWER:
            e_money_tow = e_money_tow + 1
        elif rt == UnitType.LEVEL_ONE_DEFENSE_TOWER or rt == UnitType.LEVEL_TWO_DEFENSE_TOWER or rt == UnitType.LEVEL_THREE_DEFENSE_TOWER:
            e_def_tow = e_def_tow + 1

    obs.append(a_sold / 20.0)
    obs.append(a_mopp / 20.0)
    obs.append(a_spla / 20.0)
    obs.append(a_paint_tow / 20.0)
    obs.append(a_money_tow / 20.0)
    obs.append(a_def_tow / 20.0)
    obs.append(e_sold / 20.0)
    obs.append(e_mopp / 20.0)
    obs.append(e_spla / 20.0)
    obs.append(e_paint_tow / 20.0)
    obs.append(e_money_tow / 20.0)
    obs.append(e_def_tow / 20.0)

    # [18-32] nearest features: (dx/60, dy/60, dist/60)
    # Each is 3 floats. Default (0, 0, 1) if not found.
    map_w = get_map_width()
    map_h = get_map_height()
    norm_scale = 60.0

    # Nearest ally tower — combines direct sensing with known_towers accumulated
    # from tower broadcasts.  Lets the policy navigate toward a tower it last
    # saw even after it has moved outside sensing radius (~4.5 tiles).
    nearest = find_nearest_by_type(ally_robots, True, cur)
    best_tow_dx = nearest[0]
    best_tow_dy = nearest[1]
    best_tow_dist = nearest[2]
    best_tow_d2 = best_tow_dist * best_tow_dist  # sentinel 60²=3600 when not found
    if known_towers is not None:
        for tkey in known_towers:
            kdx = tkey[0] - cur.x
            kdy = tkey[1] - cur.y
            kd2 = kdx * kdx + kdy * kdy
            if kd2 < best_tow_d2:
                best_tow_d2 = kd2
                best_tow_dx = float(kdx)
                best_tow_dy = float(kdy)
                kdist = 1.0
                if kd2 > 0:
                    kx = float(kd2)
                    kx = (kx + 1.0) / 2.0
                    kx = (kx + kd2 / kx) / 2.0
                    kx = (kx + kd2 / kx) / 2.0
                    kx = (kx + kd2 / kx) / 2.0
                    kdist = kx
                best_tow_dist = kdist
    obs.append(best_tow_dx / norm_scale)
    obs.append(best_tow_dy / norm_scale)
    obs.append(best_tow_dist / norm_scale)

    # Nearest enemy tower
    nearest = find_nearest_by_type(enemy_robots, True, cur)
    obs.append(nearest[0] / norm_scale)
    obs.append(nearest[1] / norm_scale)
    obs.append(nearest[2] / norm_scale)

    # Nearest enemy robot (non-tower)
    nearest = find_nearest_by_type(enemy_robots, False, cur)
    obs.append(nearest[0] / norm_scale)
    obs.append(nearest[1] / norm_scale)
    obs.append(nearest[2] / norm_scale)

    # Nearest enemy paint tile
    ep = find_nearest_enemy_paint(tiles, cur)
    obs.append(ep[0] / norm_scale)
    obs.append(ep[1] / norm_scale)
    obs.append(ep[2] / norm_scale)

    # Nearest ruin
    rn = find_nearest_ruin(tiles, cur)
    obs.append(rn[0] / norm_scale)
    obs.append(rn[1] / norm_scale)
    obs.append(rn[2] / norm_scale)

    # [37-38] map position
    obs.append(cur.x / map_w if map_w > 0 else 0.5)
    obs.append(cur.y / map_h if map_h > 0 else 0.5)

    # [39] movement cooldown fraction
    # Normally 0-10; paint penalty can double it (max ~20 at 0 paint).
    mov_cd = get_movement_cooldown_turns()
    if mov_cd < 0:
        mov_cd = 0
    obs.append(mov_cd / 20.0 if mov_cd < 20.0 else 1.0)

    # [40] action cooldown fraction
    # Splasher adds 50/attack; paint penalty can double (max ~100 at 0 paint).
    act_cd = get_action_cooldown_turns()
    if act_cd < 0:
        act_cd = 0
    obs.append(act_cd / 100.0 if act_cd < 100.0 else 1.0)

    # [41] team chips (money) — normalized by 10000, no hard cap (may exceed 1.0)
    chips = get_money()
    if chips < 0:
        chips = 0
    obs.append(chips / 10000.0)

    # [42-43] current tile paint type
    cur_paint_type = PaintType.EMPTY
    cur_mark_type = PaintType.EMPTY
    for tile in tiles:
        tloc = tile.get_map_location()
        if tloc.x == cur.x and tloc.y == cur.y:
            cur_paint_type = tile.get_paint()
            cur_mark_type = tile.get_mark()

    if cur_paint_type.is_ally():
        obs.append(1.0)
    else:
        obs.append(0.0)
    if cur_paint_type.is_enemy():
        obs.append(1.0)
    else:
        obs.append(0.0)

    # [44-45] current tile mark
    if cur_mark_type == PaintType.ALLY_PRIMARY:
        obs.append(1.0)
    else:
        obs.append(0.0)
    if cur_mark_type == PaintType.ALLY_SECONDARY:
        obs.append(1.0)
    else:
        obs.append(0.0)

    # [46] adjacent ally count (d2<=2) / 8.0
    adj_ally_cnt = 0
    for r in ally_robots:
        rloc = r.get_location()
        adx = rloc.x - cur.x
        ady = rloc.y - cur.y
        if adx * adx + ady * ady <= 2:
            adj_ally_cnt = adj_ally_cnt + 1
    obs.append(adj_ally_cnt / 8.0 if adj_ally_cnt < 8 else 1.0)

    # [47-50] nearest enemy non-tower robot: HP ratio, type one-hot
    near_e_hp = 0.0
    near_e_is_sold = 0.0
    near_e_is_mopp = 0.0
    near_e_is_spla = 0.0
    best_e_d2 = 999999
    for r in enemy_robots:
        if r.get_type().is_tower_type():
            continue
        rloc = r.get_location()
        edx = rloc.x - cur.x
        edy = rloc.y - cur.y
        ed2 = edx * edx + edy * edy
        if ed2 < best_e_d2:
            best_e_d2 = ed2
            ert = r.get_type()
            ehp = r.get_health()
            if ert == UnitType.SOLDIER:
                near_e_hp = ehp / 250.0
                near_e_is_sold = 1.0
                near_e_is_mopp = 0.0
                near_e_is_spla = 0.0
            elif ert == UnitType.MOPPER:
                near_e_hp = ehp / 50.0
                near_e_is_sold = 0.0
                near_e_is_mopp = 1.0
                near_e_is_spla = 0.0
            else:
                near_e_hp = ehp / 150.0
                near_e_is_sold = 0.0
                near_e_is_mopp = 0.0
                near_e_is_spla = 1.0
    if near_e_hp > 1.0:
        near_e_hp = 1.0
    obs.append(near_e_hp)
    obs.append(near_e_is_sold)
    obs.append(near_e_is_mopp)
    obs.append(near_e_is_spla)

    # [51] is_out_of_paint binary flag — 20 HP/turn damage, can't move/act
    if get_paint() <= 0:
        obs.append(1.0)
    else:
        obs.append(0.0)

    # [52] is_adjacent_to_ally_tower: 1.0 if d²<=2 from an ally tower that has paint.
    # Direct refill-readiness signal — tells the policy "you can refill RIGHT NOW."
    # Replaces SRP dist (SRP building not implemented in rl_bot).
    adj_tower = 0.0
    for r in ally_robots:
        if not r.get_type().is_tower_type():
            continue
        rloc = r.get_location()
        dx = rloc.x - cur.x
        dy = rloc.y - cur.y
        if dx * dx + dy * dy <= 2 and r.get_paint_amount() > 0:
            adj_tower = 1.0
            break
    obs.append(adj_tower)

    # [53] nearest ally tower paint ratio (0.0 if no ally tower in vision).
    # Tower max paint = 1000 (spec). Tells robot whether the tower has paint to
    # give, so it can learn to wait/approach when low on paint.
    nearest_tow_paint = 0.0
    best_tow_d2 = 999999
    for r in ally_robots:
        if not r.get_type().is_tower_type():
            continue
        rloc = r.get_location()
        dx = rloc.x - cur.x
        dy = rloc.y - cur.y
        d2 = dx * dx + dy * dy
        if d2 < best_tow_d2:
            best_tow_d2 = d2
            tow_paint = r.get_paint_amount()
            nearest_tow_paint = tow_paint / 1000.0
            if nearest_tow_paint > 1.0:
                nearest_tow_paint = 1.0
    obs.append(nearest_tow_paint)

    # [54] nearest SRP center dist/60 (1.0 sentinel if none visible).
    # Soldiers can eventually learn to complete SRPs for the +3 paint/turn bonus.
    srp_best_d2 = 999999
    for tile in tiles:
        if not tile.is_resource_pattern_center():
            continue
        sloc = tile.get_map_location()
        sdx = sloc.x - cur.x
        sdy = sloc.y - cur.y
        sd2 = sdx * sdx + sdy * sdy
        if sd2 < srp_best_d2:
            srp_best_d2 = sd2
    if srp_best_d2 >= 999999:
        obs.append(1.0)
    else:
        srp_dist = 1.0
        if srp_best_d2 > 0:
            sx = float(srp_best_d2)
            sx = (sx + 1.0) / 2.0
            sx = (sx + srp_best_d2 / sx) / 2.0
            sx = (sx + srp_best_d2 / sx) / 2.0
            sx = (sx + srp_best_d2 / sx) / 2.0
            srp_dist = sx
        obs.append(srp_dist / norm_scale)

    # [55-79]  Local 5×5 terrain+paint channel (row-major, dy=-2..+2, dx=-2..+2).
    # [80-104] Local 5×5 entity channel (same cell order).
    #
    # Terrain values:
    #   0.00 = wall or off-map (impassable / unknown)
    #   0.25 = neutral/empty passable tile
    #   0.50 = ally-painted tile
    #   0.75 = enemy-painted tile
    #   1.00 = ruin tile (build potential)
    #
    # Entity values:
    #   0.00 = no robot on this tile
    #   0.50 = ally robot present
    #   1.00 = enemy robot present
    #
    # All 25 cells of the 5×5 are within sensing radius (max d²=8 << 20),
    # so "unknown" only occurs for tiles off the map edge.

    # Build per-cell lookup dicts — O(sensed_tiles) one pass each
    terrain_map = {}
    for tile in tiles:
        tloc = tile.get_map_location()
        if not tile.is_passable():
            terrain_map[(tloc.x, tloc.y)] = 0.0
        elif tile.has_ruin():
            terrain_map[(tloc.x, tloc.y)] = 1.0
        else:
            p = tile.get_paint()
            if p.is_ally():
                terrain_map[(tloc.x, tloc.y)] = 0.5
            elif p.is_enemy():
                terrain_map[(tloc.x, tloc.y)] = 0.75
            else:
                terrain_map[(tloc.x, tloc.y)] = 0.25

    entity_map = {}
    for r in ally_robots:
        rloc = r.get_location()
        entity_map[(rloc.x, rloc.y)] = 0.5
    for r in enemy_robots:
        rloc = r.get_location()
        entity_map[(rloc.x, rloc.y)] = 1.0

    # Use explicit offset lists — avoids relying on range() in RestrictedPython
    offsets = [-2, -1, 0, 1, 2]

    # Terrain channel first (indices 55-79)
    for gdy in offsets:
        for gdx in offsets:
            key = (cur.x + gdx, cur.y + gdy)
            if key in terrain_map:
                obs.append(terrain_map[key])
            else:
                obs.append(0.0)

    # Entity channel second (indices 80-104)
    for gdy in offsets:
        for gdx in offsets:
            key = (cur.x + gdx, cur.y + gdy)
            if key in entity_map:
                obs.append(entity_map[key])
            else:
                obs.append(0.0)

    return obs


def find_nearest_by_type(robots, want_tower, cur):
    """Find nearest robot that is/isn't a tower. Returns (dx, dy, dist)."""
    best_dx = 0
    best_dy = 0
    best_d2 = 999999

    for r in robots:
        is_tower = r.get_type().is_tower_type()
        if want_tower and not is_tower:
            continue
        if not want_tower and is_tower:
            continue
        loc = r.get_location()
        dx = loc.x - cur.x
        dy = loc.y - cur.y
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_dx = dx
            best_dy = dy

    if best_d2 >= 999999:
        return (0.0, 0.0, 60.0)  # not found sentinel

    dist = 1.0
    # Approximate sqrt without using math.sqrt (which may not be available)
    # Use a few Newton iterations: x_{n+1} = (x_n + d2/x_n) / 2
    if best_d2 > 0:
        x = float(best_d2)
        x = (x + 1.0) / 2.0
        x = (x + best_d2 / x) / 2.0
        x = (x + best_d2 / x) / 2.0
        x = (x + best_d2 / x) / 2.0
        dist = x

    return (float(best_dx), float(best_dy), dist)


def find_nearest_enemy_paint(tiles, cur):
    """Find nearest enemy-painted tile. Returns (dx, dy, dist)."""
    best_dx = 0
    best_dy = 0
    best_d2 = 999999

    for tile in tiles:
        if not tile.get_paint().is_enemy():
            continue
        loc = tile.get_map_location()
        dx = loc.x - cur.x
        dy = loc.y - cur.y
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_dx = dx
            best_dy = dy

    if best_d2 >= 999999:
        return (0.0, 0.0, 60.0)

    dist = 1.0
    if best_d2 > 0:
        x = float(best_d2)
        x = (x + 1.0) / 2.0
        x = (x + best_d2 / x) / 2.0
        x = (x + best_d2 / x) / 2.0
        x = (x + best_d2 / x) / 2.0
        dist = x

    return (float(best_dx), float(best_dy), dist)


def find_nearest_ruin(tiles, cur):
    """Find nearest ruin tile. Returns (dx, dy, dist)."""
    best_dx = 0
    best_dy = 0
    best_d2 = 999999

    for tile in tiles:
        if not tile.has_ruin():
            continue
        loc = tile.get_map_location()
        dx = loc.x - cur.x
        dy = loc.y - cur.y
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_dx = dx
            best_dy = dy

    if best_d2 >= 999999:
        return (0.0, 0.0, 60.0)

    dist = 1.0
    if best_d2 > 0:
        x = float(best_d2)
        x = (x + 1.0) / 2.0
        x = (x + best_d2 / x) / 2.0
        x = (x + best_d2 / x) / 2.0
        x = (x + best_d2 / x) / 2.0
        dist = x

    return (float(best_dx), float(best_dy), dist)


def build_move_mask():
    """Return a list of 9 ints (0 or 1) for each move direction.

    Index 0 = CENTER (stay).
    Indices 1-8 = N, NE, E, SE, S, SW, W, NW.

    CENTER is masked OUT when movement is ready and at least one directional
    move is legal.  This forces the policy to always move when it can, eliminating
    the action-collapse failure mode where the model learns to always stay.
    CENTER is only allowed when movement is on cooldown (forced wait) or the
    robot is completely surrounded (no valid directional move).
    """
    mask = [0, 0, 0, 0, 0, 0, 0, 0, 0]

    if not is_movement_ready():
        mask[0] = 1  # on cooldown — only CENTER is valid
        return mask

    has_alt = 0
    for i in range(1, 9):
        if can_move(MOVE_DIRS[i]):
            mask[i] = 1
            has_alt = 1

    if has_alt == 0:
        mask[0] = 1  # completely surrounded — allow CENTER as fallback

    # CENTER remains 0 when movement is ready and alternatives exist.
    # This forces the policy to always move rather than collapsing to "stay."
    return mask


def build_attack_mask(unit_idx, nearby_tiles, nearby_robots):
    """Return [no_engage, engage] mask (2 ints).

    Index 0 = no-engage.
    Index 1 = engage — scripted logic in bot.py picks the best target.

    Engage is forced only when there is a genuinely useful target in range:
      - An enemy robot within attack radius (all unit types), OR
      - A non-ally-painted tile within attack radius (soldier/mopper: ≥1; splasher: ≥3)

    Splasher threshold ≥3: the AoE covers radius 2 from the TARGET tile, so a
    lone non-ally tile at the edge of range causes the splash to land mostly on
    ally territory.  Requiring ≥3 non-ally tiles in attack range ensures the
    AoE is actually useful rather than repainting friendly tiles.

    Uses pre-computed nearby_tiles / nearby_robots to avoid redundant sensing.
    """
    if not is_action_ready():
        return [1, 0]

    my_team = get_team()

    # Enemy robots in range: always force engage regardless of unit type
    for r in nearby_robots:
        if r.get_team() == my_team:
            continue
        rloc = r.get_location()
        if can_attack(rloc):
            return [0, 1]

    # Non-ally tiles: splasher needs a cluster to make AoE worthwhile
    if unit_idx == 2:  # splasher
        non_ally_in_range = 0
        for tile in nearby_tiles:
            if tile.get_paint().is_ally():
                continue
            tloc = tile.get_map_location()
            if can_attack(tloc):
                non_ally_in_range = non_ally_in_range + 1
        if non_ally_in_range >= 3:
            return [0, 1]
        return [1, 0]

    # Soldier / mopper: engage on any single non-ally tile in range
    for tile in nearby_tiles:
        if tile.get_paint().is_ally():
            continue
        tloc = tile.get_map_location()
        if can_attack(tloc):
            return [0, 1]

    return [1, 0]
