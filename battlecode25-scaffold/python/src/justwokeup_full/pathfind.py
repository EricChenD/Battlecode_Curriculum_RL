"""
Pathfinding with tile-scored greedy navigation.

The post-mortem describes a two-mode system:
  - Default: pick the adjacent move that maximizes tile score.
  - Wall-follow fallback: when the scored-greedy path is stuck, follow the
    obstacle edge ignoring scores (except: tiles in range of an enemy tower
    are treated as walls always).

For this port we use the first mode with generous rotation fallbacks; we
don't implement a full bug0/bug2 state machine (the scaffolds we run on are
small enough that a few greedy rotations get through most obstacles). The
tile_score function is the faithful piece: paint preference + adjacent-ally
penalty + heavy enemy-tower-range penalty.
"""
from battlecode25.stubs import *


# Tile-score weights. Chosen so that enemy-tower-range dominates any other
# preference — we would always rather take three extra steps than eat a
# 40-damage attack.
SCORE_ALLY_PAINT = 4
SCORE_EMPTY = 0
SCORE_ENEMY_PAINT = -5         # -2 paint/turn penalty for standing on this
SCORE_ADJACENT_ALLY = -1       # +1 paint/turn adjacency penalty per ally
SCORE_ENEMY_TOWER_RANGE = -200
ENEMY_TOWER_RANGE_SQ = 16      # conservative: defense towers have action_radius_squared 16

ALL_DIRECTIONS = [
    Direction.NORTH,
    Direction.NORTHEAST,
    Direction.EAST,
    Direction.SOUTHEAST,
    Direction.SOUTH,
    Direction.SOUTHWEST,
    Direction.WEST,
    Direction.NORTHWEST,
]


def tile_score(loc, map_data):
    """Higher = better. Negative means actively bad (enemy paint / tower range)."""
    score = 0

    # Paint color under the tile.
    if can_sense_location(loc):
        info = sense_map_info(loc)
        if info is not None:
            paint = info.get_paint()
            if paint.is_ally():
                score = score + SCORE_ALLY_PAINT
            elif paint.is_enemy():
                score = score + SCORE_ENEMY_PAINT

    # Adjacent allies (other than self) cost paint per turn.
    for robot in sense_nearby_robots(radius_squared=2, team=get_team()):
        rloc = robot.get_location()
        if rloc.x == loc.x and rloc.y == loc.y:
            continue
        score = score + SCORE_ADJACENT_ALLY

    # Heavy penalty if this location is in range of any known enemy tower.
    for (tx, ty) in map_data.enemy_towers:
        dx = loc.x - tx
        dy = loc.y - ty
        if dx * dx + dy * dy <= ENEMY_TOWER_RANGE_SQ:
            score = score + SCORE_ENEMY_TOWER_RANGE
            break

    return score


def toward_rotations(d):
    """Preferred direction, then ±45°, then ±90° — 5 options total."""
    return [
        d,
        d.rotate_left(),
        d.rotate_right(),
        d.rotate_left().rotate_left(),
        d.rotate_right().rotate_right(),
    ]


def step_toward(target_loc, map_data):
    """Take one step toward target_loc, picking the tile with the best score
    among the 5 rotational candidates. Returns True on move, False otherwise."""
    if not is_movement_ready():
        return False
    cur = get_location()
    if cur.x == target_loc.x and cur.y == target_loc.y:
        return False
    desired = cur.direction_to(target_loc)
    if desired is None or desired == Direction.CENTER:
        return False

    best_dir = None
    best_score = -1000000000
    for d in toward_rotations(desired):
        if not can_move(d):
            continue
        new_loc = cur.add(d)
        s = tile_score(new_loc, map_data)
        if s > best_score:
            best_score = s
            best_dir = d

    if best_dir is not None:
        move(best_dir)
        return True

    # Last-resort: any legal neighbor, preferring best score.
    best_dir = None
    best_score = -1000000000
    for d in ALL_DIRECTIONS:
        if not can_move(d):
            continue
        new_loc = cur.add(d)
        s = tile_score(new_loc, map_data)
        if s > best_score:
            best_score = s
            best_dir = d
    if best_dir is not None:
        move(best_dir)
        return True
    return False


def step_away_from(danger_loc, map_data):
    """Move one step increasing our distance from danger_loc — used by
    soldier kiting to leave an enemy tower's range at end of turn."""
    if not is_movement_ready():
        return False
    cur = get_location()
    best_dir = None
    best_score = -1000000000
    cur_dx = cur.x - danger_loc.x
    cur_dy = cur.y - danger_loc.y
    cur_d2 = cur_dx * cur_dx + cur_dy * cur_dy
    for d in ALL_DIRECTIONS:
        if not can_move(d):
            continue
        new_loc = cur.add(d)
        new_dx = new_loc.x - danger_loc.x
        new_dy = new_loc.y - danger_loc.y
        new_d2 = new_dx * new_dx + new_dy * new_dy
        # Must strictly increase distance.
        if new_d2 <= cur_d2:
            continue
        s = tile_score(new_loc, map_data) + new_d2  # farther = better
        if s > best_score:
            best_score = s
            best_dir = d
    if best_dir is not None:
        move(best_dir)
        return True
    return False
