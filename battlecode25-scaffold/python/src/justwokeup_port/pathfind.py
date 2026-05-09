"""
safe_fuzzy_move — Their bot's Sprint-1 pathfinder, which they said worked
fine for simple maps. They later upgraded to bugnav + tile-scoring; we
stick with the simpler version for MVP.

The idea: try the preferred direction toward the target, then rotate left
and right up to two steps, skipping tiles that are on enemy paint (which
incurs a 2 paint/turn penalty) or unreachable.
"""
from battlecode25.stubs import *


def rotations_of(d):
    """Preferred direction, then ±45°, then ±90° — 5 options total."""
    return [
        d,
        d.rotate_left(),
        d.rotate_right(),
        d.rotate_left().rotate_left(),
        d.rotate_right().rotate_right(),
    ]


def safe_fuzzy_move(target_loc, avoid_enemy_paint=True):
    """Move one step vaguely toward target_loc. Returns True on success."""
    if not is_movement_ready():
        return False
    cur = get_location()
    if cur.x == target_loc.x and cur.y == target_loc.y:
        return False
    desired = cur.direction_to(target_loc)
    if desired is None or desired == Direction.CENTER:
        return False
    for d in rotations_of(desired):
        if not can_move(d):
            continue
        if avoid_enemy_paint:
            new_loc = cur.add(d)
            if can_sense_location(new_loc):
                info = sense_map_info(new_loc)
                if info is not None and info.get_paint().is_enemy():
                    continue
        move(d)
        return True
    return False
