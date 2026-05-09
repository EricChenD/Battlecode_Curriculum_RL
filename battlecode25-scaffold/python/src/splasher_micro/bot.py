"""
Minimal opponent for single-splasher RL microgames.

Paint towers spawn one splasher per team when rl_bridge.single_splasher_mode is true,
then stop (same global bridge flags as rl_bot). Otherwise towers match stock example spawn.
"""
import random

from battlecode25.stubs import *

try:
    import rl_bridge
except BaseException:
    rl_bridge = None

turn_count = 0
directions = [
    Direction.NORTH,
    Direction.NORTHEAST,
    Direction.EAST,
    Direction.SOUTHEAST,
    Direction.SOUTH,
    Direction.SOUTHWEST,
    Direction.WEST,
    Direction.NORTHWEST,
]


def turn():
    global turn_count
    turn_count = turn_count + 1

    if get_type() == UnitType.SOLDIER:
        run_soldier()
    elif get_type() == UnitType.MOPPER:
        run_mopper()
    elif get_type() == UnitType.SPLASHER:
        run_splasher()
    elif get_type().is_tower_type():
        run_tower()
    else:
        pass


def run_tower():
    messages = read_messages()
    for m in messages:
        log(f"Tower received message: '#{m.get_sender_id()}: {m.get_bytes()}'")

    br = rl_bridge
    if br is None or not br.is_single_splasher_mode():
        dir0 = directions[random.randint(0, len(directions) - 1)]
        next_loc = get_location().add(dir0)
        robot_type = random.randint(0, 2)
        if robot_type == 0 and can_build_robot(UnitType.SOLDIER, next_loc):
            build_robot(UnitType.SOLDIER, next_loc)
            log("BUILT A SOLDIER")
        if robot_type == 1 and can_build_robot(UnitType.MOPPER, next_loc):
            build_robot(UnitType.MOPPER, next_loc)
            log("BUILT A MOPPER")
        if robot_type == 2 and can_build_robot(UnitType.SPLASHER, next_loc):
            build_robot(UnitType.SPLASHER, next_loc)
            log("BUILT A SPLASHER")
        return

    ut = get_type()
    is_paint = (
        ut == UnitType.LEVEL_ONE_PAINT_TOWER
        or ut == UnitType.LEVEL_TWO_PAINT_TOWER
        or ut == UnitType.LEVEL_THREE_PAINT_TOWER
    )
    if not is_paint:
        return
    if not is_action_ready():
        return
    idx = br.micro_team_index(get_team())
    if br.micro_spawn_already(idx, br.UNIT_SPLASHER):
        return
    cur = get_location()
    for d in directions:
        loc = cur.add(d)
        if can_build_robot(UnitType.SPLASHER, loc):
            build_robot(UnitType.SPLASHER, loc)
            br.micro_mark_spawned(idx, br.UNIT_SPLASHER)
            log("spawn one splasher (micro)")
            return


def run_soldier():
    dir0 = directions[random.randint(0, len(directions) - 1)]
    if can_move(dir0):
        move(dir0)
    here = sense_map_info(get_location())
    if not here.get_paint().is_ally() and can_attack(get_location()):
        attack(get_location())


def run_mopper():
    dir0 = directions[random.randint(0, len(directions) - 1)]
    next_loc = get_location().add(dir0)
    if can_move(dir0):
        move(dir0)
    if can_mop_swing(dir0):
        mop_swing(dir0)
    elif can_attack(next_loc):
        attack(next_loc)


def run_splasher():
    dir0 = directions[random.randint(0, len(directions) - 1)]
    if can_move(dir0):
        move(dir0)
    cur = get_location()
    if can_attack(cur):
        attack(cur)
