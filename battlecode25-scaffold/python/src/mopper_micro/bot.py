"""
Minimal opponent for single-mopper RL microgames.

Mirrors examplefuncsplayer except towers follow rl_bridge.single_mopper_mode:
paint tower builds one mopper per team then stops. When that flag is false,
spawn behavior matches the stock example bot.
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
        pass
    elif get_type().is_tower_type():
        run_tower()
    else:
        pass


def run_tower():
    messages = read_messages()
    for m in messages:
        log(f"Tower received message: '#{m.get_sender_id()}: {m.get_bytes()}'")

    br = rl_bridge
    if br is None or not br.is_single_mopper_mode():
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
            set_indicator_string("SPLASHER NOT IMPLEMENTED YET")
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
    if br.micro_spawn_already(idx, br.UNIT_MOPPER):
        return
    cur = get_location()
    for d in directions:
        loc = cur.add(d)
        if can_build_robot(UnitType.MOPPER, loc):
            build_robot(UnitType.MOPPER, loc)
            br.micro_mark_spawned(idx, br.UNIT_MOPPER)
            log("spawn one mopper (micro)")
            return


def run_soldier():
    nearby_tiles = sense_nearby_map_infos()

    cur_ruin = None
    for tile in nearby_tiles:
        if tile.has_ruin():
            cur_ruin = tile

    if cur_ruin is not None:
        target_loc = cur_ruin.get_map_location()
        dir0 = get_location().direction_to(target_loc)
        if can_move(dir0):
            move(dir0)

        should_mark = cur_ruin.get_map_location().subtract(dir0)
        if sense_map_info(should_mark).get_mark() == PaintType.EMPTY and can_mark_tower_pattern(UnitType.LEVEL_ONE_PAINT_TOWER, target_loc):
            mark_tower_pattern(UnitType.LEVEL_ONE_PAINT_TOWER, target_loc)
            log("Trying to build a tower at " + str(target_loc))

        for pattern_tile in sense_nearby_map_infos(target_loc, 8):
            if pattern_tile.get_mark() != pattern_tile.get_paint() and pattern_tile.get_mark() != PaintType.EMPTY:
                use_secondary = pattern_tile.get_mark() == PaintType.ALLY_SECONDARY
                if can_attack(pattern_tile.get_map_location()):
                    attack(pattern_tile.get_map_location(), use_secondary)

        if can_complete_tower_pattern(UnitType.LEVEL_ONE_PAINT_TOWER, target_loc):
            complete_tower_pattern(UnitType.LEVEL_ONE_PAINT_TOWER, target_loc)
            set_timeline_marker("Tower built", 0, 255, 0)
            log("Built a tower at " + str(target_loc) + "!")

    dir1 = directions[random.randint(0, len(directions) - 1)]
    next_loc = get_location().add(dir1)
    if can_move(dir1):
        move(dir1)

    current_tile = sense_map_info(get_location())
    if not current_tile.get_paint().is_ally() and can_attack(get_location()):
        attack(get_location())


def run_mopper():
    dir0 = directions[random.randint(0, len(directions) - 1)]
    next_loc = get_location().add(dir0)
    if can_move(dir0):
        move(dir0)
    if can_mop_swing(dir0):
        mop_swing(dir0)
        log("Mop Swing! Booyah!")
    elif can_attack(next_loc):
        attack(next_loc)

    enemy_robots = sense_nearby_robots(team=get_team().opponent())
    if len(enemy_robots) == 0:
        return

    set_indicator_string("There are nearby enemy robots! Scary!")
