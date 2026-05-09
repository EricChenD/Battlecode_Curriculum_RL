"""
Tower heuristic for the RL bot — mirrors justwokeup_full's tower strategy.

Duties each turn (in order):
  1. Attack: prioritise moppers > splashers > soldiers > towers, break ties by HP
  2. Spawn: early cycle S-S-M-M-X, late cycle (round 500+) S-M-M-X-X
     Defense override: if an enemy soldier is in range, spawn Mopper instead
  3. Upgrade: if chips buffer is comfortable AND 3+ allies are nearby

Broadcasts own location every BROADCAST_INTERVAL rounds so mobile units
can navigate back to refill even when the tower is outside sensing range.
No new tower construction — scope is mobile-unit strategy only.

ALL CODE HERE MUST BE RestrictedPython-SAFE.
"""
from battlecode25.stubs import *

import rl_bridge


SPAWN_CYCLE_EARLY = [
    UnitType.SOLDIER,
    UnitType.SOLDIER,
    UnitType.MOPPER,
    UnitType.MOPPER,
    UnitType.SPLASHER,
]
SPAWN_CYCLE_LATE = [
    UnitType.SOLDIER,
    UnitType.MOPPER,
    UnitType.MOPPER,
    UnitType.SPLASHER,
    UnitType.SPLASHER,
]
LATE_GAME_ROUND = 500
UPGRADE_ALLY_THRESHOLD = 3
UPGRADE_CHIP_BUFFER = 2500
SPAWN_CHIP_RESERVE = 1200  # keep chips available for soldier tower-completions (1000 each)
BROADCAST_INTERVAL = 10   # rounds between location broadcasts

ALL_DIRS = [
    Direction.NORTH, Direction.NORTHEAST, Direction.EAST, Direction.SOUTHEAST,
    Direction.SOUTH, Direction.SOUTHWEST, Direction.WEST, Direction.NORTHWEST,
]


def is_any_paint_tower(ut):
    return (
        ut == UnitType.LEVEL_ONE_PAINT_TOWER
        or ut == UnitType.LEVEL_TWO_PAINT_TOWER
        or ut == UnitType.LEVEL_THREE_PAINT_TOWER
    )


class TowerPolicy:
    def __init__(self):
        self.spawn_idx = 0

    def bridge_skips_normal_spawn_cycle(self, br):
        if br is None:
            return False
        return (
            br.is_single_soldier_mode()
            or br.is_single_splasher_mode()
            or br.is_single_mopper_mode()
        )

    def step(self):
        # Single-soldier micro: spawn before attack. Otherwise the tower often spends
        # its one action on attack when enemies are in range and never builds a soldier.
        self.try_single_soldier_micro_spawn()
        self.try_single_splasher_micro_spawn()
        self.try_single_mopper_micro_spawn()
        self.try_attack()
        self.try_spawn()
        self.try_upgrade()
        self.try_broadcast()

    def try_broadcast(self):
        """Send own location every BROADCAST_INTERVAL rounds.

        Message layout (32-bit int, same protocol as justwokeup_port/comms.py):
          bits 0-2:   message type  (0 = tower location)
          bits 3-10:  x coordinate
          bits 11-18: y coordinate
          bits 19-20: tower category  (0=paint, 1=money, 2=defense)
        """
        if get_round_num() % BROADCAST_INTERVAL != 0:
            return
        cur = get_location()
        tt_str = str(get_type()).upper()
        if "PAINT" in tt_str:
            cat = 0
        elif "MONEY" in tt_str:
            cat = 1
        else:
            cat = 2
        msg = (0 & 0x7) | ((cur.x & 0xFF) << 3) | ((cur.y & 0xFF) << 11) | ((cat & 0x3) << 19)
        if can_broadcast_message():
            broadcast_message(msg)

    def try_single_soldier_micro_spawn(self):
        br = rl_bridge
        if not br.is_single_soldier_mode():
            return
        if not is_action_ready():
            return
        ut = get_type()
        if not is_any_paint_tower(ut):
            return
        idx = br.micro_team_index(get_team())
        if br.micro_spawn_already(idx, br.UNIT_SOLDIER):
            return
        if self.try_spawn_type(UnitType.SOLDIER):
            br.micro_mark_spawned(idx, br.UNIT_SOLDIER)

    def try_single_splasher_micro_spawn(self):
        br = rl_bridge
        if not br.is_single_splasher_mode():
            return
        if not is_action_ready():
            return
        ut = get_type()
        if not is_any_paint_tower(ut):
            return
        idx = br.micro_team_index(get_team())
        if br.micro_spawn_already(idx, br.UNIT_SPLASHER):
            return
        if self.try_spawn_type(UnitType.SPLASHER):
            br.micro_mark_spawned(idx, br.UNIT_SPLASHER)

    def try_single_mopper_micro_spawn(self):
        br = rl_bridge
        if not br.is_single_mopper_mode():
            return
        if not is_action_ready():
            return
        ut = get_type()
        if not is_any_paint_tower(ut):
            return
        idx = br.micro_team_index(get_team())
        if br.micro_spawn_already(idx, br.UNIT_MOPPER):
            return
        if self.try_spawn_type(UnitType.MOPPER):
            br.micro_mark_spawned(idx, br.UNIT_MOPPER)

    def try_attack(self):
        if not is_action_ready():
            return
        enemies = sense_nearby_robots(team=get_team().opponent())
        if not enemies:
            return

        # Priority: mopper=0, splasher=1, soldier=2, tower=3
        # Lower score = higher priority. Ties broken by HP.
        best = None
        best_score = 1000000000
        for e in enemies:
            loc = e.get_location()
            if not can_attack(loc):
                continue
            et = e.get_type()
            if et == UnitType.MOPPER:
                prio = 0
            elif et == UnitType.SPLASHER:
                prio = 1
            elif et == UnitType.SOLDIER:
                prio = 2
            else:
                prio = 3
            score = prio * 10000 + e.get_health()
            if score < best_score:
                best_score = score
                best = e

        if best is not None and can_attack(best.get_location()):
            attack(best.get_location())

    def try_spawn(self):
        if not is_action_ready():
            return

        br = rl_bridge
        # Micro mode: only single-unit micro spawn on paint towers may spawn.
        # Money/defense towers must not run the stock cycle (would spawn extra soldiers).
        if self.bridge_skips_normal_spawn_cycle(br):
            return

        # Defense override: enemy soldier nearby → spawn mopper
        enemy_soldier_near = False
        for r in sense_nearby_robots(team=get_team().opponent()):
            if r.get_type() == UnitType.SOLDIER:
                enemy_soldier_near = True
                break
        if enemy_soldier_near and self.try_spawn_type(UnitType.MOPPER):
            return

        # Preserve a chip buffer so soldiers can complete tower patterns
        # (completing a new tower costs 1000 chips).
        if get_money() < SPAWN_CHIP_RESERVE:
            return

        if get_round_num() >= LATE_GAME_ROUND:
            cycle = SPAWN_CYCLE_LATE
        else:
            cycle = SPAWN_CYCLE_EARLY
        intended = cycle[self.spawn_idx % len(cycle)]
        if self.try_spawn_type(intended):
            self.spawn_idx = self.spawn_idx + 1

    def try_spawn_type(self, unit_type):
        cur = get_location()
        for d in ALL_DIRS:
            loc = cur.add(d)
            if can_build_robot(unit_type, loc):
                build_robot(unit_type, loc)
                return True
        return False

    def try_upgrade(self):
        my_loc = get_location()
        if not can_upgrade_tower(my_loc):
            return

        # Only upgrade a busy tower (3+ allies in range)
        ally_count = 0
        for r in sense_nearby_robots(team=get_team()):
            if not r.get_type().is_tower_type():
                ally_count = ally_count + 1
        if ally_count < UPGRADE_ALLY_THRESHOLD:
            return

        # Only upgrade if chips are comfortably above the cost
        current_type = get_type()
        next_type = current_type.get_next_level()
        if next_type is None or next_type == current_type:
            return
        cost = next_type.money_cost
        if get_money() >= cost + UPGRADE_CHIP_BUFFER:
            upgrade_tower(my_loc)
