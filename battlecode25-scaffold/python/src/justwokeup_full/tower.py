"""
TowerPolicy — hand-crafted heuristic per the post-mortem.

Per-turn duties in order:
  1. Attack: pick weakest enemy robot in range, single-block it.
  2. Spawn: by cycle position unless an enemy soldier in range triggers the
     defense-mopper override. Ratio shifts late-game toward moppers/splashers.
  3. Upgrade self if enough chips are idle AND 3+ allies are nearby
     (marker of a high-traffic tower worth investing in).
  4. Broadcast own location periodically for other towers and newly-spawned
     robots to pick up.

New tower construction is out of scope for this port.
"""
from battlecode25.stubs import *

try:
    import rl_bridge
except BaseException:
    rl_bridge = None

from policy import Policy
from comms import pack, MSG_ALLY_TOWER, tower_category_code, tower_category_of_unit_type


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
UPGRADE_CHIP_BUFFER = 2500   # only consider upgrading if we have this much over the upgrade cost
BROADCAST_EVERY = 10
SPAWN_CHIP_RESERVE = 1200    # keep this many chips available for soldier tower-completions

ALL_DIRS = [
    Direction.NORTH, Direction.NORTHEAST, Direction.EAST, Direction.SOUTHEAST,
    Direction.SOUTH, Direction.SOUTHWEST, Direction.WEST, Direction.NORTHWEST,
]


class TowerPolicy(Policy):
    def __init__(self):
        self.spawn_idx = 0

    def step(self):
        set_indicator_string("T idx=" + str(self.spawn_idx))
        self.try_attack()
        self.try_spawn()
        self.try_upgrade()
        self.try_broadcast()

    # ---- attack ----

    def try_attack(self):
        if not is_action_ready():
            return
        enemies = sense_nearby_robots(team=get_team().opponent())
        if not enemies:
            return

        # Pick a target: prefer robots (moppers/splashers are the real threat to
        # our economy; soldiers burn paint while attacking), breaking ties by HP.
        best = None
        best_score = 1000000000
        for e in enemies:
            loc = e.get_location()
            if not can_attack(loc):
                continue
            et = e.get_type()
            # Priority tweaks: moppers drain paint, splashers overwrite tiles —
            # kill them first. Lower "score" here means more desirable.
            prio = 0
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

    # ---- spawn ----

    def try_spawn(self):
        if not is_action_ready():
            return

        # Defense override: any enemy soldier in range? Prioritize mopper.
        enemy_soldier_near = False
        for r in sense_nearby_robots(team=get_team().opponent()):
            if r.get_type() == UnitType.SOLDIER:
                enemy_soldier_near = True
                break
        if enemy_soldier_near and self.try_spawn_type(UnitType.MOPPER):
            return

        # Keep a chip buffer so soldiers can complete tower patterns
        # (completing a new tower costs 1000 chips).
        if get_money() < SPAWN_CHIP_RESERVE:
            return

        cycle = SPAWN_CYCLE_LATE if get_round_num() >= LATE_GAME_ROUND else SPAWN_CYCLE_EARLY
        intended = cycle[self.spawn_idx % len(cycle)]
        if self.try_spawn_type(intended):
            self.spawn_idx = self.spawn_idx + 1

    def try_spawn_type(self, unit_type):
        cur = get_location()
        # Prefer spawning in the direction of the enemy — requires knowing the
        # enemy base; approximate with the direction away from map-center-toward-us.
        # Simplified: try every adjacent tile; first success wins.
        for d in ALL_DIRS:
            spawn_loc = cur.add(d)
            if can_build_robot(unit_type, spawn_loc):
                build_robot(unit_type, spawn_loc)
                return True
        return False

    # ---- upgrade ----

    def try_upgrade(self):
        """Upgrade self if chips are plentiful and the tower is a high-traffic hub.

        Uses upgrade_tower with self location; guarded by can_upgrade_tower.
        """
        my_loc = get_location()
        if not can_upgrade_tower(my_loc):
            return

        # Count allies in sense range.
        ally_count = 0
        for r in sense_nearby_robots(team=get_team()):
            if not r.get_type().is_tower_type():
                ally_count = ally_count + 1
        if ally_count < UPGRADE_ALLY_THRESHOLD:
            return

        # Only upgrade if we have a comfortable buffer of chips above cost.
        current_type = get_type()
        next_type = current_type.get_next_level()
        if next_type is None or next_type == current_type:
            return
        cost = next_type.money_cost
        if get_money() >= cost + UPGRADE_CHIP_BUFFER:
            upgrade_tower(my_loc)

    # ---- broadcast ----

    def try_broadcast(self):
        if get_round_num() % BROADCAST_EVERY != 0:
            return
        if not can_broadcast_message():
            return
        loc = get_location()
        cat = tower_category_of_unit_type(get_type())
        payload = pack(MSG_ALLY_TOWER, loc.x, loc.y, tower_category_code(cat))
        broadcast_message(payload)
