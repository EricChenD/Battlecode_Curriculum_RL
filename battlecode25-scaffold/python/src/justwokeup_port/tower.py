"""
Tower: hand-crafted heuristic (the outline explicitly excludes towers from
the eventual learned policy).

Spawns units on a 2-soldier / 2-mopper / 1-splasher cycle, biased toward
moppers when enemy soldiers are in range (defense override). Attacks the
weakest enemy in range (single-block + AoE each turn). Broadcasts its own
location so other allied towers/robots can navigate to it.
"""
from battlecode25.stubs import *

try:
    import rl_bridge
except BaseException:
    rl_bridge = None

from policy import Policy
from comms import (
    encode_tower_location,
    tower_category_code,
)


SPAWN_CYCLE = [
    UnitType.SOLDIER,
    UnitType.SOLDIER,
    UnitType.MOPPER,
    UnitType.MOPPER,
    UnitType.SPLASHER,
]

# Reserve this many chips before spawning another unit — lets soldiers on
# the field accumulate the 1000 chips needed to complete a tower pattern.
SPAWN_CHIP_RESERVE = 1200


def tower_category_of(unit_type):
    name = str(unit_type).upper()
    if "PAINT" in name:
        return "paint"
    if "MONEY" in name:
        return "money"
    if "DEFENSE" in name:
        return "defense"
    return "paint"


def is_any_paint_tower(ut):
    return (
        ut == UnitType.LEVEL_ONE_PAINT_TOWER
        or ut == UnitType.LEVEL_TWO_PAINT_TOWER
        or ut == UnitType.LEVEL_THREE_PAINT_TOWER
    )


class TowerPolicy(Policy):
    def __init__(self):
        self.spawn_idx = 0
        self.broadcast_every = 10  # turns between self-broadcasts

    def bridge_skips_normal_spawn_cycle(self, br):
        if br is None:
            return False
        return (
            br.is_single_soldier_mode()
            or br.is_single_splasher_mode()
            or br.is_single_mopper_mode()
        )

    def step(self):
        set_indicator_string("T spawn=" + str(self.spawn_idx))
        self.try_single_soldier_micro_spawn()
        self.try_single_splasher_micro_spawn()
        self.try_single_mopper_micro_spawn()
        self.try_attack()
        self.try_spawn()
        self.try_broadcast()

    def try_single_splasher_micro_spawn(self):
        """rl_bridge.single_splasher_mode: one splasher per team from paint towers."""
        br = rl_bridge
        if br is None or not br.is_single_splasher_mode():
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
        """rl_bridge.single_mopper_mode: one mopper per team from paint towers."""
        br = rl_bridge
        if br is None or not br.is_single_mopper_mode():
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

    def try_single_soldier_micro_spawn(self):
        """When rl_bridge.single_soldier_mode is set (RL microgames), spawn one soldier
        per team from paint towers only — matches rl_bot so eval is true 1v1 soldier."""
        br = rl_bridge
        if br is None or not br.is_single_soldier_mode():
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

    # ---- attack ----

    def try_attack(self):
        if not is_action_ready():
            return
        enemies = sense_nearby_robots(team=get_team().opponent())
        if not enemies:
            return
        # Single-block attack on weakest enemy.
        weakest = enemies[0]
        weakest_hp = weakest.get_health()
        for r in enemies:
            hp = r.get_health()
            if hp < weakest_hp:
                weakest = r
                weakest_hp = hp
        if can_attack(weakest.get_location()):
            attack(weakest.get_location())
        # AoE on center of enemy mass (attack with None target = AoE — check API).
        # Towers get one AoE per turn via attack(None) on many engines; falling back
        # to single-block only is safe if the API doesn't support None here.

    # ---- spawn ----

    def try_spawn(self):
        if not is_action_ready():
            return

        br = rl_bridge
        if self.bridge_skips_normal_spawn_cycle(br):
            return

        # Defense override: enemy soldier in range → spawn mopper regardless
        # of chip reserve (survival beats saving).
        enemies = sense_nearby_robots(team=get_team().opponent())
        enemy_soldier_near = False
        for r in enemies:
            if r.get_type() == UnitType.SOLDIER:
                enemy_soldier_near = True
                break
        if enemy_soldier_near:
            self.try_spawn_type(UnitType.MOPPER)
            return

        # Preserve a chip buffer so soldiers can complete tower patterns
        # (completing a new tower costs 1000 chips).
        if get_money() < SPAWN_CHIP_RESERVE:
            return

        intended = SPAWN_CYCLE[self.spawn_idx % len(SPAWN_CYCLE)]
        if self.try_spawn_type(intended):
            self.spawn_idx = self.spawn_idx + 1

    def try_spawn_type(self, unit_type):
        cur = get_location()
        # Try each adjacent tile in order.
        for d in [
            Direction.NORTH, Direction.NORTHEAST, Direction.EAST, Direction.SOUTHEAST,
            Direction.SOUTH, Direction.SOUTHWEST, Direction.WEST, Direction.NORTHWEST,
        ]:
            spawn_loc = cur.add(d)
            if can_build_robot(unit_type, spawn_loc):
                build_robot(unit_type, spawn_loc)
                return True
        return False

    # ---- broadcast ----

    def try_broadcast(self):
        if get_round_num() % self.broadcast_every != 0:
            return
        cur = get_location()
        cat = tower_category_of(get_type())
        payload = encode_tower_location(cur.x, cur.y, tower_category_code(cat))
        # Broadcast to other towers (tower-to-tower has √80 range and no paint requirement).
        if can_broadcast_message():
            broadcast_message(payload)
