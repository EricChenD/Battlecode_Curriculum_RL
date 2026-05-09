"""
Per-robot MapData: accumulated knowledge about the map.

Tracks:
  - Discovered ruins and whether they host towers
  - Allied towers by category (paint / money / defense)
  - Enemy towers and their types
  - Outstanding mopper-backup requests received via comms
  - The spawn tower location + the unit's "explore bias" direction
    (derived from which quadrant of the tower the unit spawned in)
  - The unit's return-location (the spot it was busy at when it last
    had to switch to refill, so it can resume after refilling)

Locations are stored as (x, y) int tuples since MapLocation isn't hashable.
"""
from battlecode25.stubs import *

from comms import tower_category_of_unit_type


class MapData:
    def __init__(self):
        # Spatial knowledge
        self.ruins = {}             # (x, y) -> {"built": bool, "category": str|None}
        self.paint_towers = set()   # (x, y)
        self.money_towers = set()   # (x, y)
        self.defense_towers = set() # (x, y)
        self.enemy_towers = {}      # (x, y) -> UnitType

        # Comms-derived
        self.mopper_requests = []   # list of (x, y, round_received)

        # Behavioral memory
        self.spawn_location = None      # (x, y) of the tile this unit spawned on
        self.spawn_tower = None         # (x, y) of tower that spawned us
        self.explore_bias = None        # (dx, dy) in {-1, 0, 1}^2, unit's preferred direction
        self.return_location = None     # (x, y) to resume after refill/interrupt
        self.initial_recorded = False

    def initialize_if_first_turn(self):
        """Snapshot spawn info exactly once."""
        if self.initial_recorded:
            return
        self.initial_recorded = True
        loc = get_location()
        self.spawn_location = (loc.x, loc.y)

        # Find the tower we spawned next to (any adjacent ally tower).
        for robot in sense_nearby_robots(radius_squared=2, team=get_team()):
            if robot.get_type().is_tower_type():
                tl = robot.get_location()
                self.spawn_tower = (tl.x, tl.y)
                # Bias exploration directly *away* from the tower — towers
                # spawn in each of the 8 adjacent tiles, so units fan out
                # if each one uses the direction from the tower to itself.
                dx = 0
                dy = 0
                if loc.x > tl.x:
                    dx = 1
                elif loc.x < tl.x:
                    dx = -1
                if loc.y > tl.y:
                    dy = 1
                elif loc.y < tl.y:
                    dy = -1
                self.explore_bias = (dx, dy)
                # Seed knowledge of our spawn tower.
                cat = tower_category_of_unit_type(robot.get_type())
                self.record_ally_tower(tl.x, tl.y, cat)
                break

    # ---- sense updates ----

    def update_from_sense(self):
        my_team = get_team()

        # Ruins and paint visible on the map.
        for tile in sense_nearby_map_infos():
            if tile.has_ruin():
                loc = tile.get_map_location()
                key = (loc.x, loc.y)
                if key not in self.ruins:
                    self.ruins[key] = {"built": False, "category": None}

        # Robots/towers in sense radius.
        for robot in sense_nearby_robots():
            t = robot.get_type()
            if not t.is_tower_type():
                continue
            loc = robot.get_location()
            key = (loc.x, loc.y)
            cat = tower_category_of_unit_type(t)
            if robot.get_team() == my_team:
                self.record_ally_tower(key[0], key[1], cat)
                if key in self.ruins:
                    self.ruins[key]["built"] = True
                    self.ruins[key]["category"] = cat
            else:
                self.enemy_towers[key] = t

    def record_ally_tower(self, x, y, category):
        key = (x, y)
        # A tower is only one category — remove stale entries.
        if category == "paint":
            self.paint_towers.add(key)
            self.money_towers.discard(key)
            self.defense_towers.discard(key)
        elif category == "money":
            self.money_towers.add(key)
            self.paint_towers.discard(key)
            self.defense_towers.discard(key)
        elif category == "defense":
            self.defense_towers.add(key)
            self.paint_towers.discard(key)
            self.money_towers.discard(key)

    def record_enemy_tower(self, x, y):
        self.enemy_towers[(x, y)] = None  # type unknown unless we sensed it

    def forget_tower(self, x, y):
        """Drop a tower from all category sets (e.g. after TOWER_DESTROYED msg)."""
        key = (x, y)
        self.paint_towers.discard(key)
        self.money_towers.discard(key)
        self.defense_towers.discard(key)
        self.enemy_towers.pop(key, None)

    # ---- mopper request buffer ----

    def add_mopper_request(self, x, y):
        self.mopper_requests.append((x, y, get_round_num()))

    def prune_mopper_requests(self, ttl_rounds=25):
        now = get_round_num()
        kept = []
        for x, y, t in self.mopper_requests:
            if now - t <= ttl_rounds:
                kept.append((x, y, t))
        self.mopper_requests = kept

    # ---- queries ----

    def nearest_paint_tower(self, from_loc):
        return self.nearest_in(self.paint_towers, from_loc)

    def nearest_money_tower(self, from_loc):
        return self.nearest_in(self.money_towers, from_loc)

    def nearest_ally_tower_any(self, from_loc):
        best = None
        best_d2 = 1000000000
        for bucket in (self.paint_towers, self.money_towers, self.defense_towers):
            for p in bucket:
                d2 = (p[0] - from_loc.x) ** 2 + (p[1] - from_loc.y) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best = p
        return best

    def nearest_enemy_tower(self, from_loc):
        if not self.enemy_towers:
            return None
        best = None
        best_d2 = 1000000000
        for p in self.enemy_towers:
            d2 = (p[0] - from_loc.x) ** 2 + (p[1] - from_loc.y) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = p
        return best

    def nearest_in(self, points, from_loc):
        if not points:
            return None
        best = None
        best_d2 = 1000000000
        for p in points:
            d2 = (p[0] - from_loc.x) ** 2 + (p[1] - from_loc.y) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = p
        return best

    def total_known_towers(self):
        return len(self.paint_towers) + len(self.money_towers) + len(self.defense_towers)

    def nearest_ruin_to_build(self, from_loc):
        """Closest known ruin that isn't already built on."""
        candidates = []
        for k in self.ruins:
            if not self.ruins[k]["built"]:
                candidates.append(k)
        if not candidates:
            return None
        fx, fy = from_loc.x, from_loc.y
        best = None
        best_d2 = 1000000000
        for p in candidates:
            d2 = (p[0] - fx) ** 2 + (p[1] - fy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = p
        return best
