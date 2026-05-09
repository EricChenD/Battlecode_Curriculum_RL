"""
Per-robot view of the map, built up incrementally from sense_nearby_* each turn.

Tracks: discovered ruins (built or unbuilt, known tower type), ally paint
towers, ally money towers, enemy towers. Locations stored as (x, y) tuples
because MapLocation isn't hashable in older versions of the stubs.
"""
from battlecode25.stubs import *


def tower_category_of(unit_type):
    """paint / money / defense / None — unit_type's tower flavor."""
    name = str(unit_type).upper()
    if "PAINT" in name and "TOWER" in name:
        return "paint"
    if "MONEY" in name and "TOWER" in name:
        return "money"
    if "DEFENSE" in name and "TOWER" in name:
        return "defense"
    return None


class MapData:
    def __init__(self):
        self.ruins = {}            # (x, y) -> {"tower_type": UnitType|None, "built": bool, "category": str|None}
        self.paint_towers = set()  # set of (x, y)
        self.money_towers = set()
        self.enemy_towers = {}     # (x, y) -> UnitType

    def update_from_sense(self):
        my_team = get_team()

        for tile in sense_nearby_map_infos():
            if tile.has_ruin():
                loc = tile.get_map_location()
                key = (loc.x, loc.y)
                if key not in self.ruins:
                    self.ruins[key] = {"tower_type": None, "built": False, "category": None}

        for robot in sense_nearby_robots():
            t = robot.get_type()
            if not t.is_tower_type():
                continue
            cat = tower_category_of(t)
            loc = robot.get_location()
            key = (loc.x, loc.y)
            if robot.get_team() == my_team:
                if cat == "paint":
                    self.paint_towers.add(key)
                elif cat == "money":
                    self.money_towers.add(key)
                if key in self.ruins:
                    self.ruins[key]["built"] = True
                    self.ruins[key]["category"] = cat
            else:
                self.enemy_towers[key] = t

    def record_ally_tower(self, x, y, category):
        """Called when a tower location arrives via comms."""
        key = (x, y)
        if category == "paint":
            self.paint_towers.add(key)
        elif category == "money":
            self.money_towers.add(key)

    def nearest_paint_tower(self, from_loc):
        if not self.paint_towers:
            return None
        fx, fy = from_loc.x, from_loc.y
        best = None
        best_d2 = 1000000000
        for p in self.paint_towers:
            d2 = (p[0] - fx) ** 2 + (p[1] - fy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = p
        return best

    def nearest_ruin_to_build(self, from_loc):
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
