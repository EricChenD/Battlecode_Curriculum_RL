"""
Splasher: AoE paint that can overwrite enemy paint within √2 of the target.

Postmortem had 2 states (Explore, Refill) — the splasher attacks from
within Explore. MVP matches that. Target-selection heuristic: find the
map tile in range whose radius-2 neighborhood contains the most enemy paint,
splash if it meets a threshold (4 tiles), or lower threshold if near a ruin.
"""
import random

from battlecode25.stubs import *

from policy import Policy
from mapdata import MapData
from pathfind import safe_fuzzy_move
from comms import (
    decode,
    MSG_TOWER_LOCATION,
    tower_category_from_code,
)


SP_EXPLORE = "EXPLORE"
SP_REFILL = "REFILL"

SPLASH_THRESHOLD = 4        # default min enemy-paint tiles to be worth a splash
SPLASH_THRESHOLD_NEAR_RUIN = 2
LOW_PAINT_THRESHOLD = 50    # splashers cost 50 paint/attack, refill earlier


class SplasherPolicy(Policy):
    def __init__(self):
        self.map_data = MapData()
        self.state = SP_EXPLORE
        self.refill_target = None

    def step(self):
        self.map_data.update_from_sense()
        self.read_inbox()
        self.state = self.determine_state()
        set_indicator_string("X " + self.state)

        if self.state == SP_REFILL:
            self.run_refill()
        else:
            self.run_explore()

    def determine_state(self):
        if get_paint() < LOW_PAINT_THRESHOLD and self.map_data.paint_towers:
            self.refill_target = self.map_data.nearest_paint_tower(get_location())
            return SP_REFILL
        if self.state == SP_REFILL and self.refill_target is not None:
            if get_paint() < get_type().paint_capacity * 0.8:
                return SP_REFILL
            self.refill_target = None
        return SP_EXPLORE

    def run_explore(self):
        # Try to splash if a good target is in range.
        target = self.best_splash_target()
        if target is not None and can_attack(target):
            attack(target)
            return
        # Otherwise wander — biased toward enemy paint if any is visible.
        lean = self.toward_enemy_paint()
        if lean is not None:
            safe_fuzzy_move(lean, avoid_enemy_paint=True)
        else:
            self.random_step()

    def best_splash_target(self):
        """Find the in-range location whose radius-2 neighborhood maximizes
        enemy-paint count; return it only if above threshold."""
        cur = get_location()
        best_loc = None
        best_count = 0
        best_near_ruin = False
        for tile in sense_nearby_map_infos():
            loc = tile.get_map_location()
            if not can_attack(loc):
                continue
            count = 0
            for neighbor in sense_nearby_map_infos(loc, 4):
                if neighbor.get_paint().is_enemy():
                    count += 1
            near_ruin = self.near_any_ruin(loc)
            if count > best_count or (count == best_count and near_ruin and not best_near_ruin):
                best_count = count
                best_loc = loc
                best_near_ruin = near_ruin
        if best_loc is None:
            return None
        threshold = SPLASH_THRESHOLD_NEAR_RUIN if best_near_ruin else SPLASH_THRESHOLD
        return best_loc if best_count >= threshold else None

    def near_any_ruin(self, loc):
        for (rx, ry) in self.map_data.ruins:
            if (loc.x - rx) ** 2 + (loc.y - ry) ** 2 <= 8:
                return True
        return False

    def toward_enemy_paint(self):
        for tile in sense_nearby_map_infos():
            if tile.get_paint().is_enemy():
                return tile.get_map_location()
        return None

    def run_refill(self):
        if self.refill_target is None:
            return
        tower_loc = MapLocation(self.refill_target[0], self.refill_target[1])
        cur = get_location()
        if cur.distance_squared_to(tower_loc) > 2:
            safe_fuzzy_move(tower_loc)
            return
        capacity = get_type().paint_capacity
        needed = capacity - get_paint()
        if needed > 0 and can_transfer_paint(tower_loc, -needed):
            transfer_paint(tower_loc, -needed)

    def random_step(self):
        dirs = [
            Direction.NORTH, Direction.NORTHEAST, Direction.EAST, Direction.SOUTHEAST,
            Direction.SOUTH, Direction.SOUTHWEST, Direction.WEST, Direction.NORTHWEST,
        ]
        random.shuffle(dirs)
        for d in dirs:
            if can_move(d):
                move(d)
                return

    def read_inbox(self):
        for msg in read_messages():
            msg_type, x, y, tt_code = decode(msg.get_bytes())
            if msg_type == MSG_TOWER_LOCATION:
                self.map_data.record_ally_tower(x, y, tower_category_from_code(tt_code))
