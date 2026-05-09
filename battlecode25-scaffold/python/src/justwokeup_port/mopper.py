"""
Mopper: strips enemy paint, optionally supplies paint to dying allies.

Postmortem FSM had 4 states (Explore, Combat, Mop, Refill) + late-stage
Rez. MVP implements Explore, Mop, Refill. Combat and Rez are stretch.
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


M_EXPLORE = "EXPLORE"
M_MOP = "MOP"
M_REFILL = "REFILL"

LOW_PAINT_THRESHOLD = 20


class MopperPolicy(Policy):
    def __init__(self):
        self.map_data = MapData()
        self.state = M_EXPLORE
        self.mop_target = None   # (x, y) of enemy-painted tile we're heading to
        self.refill_target = None

    def step(self):
        self.map_data.update_from_sense()
        self.read_inbox()
        self.state = self.determine_state()
        set_indicator_string("M " + self.state)

        if self.state == M_MOP:
            self.run_mop()
        elif self.state == M_REFILL:
            self.run_refill()
        else:
            self.run_explore()

    def determine_state(self):
        if get_paint() < LOW_PAINT_THRESHOLD and self.map_data.paint_towers:
            self.refill_target = self.map_data.nearest_paint_tower(get_location())
            return M_REFILL
        if self.state == M_REFILL and self.refill_target is not None:
            if get_paint() < get_type().paint_capacity * 0.8:
                return M_REFILL
            self.refill_target = None
        # Any enemy paint in sight → switch to MOP.
        enemy_tile = self.nearest_enemy_paint()
        if enemy_tile is not None:
            self.mop_target = (enemy_tile.x, enemy_tile.y)
            return M_MOP
        return M_EXPLORE

    def nearest_enemy_paint(self):
        cur = get_location()
        best = None
        best_d2 = 10**9
        for tile in sense_nearby_map_infos():
            if not tile.get_paint().is_enemy():
                continue
            loc = tile.get_map_location()
            d2 = (loc.x - cur.x) ** 2 + (loc.y - cur.y) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = loc
        return best

    def run_mop(self):
        if self.mop_target is None:
            return
        target_loc = MapLocation(self.mop_target[0], self.mop_target[1])
        cur = get_location()
        # If in range, strip it. Else approach.
        if cur.distance_squared_to(target_loc) <= 2 and can_attack(target_loc):
            attack(target_loc)
            self.mop_target = None
            return
        safe_fuzzy_move(target_loc)
        # After moving, re-check and attack if possible.
        cur = get_location()
        if cur.distance_squared_to(target_loc) <= 2 and can_attack(target_loc):
            attack(target_loc)
            self.mop_target = None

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

    def run_explore(self):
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
