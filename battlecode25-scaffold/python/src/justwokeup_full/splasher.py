"""
SplasherPolicy — AoE painter.

States:
  EXPLORE: move toward the tile whose radius-2 neighborhood has the most
           enemy paint; splash when a candidate exceeds the threshold
           (4 enemy tiles, lowered to 2 near a ruin).
  REFILL:  same as other units.
"""
import random

from battlecode25.stubs import *

from policy import Policy
from mapdata import MapData
from pathfind import step_toward, tile_score
from comms import unpack, MSG_ALLY_TOWER, MSG_ENEMY_TOWER, MSG_MOPPER_REQUEST, tower_category_from_code


SP_EXPLORE = "EXPLORE"
SP_REFILL = "REFILL"

LOW_PAINT_REFILL = 60         # splashers burn 50 paint per attack; refill earlier
SPLASH_THRESHOLD = 4
SPLASH_THRESHOLD_NEAR_RUIN = 2

ALL_DIRS = [
    Direction.NORTH, Direction.NORTHEAST, Direction.EAST, Direction.SOUTHEAST,
    Direction.SOUTH, Direction.SOUTHWEST, Direction.WEST, Direction.NORTHWEST,
]


class SplasherPolicy(Policy):
    def __init__(self):
        self.map_data = MapData()
        self.state = SP_EXPLORE
        self.refill_target = None
        self.explore_target = None

    def step(self):
        self.map_data.initialize_if_first_turn()
        self.map_data.update_from_sense()
        self.read_inbox()

        self.state = self.determine_state()
        set_indicator_string("X " + self.state)

        if self.state == SP_REFILL:
            self.run_refill()
        else:
            self.run_explore()

    def determine_state(self):
        if get_paint() < LOW_PAINT_REFILL and self.map_data.paint_towers:
            self.refill_target = self.map_data.nearest_paint_tower(get_location())
            return SP_REFILL
        if self.state == SP_REFILL and self.refill_target is not None:
            if get_paint() < get_type().paint_capacity * 0.8:
                return SP_REFILL
            self.refill_target = None
        return SP_EXPLORE

    # ---- EXPLORE ----

    def run_explore(self):
        # 1. Splash the best target in range if it beats the threshold.
        target, count, near_ruin = self.best_splash_target()
        threshold = SPLASH_THRESHOLD_NEAR_RUIN if near_ruin else SPLASH_THRESHOLD
        if target is not None and count >= threshold and is_action_ready() and can_attack(target):
            attack(target)
            return

        # 2. Move toward enemy paint if we see any.
        toward = self.toward_enemy_paint()
        if toward is not None:
            step_toward(toward, self.map_data)
            # Opportunistic splash after moving.
            target, count, near_ruin = self.best_splash_target()
            threshold = SPLASH_THRESHOLD_NEAR_RUIN if near_ruin else SPLASH_THRESHOLD
            if target is not None and count >= threshold and is_action_ready() and can_attack(target):
                attack(target)
            return

        # 3. Otherwise wander with spawn-direction bias.
        self.run_wander()

    def best_splash_target(self):
        """Scan all tiles we can attack. For each, count enemy-paint tiles in
        a radius-4-squared neighborhood (the splash area). Return the best."""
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
                    count = count + 1
            near_ruin = False
            for (rx, ry) in self.map_data.ruins:
                if (loc.x - rx) ** 2 + (loc.y - ry) ** 2 <= 8:
                    near_ruin = True
                    break
            # Prefer higher count; break ties toward near-ruin.
            if count > best_count or (count == best_count and near_ruin and not best_near_ruin):
                best_count = count
                best_loc = loc
                best_near_ruin = near_ruin
        return best_loc, best_count, best_near_ruin

    def toward_enemy_paint(self):
        best = None
        best_d2 = 1000000000
        cur = get_location()
        for tile in sense_nearby_map_infos():
            if not tile.get_paint().is_enemy():
                continue
            loc = tile.get_map_location()
            d2 = (loc.x - cur.x) ** 2 + (loc.y - cur.y) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = loc
        return best

    def run_wander(self):
        cur = get_location()
        if self.explore_target is None or self.reached(self.explore_target):
            self.explore_target = self.pick_explore_target()
        if self.explore_target is not None:
            tx, ty = self.explore_target
            if not step_toward(MapLocation(tx, ty), self.map_data):
                self.random_step()
        else:
            self.random_step()

    def reached(self, pt):
        cur = get_location()
        return (cur.x - pt[0]) ** 2 + (cur.y - pt[1]) ** 2 <= 4

    def pick_explore_target(self):
        w = get_map_width()
        h = get_map_height()
        bias = self.map_data.explore_bias
        if bias is not None:
            bx, by = bias
            x_min = 0 if bx < 0 else (w // 2 if bx > 0 else 0)
            x_max = (w // 2) if bx < 0 else (w - 1 if bx > 0 else w - 1)
            y_min = 0 if by < 0 else (h // 2 if by > 0 else 0)
            y_max = (h // 2) if by < 0 else (h - 1 if by > 0 else h - 1)
            return (random.randint(x_min, x_max), random.randint(y_min, y_max))
        return (random.randint(0, w - 1), random.randint(0, h - 1))

    def random_step(self):
        cur = get_location()
        best_dir = None
        best_score = -1000000000
        for d in ALL_DIRS:
            if not can_move(d):
                continue
            nl = cur.add(d)
            s = tile_score(nl, self.map_data)
            if s > best_score:
                best_score = s
                best_dir = d
        if best_dir is not None:
            move(best_dir)

    # ---- REFILL ----

    def run_refill(self):
        if self.refill_target is None:
            return
        tx, ty = self.refill_target
        tower_loc = MapLocation(tx, ty)
        cur = get_location()
        if cur.distance_squared_to(tower_loc) > 2:
            step_toward(tower_loc, self.map_data)
            return
        cap = get_type().paint_capacity
        needed = cap - get_paint()
        if needed > 0 and can_transfer_paint(tower_loc, -needed):
            transfer_paint(tower_loc, -needed)

    # ---- comms ----

    def read_inbox(self):
        for msg in read_messages():
            msg_type, x, y, sub = unpack(msg.get_bytes())
            if msg_type == MSG_ALLY_TOWER:
                self.map_data.record_ally_tower(x, y, tower_category_from_code(sub))
            elif msg_type == MSG_ENEMY_TOWER:
                self.map_data.record_enemy_tower(x, y)
            elif msg_type == MSG_MOPPER_REQUEST:
                self.map_data.add_mopper_request(x, y)
