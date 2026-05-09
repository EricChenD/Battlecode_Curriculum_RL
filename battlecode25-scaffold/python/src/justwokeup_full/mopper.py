"""
MopperPolicy — faithful strategic port.

States:
  EXPLORE: wander, respond to mopper-backup requests from comms
  COMBAT:  swing if we can hit 2+ targets in any direction, else move+mop
           the priority enemy (low-paint soldiers first, defend towers)
  MOP:     move to enemy paint, strip it (prioritize enemy paint near ruins)
  REFILL:  same as soldier refill
  REZ:     transfer paint to a dying ally (resurrection strat)

Every turn: sense → determine_state → run_state.
"""
import random

from battlecode25.stubs import *

from policy import Policy
from mapdata import MapData
from pathfind import step_toward, tile_score
from comms import unpack, MSG_ALLY_TOWER, MSG_ENEMY_TOWER, MSG_MOPPER_REQUEST, tower_category_from_code


M_EXPLORE = "EXPLORE"
M_COMBAT = "COMBAT"
M_MOP = "MOP"
M_REFILL = "REFILL"
M_REZ = "REZ"

LOW_PAINT_REFILL = 30
REZ_ALLY_PAINT_THRESHOLD = 15  # ally this low → candidate for paint donation
CARDINAL_DIRS = [Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.WEST]
ALL_DIRS = [
    Direction.NORTH, Direction.NORTHEAST, Direction.EAST, Direction.SOUTHEAST,
    Direction.SOUTH, Direction.SOUTHWEST, Direction.WEST, Direction.NORTHWEST,
]


class MopperPolicy(Policy):
    def __init__(self):
        self.map_data = MapData()
        self.state = M_EXPLORE
        self.mop_target = None
        self.refill_target = None
        self.combat_target = None
        self.rez_target = None
        self.explore_target = None

    def step(self):
        self.map_data.initialize_if_first_turn()
        self.map_data.update_from_sense()
        self.map_data.prune_mopper_requests()
        self.read_inbox()

        prev_state = self.state
        self.state = self.determine_state()
        set_indicator_string("M " + self.state)

        if prev_state != M_REFILL and self.state == M_REFILL:
            cur = get_location()
            self.map_data.return_location = (cur.x, cur.y)

        if self.state == M_COMBAT:
            self.run_combat()
        elif self.state == M_MOP:
            self.run_mop()
        elif self.state == M_REFILL:
            self.run_refill()
        elif self.state == M_REZ:
            self.run_rez()
        else:
            self.run_explore()

    # ---- state selection ----

    def determine_state(self):
        cur = get_location()
        paint = get_paint()

        # Refill if paint is very low AND we know a tower.
        if paint < LOW_PAINT_REFILL and self.map_data.paint_towers:
            self.refill_target = self.map_data.nearest_paint_tower(cur)
            return M_REFILL
        if self.state == M_REFILL and self.refill_target is not None:
            if paint < get_type().paint_capacity * 0.8:
                return M_REFILL
            self.refill_target = None

        # Combat: any enemy robot in range we could mop swing / mop.
        enemy_robots = [r for r in sense_nearby_robots(team=get_team().opponent())
                        if not r.get_type().is_tower_type()]
        if enemy_robots:
            self.combat_target = self.pick_combat_target(enemy_robots)
            if self.combat_target is not None:
                return M_COMBAT

        # Resurrection: nearby ally with critically low paint we can donate to.
        rez = self.pick_rez_target()
        if rez is not None and paint > 40:
            self.rez_target = rez
            return M_REZ

        # Mop: any enemy paint in sight, prioritizing near-ruin tiles.
        enemy_tile = self.pick_enemy_paint_target(cur)
        if enemy_tile is not None:
            self.mop_target = (enemy_tile.x, enemy_tile.y)
            return M_MOP

        # Honor pending mopper requests from soldiers.
        if self.map_data.mopper_requests:
            rx, ry, _ = self.map_data.mopper_requests[0]
            self.mop_target = (rx, ry)
            return M_MOP

        return M_EXPLORE

    # ---- COMBAT ----

    def pick_combat_target(self, enemies):
        """Weakest enemy soldier first (low paint or low HP); splashers/moppers
        as secondary targets. Returns the (x, y) location of the chosen target."""
        # Prefer low-paint enemy soldiers (fragile + threaten our towers).
        best = None
        best_score = 1000000000
        for e in enemies:
            et = e.get_type()
            prio = 0
            if et == UnitType.SOLDIER:
                prio = 0
            elif et == UnitType.SPLASHER:
                prio = 1
            elif et == UnitType.MOPPER:
                prio = 2
            else:
                prio = 3
            score = prio * 10000 + e.get_health() + e.get_paint_amount()
            if score < best_score:
                best_score = score
                best = e
        if best is None:
            return None
        loc = best.get_location()
        return (loc.x, loc.y)

    def run_combat(self):
        if self.combat_target is None:
            return
        tx, ty = self.combat_target
        target = MapLocation(tx, ty)
        cur = get_location()

        # Swing check: can we hit 2+ enemies in some cardinal?
        best_swing = self.best_swing_direction(cur)
        if best_swing is not None and is_action_ready() and can_mop_swing(best_swing):
            mop_swing(best_swing)
            return

        # Move toward target, then mop-swing or single-mop.
        if cur.distance_squared_to(target) > 2:
            step_toward(target, self.map_data)
            cur = get_location()

        # After moving, re-check swing (moving can unlock a 2-hit line).
        best_swing = self.best_swing_direction(cur)
        if best_swing is not None and is_action_ready() and can_mop_swing(best_swing):
            mop_swing(best_swing)
            return

        if cur.distance_squared_to(target) <= 2 and is_action_ready() and can_attack(target):
            attack(target)

    def best_swing_direction(self, cur):
        """Return a cardinal direction where mop_swing would hit ≥2 enemy units,
        or None. A mop swing hits up to 6 tiles (2 columns × 3 rows) perpendicular
        to the swing direction — approximated here by counting enemy robots in a
        small box offset by that direction."""
        enemies = sense_nearby_robots(team=get_team().opponent())
        if not enemies:
            return None
        best_dir = None
        best_hits = 1  # need strictly > 1 to choose swing over single-mop
        for d in CARDINAL_DIRS:
            dx = d.get_dx()
            dy = d.get_dy()
            hits = 0
            for step_amount in [1, 2]:
                cx = cur.x + dx * step_amount
                cy = cur.y + dy * step_amount
                for perp_off in [-1, 0, 1]:
                    if dx != 0:
                        ex, ey = cx, cy + perp_off
                    else:
                        ex, ey = cx + perp_off, cy
                    for e in enemies:
                        eloc = e.get_location()
                        if eloc.x == ex and eloc.y == ey:
                            hits = hits + 1
                            break
            if hits > best_hits:
                best_hits = hits
                best_dir = d
        return best_dir

    # ---- REZ ----

    def pick_rez_target(self):
        best = None
        best_paint = 1000000000
        for r in sense_nearby_robots(team=get_team()):
            if r.get_type().is_tower_type():
                continue
            if r.get_id() == get_id():
                continue
            p = r.get_paint_amount()
            if p < REZ_ALLY_PAINT_THRESHOLD and p < best_paint:
                best_paint = p
                best = r
        if best is None:
            return None
        loc = best.get_location()
        return (loc.x, loc.y, best.get_type().paint_capacity - best_paint)

    def run_rez(self):
        if self.rez_target is None:
            return
        tx, ty, needed = self.rez_target
        target = MapLocation(tx, ty)
        cur = get_location()
        if cur.distance_squared_to(target) > 2:
            step_toward(target, self.map_data)
            cur = get_location()
        if cur.distance_squared_to(target) <= 2:
            give = needed
            if give > get_paint():
                give = get_paint() - 10  # keep a small reserve for ourselves
            if give > 0 and can_transfer_paint(target, give):
                transfer_paint(target, give)
        self.rez_target = None

    # ---- MOP ----

    def pick_enemy_paint_target(self, cur):
        """Nearest enemy paint, with a bias toward enemy paint near any ruin."""
        best = None
        best_score = 1000000000
        for tile in sense_nearby_map_infos():
            if not tile.get_paint().is_enemy():
                continue
            loc = tile.get_map_location()
            d2 = (loc.x - cur.x) ** 2 + (loc.y - cur.y) ** 2
            # Bonus (subtract from score) if this tile is near a known ruin.
            ruin_bonus = 0
            for (rx, ry) in self.map_data.ruins:
                if (loc.x - rx) ** 2 + (loc.y - ry) ** 2 <= 8:
                    ruin_bonus = 30
                    break
            score = d2 - ruin_bonus
            if score < best_score:
                best_score = score
                best = loc
        return best

    def run_mop(self):
        if self.mop_target is None:
            return
        tx, ty = self.mop_target
        target = MapLocation(tx, ty)
        cur = get_location()
        if cur.distance_squared_to(target) <= 2 and is_action_ready() and can_attack(target):
            attack(target)
            self.mop_target = None
            return
        step_toward(target, self.map_data)
        cur = get_location()
        if cur.distance_squared_to(target) <= 2 and is_action_ready() and can_attack(target):
            attack(target)
            self.mop_target = None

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

    # ---- EXPLORE ----

    def run_explore(self):
        cur = get_location()
        # Respect return-location memory.
        if self.map_data.return_location is not None:
            rx, ry = self.map_data.return_location
            if (cur.x - rx) ** 2 + (cur.y - ry) ** 2 > 4:
                if step_toward(MapLocation(rx, ry), self.map_data):
                    return
            else:
                self.map_data.return_location = None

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
