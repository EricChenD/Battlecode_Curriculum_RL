"""
Soldier: paints the map, builds new towers on discovered ruins, and refills
at paint towers when low.

States: EXPLORE, BUILD, REFILL. No combat in the MVP.

Per-turn flow: sense → determine_state → run_state → post-state paint.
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


S_EXPLORE = "EXPLORE"
S_BUILD = "BUILD"
S_REFILL = "REFILL"

LOW_PAINT_THRESHOLD = 30     # refill below this
MIN_PAINT_TO_START_BUILD = 80  # don't commit to building without a margin
TOWER_MONEY_COST = 1000        # level-1 tower cost — can't complete without this


class SoldierPolicy(Policy):
    def __init__(self):
        self.map_data = MapData()
        self.state = S_EXPLORE
        self.build_target = None    # (x, y) of ruin we're committed to
        self.refill_target = None   # (x, y) of tower we're heading to
        self.explore_target = None  # (x, y) current wander goal

    def step(self):
        self.map_data.update_from_sense()
        self.read_inbox()
        self.state = self.determine_state()
        set_indicator_string("S " + self.state)

        if self.state == S_BUILD:
            self.run_build()
        elif self.state == S_REFILL:
            self.run_refill()
        else:
            self.run_explore()

        # Skip post-state paint while building: the run_build loop already
        # paints pattern tiles with the correct primary/secondary color, and
        # the default post-state paint (always primary) would overwrite a
        # secondary-marked tile and break pattern completion.
        if self.state != S_BUILD:
            self.post_state_paint()

    # ---- state selection ----

    def determine_state(self):
        paint = get_paint()
        cur = get_location()

        # Refill has top priority when paint is low and a tower is known.
        if paint < LOW_PAINT_THRESHOLD and self.map_data.paint_towers:
            self.refill_target = self.map_data.nearest_paint_tower(cur)
            return S_REFILL
        if self.state == S_REFILL and self.refill_target is not None:
            if paint < get_type().paint_capacity * 0.8:
                return S_REFILL
            self.refill_target = None

        # Keep building if already committed and the ruin isn't done yet.
        if self.state == S_BUILD and self.build_target is not None:
            ruin = self.map_data.ruins.get(self.build_target, {})
            if not ruin.get("built", False):
                return S_BUILD
            self.build_target = None

        # Enter BUILD only when we have enough paint AND the team has enough
        # chips to actually complete the tower (1000 for L1). Otherwise we'd
        # paint the whole pattern and just sit there waiting, burning paint.
        if paint >= MIN_PAINT_TO_START_BUILD and get_money() >= TOWER_MONEY_COST:
            ruin_key = self.map_data.nearest_ruin_to_build(cur)
            if ruin_key is not None:
                self.build_target = ruin_key
                return S_BUILD

        return S_EXPLORE

    # ---- BUILD ----

    def run_build(self):
        """Per-turn: step toward ruin → mark if unmarked → paint one pattern
        tile in range → complete when filled in. Moving each turn orbits the
        ruin so we eventually reach all corners of the 5x5 pattern."""
        if self.build_target is None:
            return
        target_loc = MapLocation(self.build_target[0], self.build_target[1])
        cur = get_location()

        # Find an empty (non-ally, non-ruin) pattern tile we need to reach
        # for painting. Soldiers at d²≤2 from the ruin can't reach the far
        # corners of the 5x5 pattern (attack radius 9 < pattern diameter).
        # Prioritize moving toward the missing tile; only then settle at the
        # ruin edge to complete.
        target_empty = None
        for tile in sense_nearby_map_infos(target_loc, 8):
            if tile.has_ruin():
                continue
            if not tile.get_paint().is_ally():
                target_empty = tile.get_map_location()
                break

        if is_movement_ready():
            if target_empty is not None and cur.distance_squared_to(target_empty) > 2:
                # Move toward the empty pattern tile (need to be within our
                # attack range, ≤9, to paint it — 2 is a safe buffer).
                safe_fuzzy_move(target_empty, avoid_enemy_paint=False)
            elif cur.distance_squared_to(target_loc) > 2:
                # Pattern is fully painted (as far as we can see) — settle
                # adjacent to the ruin for completion.
                moved = False
                all_dirs = [
                    Direction.NORTH, Direction.NORTHEAST, Direction.EAST, Direction.SOUTHEAST,
                    Direction.SOUTH, Direction.SOUTHWEST, Direction.WEST, Direction.NORTHWEST,
                ]
                for d in all_dirs:
                    if not can_move(d):
                        continue
                    new_loc = cur.add(d)
                    if new_loc.distance_squared_to(target_loc) <= 2:
                        move(d)
                        moved = True
                        break
                if not moved:
                    safe_fuzzy_move(target_loc, avoid_enemy_paint=False)
            cur = get_location()

        # MVP: always build paint towers. Mark once and only once — can_mark
        # keeps returning True even after marking and each call costs 25 paint.
        ruin = self.map_data.ruins.get(self.build_target, {"tower_type": None, "built": False, "category": None, "marked": False})
        tt = UnitType.LEVEL_ONE_PAINT_TOWER
        if not ruin.get("marked", False) and can_mark_tower_pattern(tt, target_loc):
            mark_tower_pattern(tt, target_loc)
            ruin["marked"] = True
            ruin["tower_type"] = tt
            self.map_data.ruins[self.build_target] = ruin

        # Paint one pattern tile per turn.
        painted_any = False
        for tile in sense_nearby_map_infos(target_loc, 8):
            mark = tile.get_mark()
            paint = tile.get_paint()
            if mark != PaintType.EMPTY and mark != paint:
                use_secondary = mark == PaintType.ALLY_SECONDARY
                loc = tile.get_map_location()
                if can_attack(loc):
                    attack(loc, use_secondary)
                    painted_any = True
                    break

        # Complete if the pattern is in place.
        if can_complete_tower_pattern(tt, target_loc):
            complete_tower_pattern(tt, target_loc)
            ruin["built"] = True
            self.map_data.ruins[self.build_target] = ruin
            set_timeline_marker("tower built", 0, 255, 0)
            self.build_target = None

    # ---- REFILL ----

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

    # ---- EXPLORE ----

    def run_explore(self):
        if self.explore_target is None or self.reached(self.explore_target):
            self.explore_target = self.pick_explore_target()
        if self.explore_target is not None:
            target_loc = MapLocation(self.explore_target[0], self.explore_target[1])
            if not safe_fuzzy_move(target_loc):
                self.random_step()
        else:
            self.random_step()

    def reached(self, pt):
        cur = get_location()
        return (cur.x - pt[0]) ** 2 + (cur.y - pt[1]) ** 2 <= 4

    def pick_explore_target(self):
        w = get_map_width()
        h = get_map_height()
        return (random.randint(0, w - 1), random.randint(0, h - 1))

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

    # ---- comms ----

    def read_inbox(self):
        for msg in read_messages():
            msg_type, x, y, tt_code = decode(msg.get_bytes())
            if msg_type == MSG_TOWER_LOCATION:
                self.map_data.record_ally_tower(x, y, tower_category_from_code(tt_code))

    # ---- post-state invariant ----

    def post_state_paint(self):
        """Paint under self if not ally-painted. Respect any pattern mark on
        the tile so we don't paint primary on a secondary-marked tile."""
        cur = get_location()
        if not can_sense_location(cur):
            return
        info = sense_map_info(cur)
        if info is None:
            return
        if info.get_paint().is_ally():
            return
        if not can_attack(cur):
            return
        mark = info.get_mark()
        use_secondary = mark == PaintType.ALLY_SECONDARY
        attack(cur, use_secondary)
