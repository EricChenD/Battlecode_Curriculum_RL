"""
SoldierPolicy — faithful strategic port.

States (from the post-mortem):
  CONNECT: initial paint-connect to spawn tower so broadcasts can arrive
  EXPLORE: wander with spawn-direction bias, zig-zag on cardinals, return to
           last task location after refill
  COMBAT:  engage an enemy tower with kiting — attack, then leave range
  REFILL:  orbit nearest paint tower, withdraw to cap
  BUILD:   mark + paint a tower pattern on a nearby ruin, then complete.
           Tower type chosen by current ally paint-vs-money tower ratio.
  SRP:     mark and fill a Special Resource Pattern

Every turn: sense → determine_state → run_state → post-state paint.
"""
import random

from battlecode25.stubs import *

from policy import Policy
from mapdata import MapData
from pathfind import step_toward, step_away_from, tile_score
from comms import unpack, MSG_ALLY_TOWER, MSG_ENEMY_TOWER, MSG_MOPPER_REQUEST, tower_category_from_code


S_CONNECT = "CONNECT"
S_EXPLORE = "EXPLORE"
S_COMBAT = "COMBAT"
S_REFILL = "REFILL"
S_BUILD = "BUILD"
S_SRP = "SRP"

LOW_PAINT_REFILL = 40
COMBAT_MIN_HP = 120         # don't engage below this HP
COMBAT_MIN_BUDDIES = 1      # need 1 other soldier nearby to commit to a tower
CONNECT_MAX_ROUNDS = 25     # give up trying to connect after this many rounds
BUILD_MIN_PAINT = 80        # minimum paint stash to commit to a tower build
TOWER_MONEY_COST = 1000     # level-1 tower build cost — gate BUILD on this

ALL_DIRS = [
    Direction.NORTH, Direction.NORTHEAST, Direction.EAST, Direction.SOUTHEAST,
    Direction.SOUTH, Direction.SOUTHWEST, Direction.WEST, Direction.NORTHWEST,
]


class SoldierPolicy(Policy):
    def __init__(self):
        self.map_data = MapData()
        self.state = S_CONNECT
        self.refill_target = None
        self.explore_target = None
        self.combat_target = None   # (x, y) of enemy tower we're kiting
        self.build_target = None    # (x, y) of ruin we're constructing on
        self.zigzag_flip = False    # alternate N/E etc. on cardinals

    def step(self):
        self.map_data.initialize_if_first_turn()
        self.map_data.update_from_sense()
        self.map_data.prune_mopper_requests()
        self.read_inbox()

        prev_state = self.state
        self.state = self.determine_state()
        set_indicator_string("S " + self.state)

        # If we just left a productive state for REFILL, remember where we were.
        if prev_state != S_REFILL and self.state == S_REFILL:
            cur = get_location()
            self.map_data.return_location = (cur.x, cur.y)

        if self.state == S_CONNECT:
            self.run_connect()
        elif self.state == S_COMBAT:
            self.run_combat()
        elif self.state == S_REFILL:
            self.run_refill()
        elif self.state == S_BUILD:
            self.run_build()
        elif self.state == S_SRP:
            self.run_srp()
        else:
            self.run_explore()

        # Skip post-state paint while building a tower pattern or an SRP —
        # those loops already pick the correct primary/secondary color per
        # the tile's mark; the default post-state paint would overwrite with
        # primary and break the pattern.
        if self.state != S_BUILD and self.state != S_SRP:
            self.post_state_paint()

    # ---- state selection ----

    def determine_state(self):
        round_num = get_round_num()
        paint = get_paint()
        hp = get_health()
        cur = get_location()

        # Refilling has highest non-combat priority.
        if paint < LOW_PAINT_REFILL and self.map_data.paint_towers:
            self.refill_target = self.map_data.nearest_paint_tower(cur)
            return S_REFILL
        if self.state == S_REFILL and self.refill_target is not None:
            cap = get_type().paint_capacity
            if paint < cap * 0.8:
                return S_REFILL
            self.refill_target = None

        # Combat: only engage enemy towers if we have HP and a buddy.
        if hp >= COMBAT_MIN_HP:
            tower_loc = self.sense_enemy_tower()
            if tower_loc is not None:
                buddies = self.count_nearby_ally_soldiers()
                if buddies >= COMBAT_MIN_BUDDIES:
                    self.combat_target = (tower_loc.x, tower_loc.y)
                    return S_COMBAT
        # Drop combat state if we lose HP or the target vanished.
        if self.state == S_COMBAT and hp < COMBAT_MIN_HP:
            self.combat_target = None

        # Connect-to-tower is only for early rounds.
        if self.state == S_CONNECT and round_num < CONNECT_MAX_ROUNDS:
            if not self.is_paint_connected_to_spawn_tower():
                return S_CONNECT

        # Continue BUILD if we're already committed and the ruin isn't built.
        if self.state == S_BUILD and self.build_target is not None:
            ruin = self.map_data.ruins.get(self.build_target, {})
            if not ruin.get("built", False):
                return S_BUILD
            self.build_target = None

        # Enter BUILD opportunistically when a soldier is close to a ruin
        # AND the team has enough chips to pay for completion (1000).
        # A tight distance gate also keeps wandering soldiers from
        # abandoning paint coverage to chase far-away ruins.
        if paint >= BUILD_MIN_PAINT and get_money() >= TOWER_MONEY_COST:
            ruin_key = self.map_data.nearest_ruin_to_build(cur)
            if ruin_key is not None:
                d2 = (ruin_key[0] - cur.x) ** 2 + (ruin_key[1] - cur.y) ** 2
                if d2 <= 8:
                    self.build_target = ruin_key
                    return S_BUILD

        # SRP opportunity: attempt if we have good paint, tower count, and the
        # current tile qualifies as an SRP center per the engine's rules.
        if paint > 80 and self.map_data.total_known_towers() >= 3:
            if can_mark_resource_pattern(cur):
                return S_SRP

        return S_EXPLORE

    # ---- CONNECT ----

    def run_connect(self):
        """Paint a path from the spawn tile to the spawn tower so that
        tower-to-robot messages can arrive (they require paint connectivity)."""
        if self.map_data.spawn_tower is None:
            return
        tx, ty = self.map_data.spawn_tower
        tower_loc = MapLocation(tx, ty)
        cur = get_location()
        # Already adjacent? Good enough.
        if cur.distance_squared_to(tower_loc) <= 2:
            return
        # Paint under self if empty/enemy-colored.
        info = sense_map_info(cur) if can_sense_location(cur) else None
        if info is not None and not info.get_paint().is_ally() and can_attack(cur):
            attack(cur)
        # Move one step toward the tower.
        step_toward(tower_loc, self.map_data)

    def is_paint_connected_to_spawn_tower(self):
        # Heuristic: if we're within a few tiles of a paint/money tower AND
        # standing on ally paint, treat ourselves as connected.
        tower = self.map_data.nearest_ally_tower_any(get_location())
        if tower is None:
            return True  # no tower to connect to
        tl = MapLocation(tower[0], tower[1])
        if get_location().distance_squared_to(tl) > 20:
            return False
        info = sense_map_info(get_location()) if can_sense_location(get_location()) else None
        if info is None:
            return False
        return info.get_paint().is_ally()

    # ---- COMBAT ----

    def run_combat(self):
        """Kite an enemy tower: if in attack range, hit then step out; else step in."""
        if self.combat_target is None:
            return
        tx, ty = self.combat_target
        target = MapLocation(tx, ty)
        cur = get_location()
        # Verify the target is still there.
        in_sight = can_sense_location(target)
        if in_sight:
            info = sense_map_info(target)
            if info is None or not self.is_enemy_tower_here(target):
                self.combat_target = None
                self.map_data.enemy_towers.pop(self.combat_target or (tx, ty), None)
                return

        d2 = cur.distance_squared_to(target)
        in_range_of_tower = d2 <= 16          # defense towers: 16; money/paint: 9
        my_attack_range = 9                   # soldier action_radius_squared = 9
        can_hit = d2 <= my_attack_range

        # Sync: enter tower range only on EVEN rounds (so multi-soldier squads
        # arrive together and the tower can only hit one per turn).
        even_turn = (get_round_num() % 2) == 0

        if can_hit and is_action_ready():
            # Attack the tower.
            if can_attack(target):
                attack(target)
        if in_range_of_tower:
            # Leave range if we've attacked already this turn.
            step_away_from(target, self.map_data)
        else:
            # Approach — but only step into tower range on even turns.
            if even_turn or d2 > 25:
                step_toward(target, self.map_data)

    def sense_enemy_tower(self):
        for robot in sense_nearby_robots(team=get_team().opponent()):
            if robot.get_type().is_tower_type():
                return robot.get_location()
        # Fall back to any tower we heard about via comms that's still in sense range.
        cur = get_location()
        for (tx, ty) in self.map_data.enemy_towers:
            d2 = (cur.x - tx) ** 2 + (cur.y - ty) ** 2
            if d2 <= 20:
                return MapLocation(tx, ty)
        return None

    def is_enemy_tower_here(self, loc):
        if not can_sense_robot_at_location(loc):
            return False
        r = sense_robot_at_location(loc)
        if r is None:
            return False
        if r.get_team() == get_team():
            return False
        return r.get_type().is_tower_type()

    def count_nearby_ally_soldiers(self):
        count = 0
        for r in sense_nearby_robots(team=get_team()):
            if r.get_type() == UnitType.SOLDIER and r.get_id() != get_id():
                count = count + 1
        return count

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
        # Paint under self while waiting to refill — saves us from paint loss.
        info = sense_map_info(cur) if can_sense_location(cur) else None
        if info is not None and not info.get_paint().is_ally() and can_attack(cur):
            attack(cur)
        cap = get_type().paint_capacity
        needed = cap - get_paint()
        if needed > 0 and can_transfer_paint(tower_loc, -needed):
            transfer_paint(tower_loc, -needed)

    # ---- BUILD ----

    def run_build(self):
        """Construct a tower on a discovered ruin.

        Tower type chosen by the paint-vs-money ratio in our current
        knowledge: build paint towers when we know fewer paint towers than
        money towers (and vice versa). Each turn: step toward the ruin, mark
        the pattern if unmarked, paint one pattern tile in range, complete
        when ready. Moving each turn lets us orbit the ruin and eventually
        reach every corner of the 5x5 pattern.
        """
        if self.build_target is None:
            return
        target_loc = MapLocation(self.build_target[0], self.build_target[1])
        cur = get_location()

        # Find an empty (non-ally, non-ruin) pattern tile we still need to
        # paint. A soldier at d²≤2 from the ruin can't reach the far corners
        # of the 5x5 pattern (attack radius 9 < pattern diameter), so we
        # prioritize moving toward a missing tile; only settle at the ruin
        # edge once the pattern is fully painted.
        target_empty = None
        for tile in sense_nearby_map_infos(target_loc, 8):
            if tile.has_ruin():
                continue
            if not tile.get_paint().is_ally():
                target_empty = tile.get_map_location()
                break

        if is_movement_ready():
            if target_empty is not None and cur.distance_squared_to(target_empty) > 2:
                step_toward(target_empty, self.map_data)
            elif cur.distance_squared_to(target_loc) > 2:
                # Pattern fully painted (as far as we can see) — pick the
                # best-scored adjacent-to-ruin slot to settle in.
                best_dir = None
                best_score = -1000000000
                for d in ALL_DIRS:
                    if not can_move(d):
                        continue
                    new_loc = cur.add(d)
                    if new_loc.distance_squared_to(target_loc) > 2:
                        continue
                    s = tile_score(new_loc, self.map_data)
                    if s > best_score:
                        best_score = s
                        best_dir = d
                if best_dir is not None:
                    move(best_dir)
                else:
                    step_toward(target_loc, self.map_data)
            cur = get_location()

        # Pick tower type based on ratio of known paint vs money towers.
        ruin = self.map_data.ruins.get(
            self.build_target,
            {"built": False, "category": None},
        )
        tt = ruin.get("planned_type")
        if tt is None:
            n_paint = len(self.map_data.paint_towers)
            n_money = len(self.map_data.money_towers)
            if n_paint <= n_money:
                tt = UnitType.LEVEL_ONE_PAINT_TOWER
            else:
                tt = UnitType.LEVEL_ONE_MONEY_TOWER
            ruin["planned_type"] = tt
            self.map_data.ruins[self.build_target] = ruin

        # Mark the pattern exactly once (guarded by our own state, since
        # can_mark_tower_pattern keeps returning True even after marking
        # and each call costs 25 paint).
        if not ruin.get("marked", False):
            if can_mark_tower_pattern(tt, target_loc):
                mark_tower_pattern(tt, target_loc)
                ruin["marked"] = True
                self.map_data.ruins[self.build_target] = ruin

        # Paint one pattern tile in range per turn.
        for tile in sense_nearby_map_infos(target_loc, 8):
            mark = tile.get_mark()
            paint = tile.get_paint()
            if mark != PaintType.EMPTY and mark != paint:
                use_secondary = mark == PaintType.ALLY_SECONDARY
                loc = tile.get_map_location()
                if can_attack(loc):
                    attack(loc, use_secondary)
                    break

        # Complete when the pattern is filled in.
        if can_complete_tower_pattern(tt, target_loc):
            complete_tower_pattern(tt, target_loc)
            ruin["built"] = True
            self.map_data.ruins[self.build_target] = ruin
            set_timeline_marker("tower built", 0, 255, 0)
            self.build_target = None

    # ---- SRP (Special Resource Pattern) ----

    def run_srp(self):
        cur = get_location()
        # Mark the SRP pattern centered here (if not already marked).
        if can_mark_resource_pattern(cur):
            mark_resource_pattern(cur)
        # Fill any pattern tiles we can see.
        for tile in sense_nearby_map_infos(cur, 8):
            mark = tile.get_mark()
            paint = tile.get_paint()
            if mark != PaintType.EMPTY and mark != paint:
                use_secondary = mark == PaintType.ALLY_SECONDARY
                loc = tile.get_map_location()
                if can_attack(loc):
                    attack(loc, use_secondary)
                    break
        if can_complete_resource_pattern(cur):
            complete_resource_pattern(cur)

    # ---- EXPLORE ----

    def run_explore(self):
        cur = get_location()
        # If we have a remembered return location and we're away from it, prefer that.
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
            target_loc = MapLocation(tx, ty)
            # Zig-zag on cardinals: alternate between N/E when heading NE, etc.
            desired = cur.direction_to(target_loc)
            if desired in [Direction.NORTHEAST, Direction.SOUTHEAST,
                           Direction.SOUTHWEST, Direction.NORTHWEST]:
                self.zigzag_flip = not self.zigzag_flip
                alt = desired.rotate_left() if self.zigzag_flip else desired.rotate_right()
                if can_move(alt) and is_movement_ready():
                    move(alt)
                    return
            if not step_toward(target_loc, self.map_data):
                self.random_step()
        else:
            self.random_step()

    def reached(self, pt):
        cur = get_location()
        return (cur.x - pt[0]) ** 2 + (cur.y - pt[1]) ** 2 <= 4

    def pick_explore_target(self):
        w = get_map_width()
        h = get_map_height()
        cur = get_location()
        # If we have a spawn-direction bias, pick targets in that half of the map.
        bias = self.map_data.explore_bias
        if bias is not None:
            bx, by = bias
            # Build a target shifted toward the bias half of the map.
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

    # ---- post-state invariant ----

    def post_state_paint(self):
        """Painting priorities (from post-mortem):
             1. tile under nearby moppers near ruins
             2. tile under self
             3. spiral around ruins, spiral around self
        This implementation does (1) and (2); (3) is approximated by the
        random-direction exploration below.
        """
        if not is_action_ready():
            return
        cur = get_location()
        # Priority 1: paint under a nearby mopper that's near a ruin (so it
        # doesn't die of paint starvation while cleaning for us).
        for r in sense_nearby_robots(team=get_team()):
            if r.get_type() != UnitType.MOPPER:
                continue
            rloc = r.get_location()
            near_ruin = False
            for (rx, ry) in self.map_data.ruins:
                if (rloc.x - rx) ** 2 + (rloc.y - ry) ** 2 <= 8:
                    near_ruin = True
                    break
            if not near_ruin:
                continue
            if can_attack(rloc):
                info = sense_map_info(rloc) if can_sense_location(rloc) else None
                if info is not None and not info.get_paint().is_ally():
                    attack(rloc)
                    return
        # Priority 2: paint under self.
        if can_sense_location(cur):
            info = sense_map_info(cur)
            if info is not None and not info.get_paint().is_ally() and can_attack(cur):
                attack(cur)
