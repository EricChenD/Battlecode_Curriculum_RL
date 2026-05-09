"""
rl_bot — RL-trained mobile units + hand-crafted towers.

Engine entry point: turn() is called once per robot per round.
Mobile units delegate to the rl_bridge module (PyTorch inference).
Towers use a simple hand-crafted heuristic.

Tower construction is a hand-coded side channel for soldiers: when a
soldier is near an unbuilt ruin with enough paint and the team has
enough chips, the soldier runs BUILD actions for that turn instead of
querying the RL policy. Keeping BUILD outside the RL action space keeps
the learned policy's output compact (movement + attack only) while
still letting the team actually construct new towers.
"""
from battlecode25.stubs import *

import rl_bridge
from obs import (build_observation, build_move_mask, build_attack_mask,
                 PAINT_CAP_TABLE)
from tower import TowerPolicy


REFILL_THRESHOLD = 50        # refill when paint drops below this absolute value
BUILD_MIN_PAINT = 80         # soldier's own paint stash
BUILD_MIN_MONEY = 1000       # team chip cost of a level-1 tower
BUILD_COMMIT_RADIUS_SQ = 8   # only commit to a ruin within this d² of us

ALL_DIRS_NOCENTER = [
    Direction.NORTH, Direction.NORTHEAST, Direction.EAST, Direction.SOUTHEAST,
    Direction.SOUTH, Direction.SOUTHWEST, Direction.WEST, Direction.NORTHWEST,
]


active_policy = None


def turn():
    global active_policy

    if active_policy is None:
        t = get_type()
        if t.is_tower_type():
            active_policy = TowerPolicy()
        else:
            active_policy = RLMobilePolicy()

    active_policy.step()


class RLMobilePolicy:
    def __init__(self):
        t = get_type()
        if t == UnitType.SOLDIER:
            self.unit_idx = 0
            self.max_hp = 250
        elif t == UnitType.MOPPER:
            self.unit_idx = 1
            self.max_hp = 50
        else:
            self.unit_idx = 2
            self.max_hp = 150

        # Persistent BUILD-side-channel state. Only soldiers use these; the
        # fields are initialized for all unit types so the code reads the
        # same.
        self.ruins = {}           # (x, y) -> {"built": bool, "marked": bool}
        self.build_target = None  # (x, y) of the ruin we're committed to

        # Known ally tower locations learned from direct sensing OR tower
        # broadcasts.  Persists across turns so obs[22-24] gives a useful
        # direction to the nearest tower even when it is outside sensing range.
        # (x, y) -> category code: 0=paint, 1=money, 2=defense
        self.known_towers = {}

    def step(self):
        # Soldiers get an opportunistic scripted BUILD override.
        if self.unit_idx == 0 and self.try_build_opportunistic():
            return
        self.run_rl_step()

    # ---- unconditional refill helper (used mid-build) ----

    def try_refill_any(self):
        """Transfer paint from any adjacent ally tower, regardless of current paint level."""
        paint_cap = PAINT_CAP_TABLE[self.unit_idx]
        cur = get_location()
        my_team = get_team()
        for r in sense_nearby_robots(team=my_team):
            if not r.get_type().is_tower_type():
                continue
            tloc = r.get_location()
            tdx = tloc.x - cur.x
            tdy = tloc.y - cur.y
            if tdx * tdx + tdy * tdy > 2:
                continue
            needed = paint_cap - get_paint()
            if needed > 0 and can_transfer_paint(tloc, -needed):
                transfer_paint(tloc, -needed)
                return True
        return False

    # ---- scripted BUILD (soldiers only) ----

    def try_build_opportunistic(self):
        """Return True if this turn was spent on a tower-build action."""
        cur = get_location()

        # Refresh the ruin cache from what we can sense.
        for tile in sense_nearby_map_infos():
            if not tile.has_ruin():
                continue
            loc = tile.get_map_location()
            key = (loc.x, loc.y)
            if key not in self.ruins:
                self.ruins[key] = {"built": False, "marked": False}
            # Any ally robot sitting on the ruin center means it's built.
            if self.ruins[key]["built"]:
                continue

        # Check if any sensed robot is a tower occupying a known ruin.
        for robot in sense_nearby_robots(team=get_team()):
            if not robot.get_type().is_tower_type():
                continue
            rloc = robot.get_location()
            key = (rloc.x, rloc.y)
            if key in self.ruins:
                self.ruins[key]["built"] = True
                if self.build_target == key:
                    self.build_target = None

        # If we have a current target, keep going unless it's been built.
        if self.build_target is not None:
            info = self.ruins.get(self.build_target, {"built": False, "marked": False})
            if info["built"]:
                self.build_target = None

        # Mid-build paint bail-out: if committed but paint dropped below threshold,
        # pause build and refill. Returns True (consumed turn) if refilled from an
        # adjacent tower; False if no tower in range (RL will navigate toward one).
        if self.build_target is not None and get_paint() < BUILD_MIN_PAINT:
            return self.try_refill_any()

        # Look for a new target if we don't have one.
        if self.build_target is None:
            best = None
            best_d2 = 1000000000
            for key in self.ruins:
                if self.ruins[key]["built"]:
                    continue
                d2 = (key[0] - cur.x) ** 2 + (key[1] - cur.y) ** 2
                if d2 < best_d2 and d2 <= BUILD_COMMIT_RADIUS_SQ:
                    best_d2 = d2
                    best = key
            if best is None:
                return False
            # Resource gates — don't commit if we can't finish.
            if get_paint() < BUILD_MIN_PAINT:
                return False
            if get_money() < BUILD_MIN_MONEY:
                return False
            self.build_target = best

        # Commit a build turn.
        self.run_build()
        return True

    def run_build(self):
        target_loc = MapLocation(self.build_target[0], self.build_target[1])
        cur = get_location()

        # Find an empty (non-ally, non-ruin) pattern tile we still need to
        # paint. Soldiers at d²≤2 from the ruin can't reach the far corners
        # of the 5x5 pattern (attack radius 9 < pattern diameter), so we
        # prioritize moving toward a missing tile first; only settle at
        # the ruin edge once the pattern is fully painted.
        target_empty = None
        for tile in sense_nearby_map_infos(target_loc, 8):
            if tile.has_ruin():
                continue
            if not tile.get_paint().is_ally():
                target_empty = tile.get_map_location()
                break

        if is_movement_ready():
            if target_empty is not None and cur.distance_squared_to(target_empty) > 2:
                # Step toward the empty pattern tile (any direction that
                # gets us closer, with a fallback to any legal move).
                desired = cur.direction_to(target_empty)
                if desired is not None and desired != Direction.CENTER and can_move(desired):
                    move(desired)
                else:
                    self.step_any_closer(target_empty)
            elif cur.distance_squared_to(target_loc) > 2:
                # Pattern fully painted as far as we can see — step into a
                # d²≤2 slot adjacent to the ruin so completion works.
                moved = False
                for d in ALL_DIRS_NOCENTER:
                    if not can_move(d):
                        continue
                    new_loc = cur.add(d)
                    if new_loc.distance_squared_to(target_loc) <= 2:
                        move(d)
                        moved = True
                        break
                if not moved:
                    self.step_any_closer(target_loc)
            cur = get_location()

        # Mark exactly once per ruin. can_mark_tower_pattern keeps
        # returning True after marking and each call costs 25 paint.
        ruin = self.ruins.get(self.build_target, {"built": False, "marked": False})
        tt = UnitType.LEVEL_ONE_PAINT_TOWER
        if not ruin["marked"] and can_mark_tower_pattern(tt, target_loc):
            mark_tower_pattern(tt, target_loc)
            ruin["marked"] = True
            self.ruins[self.build_target] = ruin

        # Paint one pattern tile per turn, picking the correct primary
        # or secondary color based on the marker.
        for tile in sense_nearby_map_infos(target_loc, 8):
            mark = tile.get_mark()
            paint = tile.get_paint()
            if mark != PaintType.EMPTY and mark != paint:
                use_secondary = mark == PaintType.ALLY_SECONDARY
                loc = tile.get_map_location()
                if can_attack(loc):
                    attack(loc, use_secondary)
                    break

        # Complete when the full pattern is in place.
        if can_complete_tower_pattern(tt, target_loc):
            complete_tower_pattern(tt, target_loc)
            ruin["built"] = True
            self.ruins[self.build_target] = ruin
            set_timeline_marker("tower built", 0, 255, 0)
            self.build_target = None

    def step_any_closer(self, target_loc):
        """Fall back to any legal move that gets us closer to target_loc."""
        cur = get_location()
        cur_d2 = (cur.x - target_loc.x) ** 2 + (cur.y - target_loc.y) ** 2
        for d in ALL_DIRS_NOCENTER:
            if not can_move(d):
                continue
            nl = cur.add(d)
            new_d2 = (nl.x - target_loc.x) ** 2 + (nl.y - target_loc.y) ** 2
            if new_d2 < cur_d2:
                move(d)
                return True
        return False

    # ---- scripted refill ----

    def try_refill_scripted(self):
        if get_paint() > 50:
            return False
        paint_cap = PAINT_CAP_TABLE[self.unit_idx]
        cur = get_location()
        my_team = get_team()
        for r in sense_nearby_robots(team=my_team):
            if not r.get_type().is_tower_type():
                continue
            tloc = r.get_location()
            tdx = tloc.x - cur.x
            tdy = tloc.y - cur.y
            if tdx * tdx + tdy * tdy > 2:
                continue
            needed = paint_cap - get_paint()
            if needed > 0 and can_transfer_paint(tloc, -needed):
                transfer_paint(tloc, -needed)
                return True
        return False

    # ---- scripted attack target selection ----

    def do_scripted_attack(self):
        """Pick and execute the best available attack target.

        Priority:
          1. Nearest attackable enemy robot (all unit types).
          2. Nearest enemy-painted tile in range (good for moppers/splashers).
          3. Current tile (paints it if unpainted).
        """
        cur = get_location()
        opp_team = get_team().opponent()

        # Priority 1: nearest attackable enemy robot
        best_loc = None
        best_d2 = 999999
        for r in sense_nearby_robots(team=opp_team):
            rloc = r.get_location()
            dx = rloc.x - cur.x
            dy = rloc.y - cur.y
            d2 = dx * dx + dy * dy
            if d2 < best_d2 and can_attack(rloc):
                best_d2 = d2
                best_loc = rloc

        if best_loc is not None:
            attack(best_loc)
            return

        # Priority 2: nearest non-ally tile in range (enemy paint first, then neutral)
        best_enemy_loc = None
        best_enemy_d2 = 999999
        best_neutral_loc = None
        best_neutral_d2 = 999999
        for tile in sense_nearby_map_infos():
            p = tile.get_paint()
            tloc = tile.get_map_location()
            if not can_attack(tloc):
                continue
            dx = tloc.x - cur.x
            dy = tloc.y - cur.y
            d2 = dx * dx + dy * dy
            if p.is_enemy():
                if d2 < best_enemy_d2:
                    best_enemy_d2 = d2
                    best_enemy_loc = tloc
            elif not p.is_ally():
                if d2 < best_neutral_d2:
                    best_neutral_d2 = d2
                    best_neutral_loc = tloc

        if best_enemy_loc is not None:
            attack(best_enemy_loc)
            return

        if best_neutral_loc is not None:
            attack(best_neutral_loc)
            return

        # Priority 3: paint current tile only if not already ally-painted
        # (avoids wasting paint repainting tiles we already own)
        if can_attack(cur):
            is_ally_painted = False
            for tile in sense_nearby_map_infos():
                tloc = tile.get_map_location()
                if tloc.x == cur.x and tloc.y == cur.y:
                    if tile.get_paint().is_ally():
                        is_ally_painted = True
                    break
            if not is_ally_painted:
                attack(cur)

    # ---- tower knowledge (sensing + message inbox) ----

    def update_tower_knowledge(self, ally_robots):
        """Merge ally tower positions from direct sensing and radio messages.

        Tower.try_broadcast() sends a 32-bit message every 10 rounds.
        Message layout (matches rl_bot/tower.py and justwokeup_port/comms.py):
          bits 0-2:   msg_type (0 = tower location)
          bits 3-10:  x
          bits 11-18: y
          bits 19-20: category (0=paint, 1=money, 2=defense)
        """
        # Direct sensing — always up-to-date within sensing radius
        for r in ally_robots:
            if not r.get_type().is_tower_type():
                continue
            rloc = r.get_location()
            tt_str = str(r.get_type()).upper()
            if "PAINT" in tt_str:
                cat = 0
            elif "MONEY" in tt_str:
                cat = 1
            else:
                cat = 2
            self.known_towers[(rloc.x, rloc.y)] = cat

        # Radio inbox — learn about towers beyond sensing radius
        for msg in read_messages():
            raw = msg.get_bytes()
            if (raw & 0x7) != 0:  # only type 0 = tower location
                continue
            tx = (raw >> 3) & 0xFF
            ty = (raw >> 11) & 0xFF
            cat = (raw >> 19) & 0x3
            self.known_towers[(tx, ty)] = cat

    # ---- standard RL inference path ----

    def run_rl_step(self):
        nearby_tiles = sense_nearby_map_infos()
        nearby_robots = sense_nearby_robots()
        self.update_tower_knowledge(nearby_robots)
        obs = build_observation(self.unit_idx, self.max_hp, nearby_tiles, nearby_robots,
                                self.known_towers)
        mmask = build_move_mask()
        amask = build_attack_mask(self.unit_idx, nearby_tiles, nearby_robots)

        robot_id = get_id()
        rnd = get_round_num()
        move_idx, attack_idx = rl_bridge.get_action(
            obs, robot_id, self.unit_idx, mmask, amask, rnd
        )

        dirs = [
            Direction.CENTER,
            Direction.NORTH, Direction.NORTHEAST,
            Direction.EAST, Direction.SOUTHEAST,
            Direction.SOUTH, Direction.SOUTHWEST,
            Direction.WEST, Direction.NORTHWEST,
        ]

        if move_idx > 0 and move_idx < len(dirs):
            d = dirs[move_idx]
            if can_move(d) and is_movement_ready():
                move(d)

        # Low paint: scripted refill overrides RL attack decision.
        # Called here (after get_action) so the transition is always recorded
        # before any game action that might throw.
        if get_paint() <= 50:
            self.try_refill_scripted()
        elif attack_idx == 1:
            self.do_scripted_attack()
