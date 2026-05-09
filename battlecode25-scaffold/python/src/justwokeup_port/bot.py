"""
justwokeup_port — Python port of Tim Gubski & Andy Nguyen's 1st-place
Battlecode 2025 bot ("Just Woke Up"), derived from their post-mortem.

Not a faithful 1:1 port of their Java — a strategic port that matches the
high-level FSM and key tactical patterns (MVP scope implemented in-module).

bot.py is the engine-facing entry point: it holds one Policy instance per
robot and delegates `turn()` to it. The Policy abstraction matches the same
in-process pattern as `rl_bot` (PyTorch policy behind `rl_bridge`).
"""
from battlecode25.stubs import *

from soldier import SoldierPolicy
from mopper import MopperPolicy
from splasher import SplasherPolicy
from tower import TowerPolicy


active_policy = None


def turn():
    global active_policy
    if active_policy is None:
        active_policy = selectactive_policy()
    if active_policy is not None:
        active_policy.step()


def selectactive_policy():
    t = get_type()
    if t == UnitType.SOLDIER:
        return SoldierPolicy()
    if t == UnitType.MOPPER:
        return MopperPolicy()
    if t == UnitType.SPLASHER:
        return SplasherPolicy()
    if t.is_tower_type():
        return TowerPolicy()
    return None
