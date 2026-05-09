"""
justwokeup_full — faithful strategic port of the 1st-place Battlecode 2025
bot, minus new tower construction (see PORT_ATTRIBUTION.md — Option C).
Licensed AGPL-3.0; see top-level LICENSE.

bot.py is the engine entry: holds one Policy per robot, delegates every
turn. Derived from Tim Gubskiy & Andy Nguyen's post-mortem.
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
        active_policy = select_policy()
    if active_policy is not None:
        active_policy.step()


def select_policy():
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
