"""
Minimal curriculum used for the final project.

Phases:
  1) soldier micro
  2) splasher micro
  3) mopper micro
  4) combined MARL final stage

Run via `python -m rl.curriculum` — see curriculum.py for CLI.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

from rl.config import MOPPER_MICRO_MAP_NAMES

MOPPER_MICRO_MAPS_STR = ",".join(MOPPER_MICRO_MAP_NAMES)


@dataclass(frozen=True)
class CurriculumPhase:
    index: int
    key: str
    reward: str
    opponent: str
    opponent_mix: Optional[str]
    maps: str
    iterations_full: int
    iterations_desktop: int
    dense_reward_weight: float
    single_soldier_mode: bool
    single_splasher_mode: bool
    single_mopper_mode: bool
    description: str


# Default multi-map pool for late phases (must exist in scaffold maps/).
DEFAULT_FULL_MAPS = "DefaultSmall,DefaultMedium,FourCorners"


CURRICULUM_PHASES: Tuple[CurriculumPhase, ...] = (
    CurriculumPhase(
        1,
        "curriculum_p1_soldier_1v1",
        "soldier_paint_micro",
        "soldier_micro",
        None,
        "DefaultSmall",
        260,
        26,
        0.07,
        True,
        False,
        False,
        "Single-soldier micro duel: learn paint pressure + refill discipline in 1v1.",
    ),
    CurriculumPhase(
        2,
        "curriculum_p2_splasher_1v1",
        "splasher_paint_micro",
        "splasher_micro",
        None,
        "DefaultSmall",
        260,
        26,
        0.07,
        False,
        True,
        False,
        "Single-splasher micro duel: learn efficient splash conversion and refill timing.",
    ),
    CurriculumPhase(
        3,
        "curriculum_p3_mopper_1v1",
        "mopper_clear_micro",
        "mopper_micro",
        None,
        MOPPER_MICRO_MAPS_STR,
        260,
        26,
        0.07,
        False,
        False,
        True,
        "Single-mopper micro duel: learn enemy-paint clearing and close-quarters pressure.",
    ),
    CurriculumPhase(
        4,
        "curriculum_p4_final_combined",
        "combined_marl_curriculum",
        "justwokeup_port",
        "justwokeup_port:0.40,soldier_micro:0.20,splasher_micro:0.20,mopper_micro:0.20",
        DEFAULT_FULL_MAPS,
        700,
        70,
        0.05,
        False,
        False,
        False,
        "Final combined stage: all unit types active against mixed opponents.",
    ),
)


def iterations_for_phase(phase: CurriculumPhase, preset: str) -> int:
    if preset == "desktop":
        return max(5, phase.iterations_desktop)
    return phase.iterations_full
