"""
Policy abstract base — same interface as justwokeup_port. One instance
per robot, state lives in attributes, step() is the per-turn entry.
"""


class Policy:
    def step(self):
        raise NotImplementedError
