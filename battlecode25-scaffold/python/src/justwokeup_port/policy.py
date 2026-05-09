"""
Policy abstract base. One instance per robot, survives across turns.

An FSM Policy (SoldierPolicy, MopperPolicy, etc.) stores its state across
turns via instance attributes. A future RL Policy will hold the neural net
and its recurrent hidden state the same way — step() is the single entry
point regardless of implementation.
"""


class Policy:
    def step(self):
        raise NotImplementedError
