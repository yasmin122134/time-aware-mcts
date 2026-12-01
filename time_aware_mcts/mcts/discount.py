"""Constant discount for MCTS backups."""

from __future__ import annotations

from time_aware_mcts.mdp.types import State


class DiscountSchedule:
    def at(self, state: State) -> float:
        raise NotImplementedError


class ConstantDiscount(DiscountSchedule):
    def __init__(self, gamma: float) -> None:
        self.gamma = gamma

    def at(self, state: State) -> float:
        return self.gamma


def make_discount(gamma: float) -> DiscountSchedule:
    return ConstantDiscount(gamma)
