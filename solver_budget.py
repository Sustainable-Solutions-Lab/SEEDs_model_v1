"""One monotonic wall-time budget shared by an entire first-order solve.

The clock starts at the first optimization call. Subsequent CES, lexicographic,
land selection, numerical retries, and iterative model rebuilds consume the same
budget. A Gurobi TIME_LIMIT, with or without an incumbent, is not accepted.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import time
from typing import Any


class SolveBudgetExceeded(RuntimeError):
    """The complete solve has exhausted its explicitly configured budget."""


@dataclass
class SolveBudget:
    seconds: float | None = None
    started: float | None = field(default=None, init=False)
    calls: list[dict] = field(default_factory=list, init=False)
    exhausted: bool = field(default=False, init=False)

    def __post_init__(self):
        if self.seconds is not None:
            if isinstance(self.seconds, bool):
                raise ValueError('Solver time budget must be a finite nonnegative number or None')
            self.seconds = float(self.seconds)
            if not math.isfinite(self.seconds) or self.seconds < 0:
                raise ValueError('Solver time budget must be a finite nonnegative number or None')

    def elapsed(self) -> float:
        return 0. if self.started is None else max(0., time.monotonic()-self.started)

    def remaining(self) -> float | None:
        return None if self.seconds is None else max(0., self.seconds-self.elapsed())

    def audit(self) -> dict:
        return dict(scope='whole_first_order_solve_from_first_optimize',
            limit_seconds=self.seconds, elapsed_seconds=self.elapsed(),
            remaining_seconds=self.remaining(), exhausted=self.exhausted,
            optimize_calls=len(self.calls), calls=[dict(row) for row in self.calls])


def attach_budget(model: Any, budget: SolveBudget | None) -> None:
    """A new sample gets a new budget; copied models explicitly share it."""
    if budget is not None and not isinstance(budget, SolveBudget):
        raise TypeError('solver_budget must be a SolveBudget')
    model._nzf_solve_budget = budget


def optimize_budgeted(model: Any, *, phase: str = '') -> int:
    budget = getattr(model, '_nzf_solve_budget', None)
    if budget is None:
        model.optimize()
        return int(model.Status)
    if budget.started is None:
        budget.started = time.monotonic()
    remaining = budget.remaining()
    if budget.exhausted or (remaining == 0. and budget.calls):
        budget.exhausted = True
        raise SolveBudgetExceeded('First-order solve budget exhausted before '+phase)
    # None means unlimited, including after reuse of a previously limited model.
    model.Params.TimeLimit = float('inf') if remaining is None else remaining
    start = time.monotonic()
    model.optimize()
    status = int(model.Status)
    budget.calls.append(dict(phase=phase, allowed_seconds=remaining,
        elapsed_seconds=max(0., time.monotonic()-start), status=status,
        solution_count=int(model.SolCount)))
    if status == 9:  # GRB.TIME_LIMIT, independent of incumbent availability.
        budget.exhausted = True
        raise SolveBudgetExceeded('First-order solve reached TIME_LIMIT during '+phase)
    return status
