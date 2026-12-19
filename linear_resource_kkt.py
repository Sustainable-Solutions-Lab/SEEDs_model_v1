"""Scarcity prices for a linear physical allocation network.

The caller supplies the existing physical rows and bounds. No capacity changes,
conversion preferences or numerical tie-break objectives enter these prices.
At fixed output/feed parameters, allocation has zero real operating cost; its
KKT conditions price scarce physical endowments. Actual monetary conversion
costs, if used, must be supplied explicitly as ``allocation_costs``.
"""
from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import gurobipy as gp


@dataclass
class ResourcePriceNetwork:
    parameter_costs: dict[str, Any]
    row_rents: dict[str, Any]
    lower_rents: dict[str, Any]
    upper_rents: dict[str, Any]
    audit: list[dict]
    complementarity_pairs: list[tuple[str, Any, Any]]
    exclusive_upper_rents: dict[tuple[str, str], tuple[Any, Any]] = field(default_factory=dict)


def add_linear_resource_prices(
    model: Any, *, rows: Sequence[Any], parameters: Sequence[Any],
    allocations: Sequence[Any], row_currency_units: Mapping[str, float],
    allocation_currency_units: Mapping[str, float],
    row_slack_scales: Mapping[str, float] | None = None,
    allocation_costs: Mapping[str, float] | None = None,
    allocation_slack_scales: Mapping[str, float] | None = None,
    exclusive_pairs: Sequence[tuple[Any, Any]] = (),
    prefix: str = 'PhysicalResource',
) -> ResourcePriceNetwork:
    """Return marginal parameter costs in currency per model variable unit.

    Rent coordinates are dimensionless. ``row_currency_units`` converts one
    rent unit to currency per ORIGINAL row unit; allocation units similarly
    normalize bound rents and stationarity. Row normalization only scales slack
    coordinates and never changes marginal-cost coefficients.
    """
    model.update()
    parameter_map = {v.VarName: v for v in parameters}
    allocation_map = {v.VarName: v for v in allocations}
    if (len(parameter_map) != len(parameters) or len(allocation_map) != len(allocations)
            or set(parameter_map) & set(allocation_map)):
        raise ValueError('Parameter and allocation variables must be distinct and unique')
    row_names = [row.ConstrName for row in rows]
    if len(set(row_names)) != len(rows):
        raise ValueError('Resource rows must be unique')
    for names, units in [(row_names, row_currency_units),
                         (allocation_map, allocation_currency_units)]:
        if any(name not in units or not math.isfinite(units[name]) or units[name] <= 0
               for name in names):
            raise ValueError('Every resource/bound rent needs an explicit positive currency unit')
    slack_scales = ({row.ConstrName: max(1., abs(row.RHS)) for row in rows}
                    if row_slack_scales is None else dict(row_slack_scales))
    if any(name not in slack_scales or not math.isfinite(slack_scales[name])
           or slack_scales[name] <= 0. for name in row_names):
        raise ValueError('Every resource slack needs an explicit positive numerical scale')
    bound_scales=dict(allocation_slack_scales or {})
    if (set(bound_scales)-set(allocation_map) or any(
            not math.isfinite(value) or value<=0. for value in bound_scales.values())):
        raise ValueError('Allocation slack scales must be finite, positive and attached to known variables')
    costs = dict(allocation_costs or {})
    if set(costs) - set(allocation_map) or any(not math.isfinite(c) for c in costs.values()):
        raise ValueError('Operating costs must be finite and attached to allocation variables')
    exclusive_names = [v.VarName for pair in exclusive_pairs for v in pair]
    if (len(exclusive_names) != len(set(exclusive_names)) or any(
            n not in allocation_map or allocation_map[n].LB != 0. or allocation_map[n].UB <= 0.
            for n in exclusive_names)):
        raise ValueError('Exclusive resource uses must be distinct nonnegative allocations with positive capacity')
    # Validate the external network once before adding variables/constraints.
    row_data = []
    for row in rows:
        expr = model.getRow(row)
        terms = [(expr.getVar(k), expr.getCoeff(k)) for k in range(expr.size())]
        unknown = [v.VarName for v, _ in terms if v.LB != v.UB
                   and v.VarName not in parameter_map and v.VarName not in allocation_map]
        if unknown or row.Sense not in {'<', '>', '='} or not math.isfinite(row.RHS):
            raise ValueError(f'Unmapped or invalid resource row {row.ConstrName}: {unknown}')
        row_data.append((row, expr, terms))
    parameter_costs = {name: gp.LinExpr(0.) for name in parameter_map}
    gradients = {name: gp.LinExpr(costs.get(name, 0.)) for name in allocation_map}
    rents, lower_rents, upper_rents, audit, complementarity_pairs = {}, {}, {}, [], []
    for k, (row, expr, terms) in enumerate(row_data):
        if all(v.LB == v.UB for v, _ in terms):
            continue
        name = row.ConstrName
        orientation = -1. if row.Sense == '>' else 1.
        unit = row_currency_units[name]
        rent = model.addVar(lb=-gp.GRB.INFINITY if row.Sense == '=' else 0.,
                            name=f'{prefix}Rent[{k}]')
        rents[name] = rent
        scale = slack_scales[name]
        if row.Sense != '=':
            slack = model.addVar(lb=0., name=f'{prefix}Slack[{k}]')
            product = model.addVar(lb=0., ub=0., name=f'{prefix}Complementarity[{k}]')
            model.addConstr(slack == orientation * (row.RHS - expr) / scale,
                            name=f'{prefix}SlackDefinition[{k}]')
            # For nonnegative rent/slack, a zero product is exactly SOS1.
            # Keep the original product variables and independent product audit.
            model.addSOS(gp.GRB.SOS_TYPE1, [rent, slack], [1., 2.])
            complementarity_pairs.append((f'{prefix}Complementarity[{k}]', rent, slack))
        for var, coefficient in terms:
            if var.LB == var.UB:
                continue
            target = parameter_costs if var.VarName in parameter_map else gradients
            target[var.VarName] += orientation * coefficient * unit * rent
        audit.append(dict(row=name, sense=row.Sense, orientation=orientation,
                          physical_rhs=row.RHS, slack_scale=scale,
                          rent_currency_per_original_unit=unit, rent_name=f'{prefix}Rent[{k}]'))
    # On a national retirement branch, the incompatible use has an extra
    # upper bound of zero. Its multiplier acts only on that use. At a shared
    # zero endpoint at most one of the two uses can invoke this upper bound.
    exclusive_rents = {}
    for number, pair in enumerate(exclusive_pairs):
        rents_for_pair = []
        for side, activity in enumerate(pair):
            variable_name = activity.VarName
            closed = model.addVar(lb=0., name=f'{prefix}ClosedUseRent[{number},{side}]')
            gradients[variable_name] += allocation_currency_units[variable_name] * closed
            model.addSOS(gp.GRB.SOS_TYPE1, [activity, closed])
            rents_for_pair.append(closed)
        model.addSOS(gp.GRB.SOS_TYPE1, rents_for_pair)
        exclusive_rents[pair[0].VarName, pair[1].VarName] = tuple(rents_for_pair)
    for k, (name, var) in enumerate(allocation_map.items()):
        if var.LB == var.UB:
            continue
        unit = allocation_currency_units[name]
        scale = bound_scales.get(name, max([1.] + [abs(v) for v in [var.LB, var.UB] if abs(v) < gp.GRB.INFINITY]))
        stationarity = gradients[name] / unit
        for side, bound, sign in [('Lower', var.LB, -1.), ('Upper', var.UB, 1.)]:
            if abs(bound) >= gp.GRB.INFINITY:
                continue
            rent = model.addVar(lb=0., name=f'{prefix}{side}Rent[{k}]')
            (lower_rents if side == 'Lower' else upper_rents)[name] = rent
            slack = model.addVar(lb=0., name=f'{prefix}{side}Slack[{k}]')
            model.addConstr(slack == sign * (bound - var) / scale,
                            name=f'{prefix}{side}SlackDefinition[{k}]')
            product = model.addVar(lb=0., ub=0., name=f'{prefix}{side}Complementarity[{k}]')
            model.addSOS(gp.GRB.SOS_TYPE1, [rent, slack], [1., 2.])
            complementarity_pairs.append((f'{prefix}{side}Complementarity[{k}]', rent, slack))
            stationarity += sign * rent
        model.addConstr(stationarity == 0., name=f'{prefix}AllocationStationarity[{k}]')
    return ResourcePriceNetwork(parameter_costs, rents, lower_rents, upper_rents, audit,
                                complementarity_pairs, exclusive_rents)
