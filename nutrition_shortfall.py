"""Explicit proportional food top-up policy; strict demand remains the default.

For each country/year, market food f retains its original price equation.
Actual food is (1+k)*f, k>=0. The original nutrient floor E>=R remains,
and k=max(0,R/E_market-1) makes the top-up zero unless that floor binds. This is a
quantity policy, not a relaxation of market, nutrient, land or feed balances.
"""
from __future__ import annotations

import math
from model_response import ResponseDataError, residual_record


def attach_first_order_food_floor(model, *, food, balances, demand, qd,
                                  quantity_scale):
    """Apply max(0, affine food) before top-up, preserving all other uses.

    The raw expression is recovered from the actual demand and food-accounting
    rows. Feed, seeds, residual uses and coproduct credits cancel here; none of
    them are clipped or counted as a free food supply.
    """
    import gurobipy as gp
    from gurobipy import nlfunc

    model.update()
    state = {'items': {}, 'quantity_scale': quantity_scale}
    for key, actual in food.items():
        con, balance = demand[key], balances[key]
        if con.Sense != '=' or model.getCoeff(con, qd[key]) != 1. or model.getCoeff(balance, qd[key]) != -1.:
            raise ResponseDataError(f'Food floor requires explicit total-use/food accounting: {key}')
        raw = con.RHS + balance.RHS - (model.getRow(con) + model.getRow(balance) - actual)
        label = ','.join(map(str, key))
        affine = model.addVar(lb=-gp.GRB.INFINITY, name=f'FirstOrderFoodAffine[{label}]')
        market = model.addVar(lb=0., name=f'FirstOrderFoodNonnegative[{label}]')
        model.addConstr(affine == raw, name=f'first_order_food_affine[{label}]')
        model.addGenConstrNL(market, (affine + nlfunc.sqrt(affine ** 2)) / 2.,
                             name=f'first_order_food_nonnegative[{label}]')
        # Qd = old affine food + other uses + (nonnegative food - affine food).
        model.chgCoeff(con, affine, 1.)
        model.chgCoeff(con, market, -1.)
        state['items'][key] = dict(affine=affine, market=market,
            constant=float(raw.getConstant()),
            terms=[(raw.getVar(i), float(raw.getCoeff(i))) for i in range(raw.size())])
    return state


def audit_first_order_food_floor(state, options):
    """Replay the applied affine expression and its nonnegative food corner."""
    rows = []
    scale = float(state.get('quantity_scale', 1.))
    for key, item in state.get('items', {}).items():
        raw = math.fsum([item['constant'], *[co * float(var.X) for var, co in item['terms']]])
        affine = float(item['affine'].X)
        market = float(item['market'].X)
        for name, actual, expected in (
                ('first_order_food_affine', affine, raw),
                ('first_order_food_nonnegative', market, max(0., raw))):
            row = residual_record(actual * scale, expected * scale, unit='t',
                options=options, account=key, equation=name)
            row.update(raw_linear_food_t=raw * scale, market_food_t=market * scale,
                       nonnegative_correction_t=(market - raw) * scale,
                       first_order_food_response='nonnegative')
            rows.append(row)
    return rows


def attach_nutrition_topup(model, *, food, balances, demand, qd, nutrient_rhs,
                          nutrients, quantity_scale):
    import gurobipy as gp
    from gurobipy import nlfunc

    model.update()
    groups = {}
    for key in food:
        groups.setdefault((key[0], key[2]), []).append(key)
    state = {'countries': {}, 'items': {}, 'quantity_scale': quantity_scale}
    for country_year, keys in groups.items():
        rhs = float(nutrient_rhs.get(country_year, 0.))
        if not math.isfinite(rhs) or rhs <= 0:
            raise ResponseDataError(f'Proportional food top-up needs a positive nutrient target: {country_year}')
        coefficients = {key: float(nutrients.get(key[1], 0.)) for key in keys}
        if any(not math.isfinite(v) or v < 0 for v in coefficients.values()) or not any(coefficients.values()):
            raise ResponseDataError(f'Invalid nutrient coefficients for food top-up: {country_year}')
        country, year = country_year
        fraction = model.addVar(lb=0., name=f'NutritionTopupFraction[{country},{year}]')
        for key in keys:
            if key not in demand:
                raise ResponseDataError(f'Food top-up lacks an original demand equation: {key}')
            con, balance = demand[key], balances[key]
            if con.Sense != '=' or model.getCoeff(con, qd[key]) != 1. or model.getCoeff(balance, qd[key]) != -1.:
                raise ResponseDataError(f'Food top-up requires the explicit total-use/food accounting: {key}')
            # Adding these two existing rows cancels Qd, feed, seed, other uses
            # and feed credits, leaving only the original price-responsive food.
            raw = con.RHS + balance.RHS - (model.getRow(con)+model.getRow(balance)-food[key])
            label = ','.join(map(str, key))
            market = model.addVar(lb=0., name=f'NutritionMarketFood[{label}]')
            extra = model.addVar(lb=0., name=f'NutritionTopupFood[{label}]')
            model.addConstr(market == raw, name=f'nutrition_market_food[{label}]')
            model.addGenConstrNL(extra, fraction*market, name=f'nutrition_topup_food[{label}]')
            model.chgCoeff(con, extra, -1.)
            state['items'][key] = dict(market=market, extra=extra, actual=food[key], nutrient=coefficients[key])
        ratio = model.addVar(lb=0., name=f'NutritionMarketNutrientRatio[{country},{year}]')
        model.addConstr(ratio == gp.quicksum(coefficients[key]*quantity_scale/rhs*
            state['items'][key]['market'] for key in keys),
            name=f'nutrition_market_nutrient_ratio[{country},{year}]')
        # max(0,1-r)/r, expressed exactly with |1-r|. No smoothing, tolerance
        # band, free slack or change to the existing nutrition constraint.
        model.addGenConstrNL(fraction, (1.-ratio+nlfunc.sqrt((1.-ratio)**2))/(2.*ratio),
                             name=f'nutrition_topup_minimum[{country},{year}]')
        state['countries'][country_year] = dict(fraction=fraction, target=rhs, keys=keys, ratio=ratio)
    return state


def audit_nutrition_topup(state, options):
    """Independently evaluate max(1,R/E_market); do not trust complementarity."""
    rows = []
    scale = state.get('quantity_scale', 1.)
    for key, country in state.get('countries', {}).items():
        accounts = [(item, state['items'][item]) for item in country['keys']]
        energy = math.fsum(float(rec['market'].X)*scale*rec['nutrient'] for _, rec in accounts)
        if not math.isfinite(energy) or energy <= 0:
            raise ResponseDataError(f'Nonpositive market food nutrient supply in top-up audit: {key}, {energy}')
        expected_fraction = max(0., country['target']/energy-1.)
        rows.append(residual_record(float(country['fraction'].X), expected_fraction,
            unit='price', options=options, account=key, equation='nutrition_topup_fraction'))
        for item, rec in accounts:
            market = float(rec['market'].X)*scale
            extra = float(rec['extra'].X)*scale
            actual = float(rec['actual'].X)*scale
            for name, lhs, rhs in [('nutrition_topup_quantity', extra, market*expected_fraction),
                                   ('nutrition_topup_food_balance', actual, market+extra)]:
                row = residual_record(lhs, rhs, unit='t', options=options, account=item, equation=name)
                row.update(market_food_t=market, topup_food_t=extra, actual_food_t=actual,
                           topup_fraction=expected_fraction)
                rows.append(row)
    return rows
