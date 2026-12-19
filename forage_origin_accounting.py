"""Cultivated forage origins with fixed trade quantities and conserved land.

Reference imports are finite quantities, not a permanent percentage of a new
recipe. Domestic consumption and fixed exports use producer-country hectares;
imports never consume the destination's cropland. Missing bilateral origins
are not fabricated here: the contract retains the stated national trade scope.
"""
import math

import numpy as np
import pandas as pd

POLICY = 'fixed_reference_import_caps_flexible_domestic_origin'


def _amount(value, label):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('Invalid forage ' + label)
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError('Missing forage ' + label) from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError('Invalid forage ' + label)
    return value


def forage_pool_origins(supply, reference_need):
    """Recompute baseline origins from current kg DM and frozen trade.

    ``reference_need`` maps (country, pool) to summed animal feed kg DM.
    Legacy rows without trade metadata mean all-local. A partly populated
    trade record is rejected; an explicit missing observation is not zero.
    Return a dictionary and one-row-per-pool audit, including export-only pools.
    """
    selected = supply[supply.source_kind.eq('cultivated_forage')].copy()
    key = ['M49_Country_Code', 'source_item']
    if selected.duplicated(key).any():
        raise ValueError('Dedicated forage requires unique country/pool origins')
    pools, rows = {}, []
    for row in selected.to_dict('records'):
        ident = row['M49_Country_Code'], row['source_item']
        need = _amount(reference_need.get(ident, 0.), 'reference feed DM')
        y = _amount(row['yield_kg_DM_ha'], 'yield')
        if y <= 0:
            raise ValueError('Positive forage yield required')
        trade_present = any(pd.notna(row.get(name)) for name in ('imports_dm_kg', 'exports_dm_kg', 'trade_source_id'))
        if trade_present:
            imp = _amount(row.get('imports_dm_kg'), 'imports DM')
            exp = _amount(row.get('exports_dm_kg'), 'exports DM')
            source = row.get('trade_source_id')
            if pd.isna(source) or not str(source).strip():
                raise ValueError('Forage trade requires its explicit source')
        else:
            imp, exp, source = 0., 0., 'legacy_all_local_no_trade_declared'
            share = row.get('domestic_feed_fraction', 1.)
            if pd.notna(share) and float(share) != 1.:
                raise ValueError('Imported forage fraction lacks finite trade quantities')
        used = min(need, imp)
        domestic = need - used
        values = dict(imports_kg=imp, exports_kg=exp, yield_kg_DM_ha=y,
                      exports_ha=exp/y, domestic_feed_fraction=domestic/need if need else 1.,
                      reference_need_kg=need, reference_import_used_kg=used,
                      reference_domestic_feed_kg=domestic,
                      reference_area_ha=(domestic+exp)/y,
                      source_id=row.get('source_id'), trade_source_id=str(source))
        pools[ident] = values
        old_fraction = row.get('domestic_feed_fraction', np.nan)
        rows.append(dict(M49_Country_Code=ident[0], source_item=ident[1], **values,
                         previous_domestic_feed_fraction=old_fraction,
                         unused_reference_imports_kg=imp-used,
                         imported_land_charged_in_destination_ha=0.,
                         trade_capacity_changed=False, policy=POLICY))
    missing = set(reference_need) - set(pools)
    if missing:
        raise ValueError('Forage demand has no country/pool origin record: ' + str(sorted(missing)))
    return pools, pd.DataFrame(rows)


def add_forage_origin_expressions(model, qs, contract, *, qty_scale=1., land_scale=1., base_year=2020):
    """Linear flexible origins; import use is bounded by frozen source amounts.

    Returned area expressions exclude exports, which the common contract adds
    once for every modeled year. Imports are solver variables in scaled t DM;
    the expression and conservation row remain physical kg before land scaling.
    """
    import gurobipy as gp
    if not math.isfinite(qty_scale) or qty_scale <= 0 or not math.isfinite(land_scale) or land_scale <= 0:
        raise ValueError('Positive quantity and land scales required')
    required = {'forage_total_dm_coefficients', 'forage_total_dm_background', 'forage_origin_pools'}
    if not required <= set(contract):
        raise ValueError('Flexible forage origin contract incomplete')
    needs = {}
    for (r, livestock, year, kind, pool), coefficient in contract['forage_total_dm_coefficients'].items():
        if kind != 'cultivated_forage':
            raise ValueError('Non-forage quantity in forage origin contract')
        if year <= base_year:
            continue
        key = (r, livestock, year)
        if key not in qs:
            raise ValueError('Forage livestock decision missing: ' + str(key))
        coefficient = _amount(coefficient, 'feed coefficient')
        ident = r, year, kind, pool
        needs[ident] = needs.get(ident, gp.LinExpr(0.)) + coefficient*qty_scale*qs[key]
    for ident, amount in contract['forage_total_dm_background'].items():
        if ident[2] != 'cultivated_forage':
            raise ValueError('Non-forage background in forage origin contract')
        if ident[1] > base_year:
            needs[ident] = needs.get(ident, gp.LinExpr(0.)) + _amount(amount, 'background DM')
    # A jointly allocated pool replaces the estimated animal recipe total.
    # Domestic area and finite imported DM use this same realized quantity.
    needs.update(contract.get('allocated_forage_dm_expressions', {}))
    areas, constraints = {}, {}
    kg_scale = qty_scale*1000.
    for (r, year, kind, pool), need in needs.items():
        origin = contract['forage_origin_pools'].get((r, pool))
        if origin is None:
            raise ValueError('Missing finite forage origin pool')
        imp = _amount(origin['imports_kg'], 'import capacity')
        y = (_amount(origin['yield_kg_DM_ha'], 'yield')
             * contract.get('cultivated_forage_yield_factors',{}).get((r,year),1.))
        if y <= 0:
            raise ValueError('Positive forage yield required')
        used = model.addVar(lb=0., ub=imp/kg_scale,
                            name=f'forage_import_used[{r},{year},{pool}]')
        constraints[r,year,'forage_import',pool] = model.addConstr(
            used <= need/kg_scale, name=f'forage_import_not_above_feed[{r},{year},{pool}]')
        areas[r,year,kind,pool] = (need-used*kg_scale)/y/land_scale
    return areas, constraints
