"""Nonfood, unsold joint output with exact free-disposal price conditions.

Total production remains the source of crop residues, land use and emissions.
Surplus is neither food nor an export or a paid sale. A positive crop-residue
credit can support production when its unsold primary product has zero value.
"""
from pathlib import Path

import gurobipy as gp
import pandas as pd

from model_response import residual_record


def attach_primary_surplus(model, *, quantities, ces, feedback, response_equations,
                           regional_balances, quantity_scale, output_dir=None):
    model.update()
    log_prices = {term['variable'].VarName for term in response_equations.logs.values()}
    items, eligibility = {}, []
    for key, rec in ces['records'].items():
        if not rec.get('zero_domestic_boundary'):
            continue
        price, consumer = rec['pd'], rec['price']
        producer = feedback['producer'][key]
        reason = ('positive_response_price_domain' if {price.VarName, consumer.VarName} & log_prices
                  else 'no_separate_joint_output_return' if producer is price
                  else 'eligible_zero_price_joint_output')
        eligibility.append(dict(country=key[0], commodity=key[1], year=key[2], status=reason))
        if reason != 'eligible_zero_price_joint_output':
            continue
        original_lower = float(price.LB)
        price.LB = consumer.LB = 0.
        surplus = model.addVar(lb=0., name=f'PrimarySurplus[{key[0]},{key[1]},{key[2]}]')
        model.update()
        split = model.getConstrByName('ces_production_split[' + ','.join(map(str, key)) + ']')
        model.chgCoeff(split, surplus, 1.)
        model.chgCoeff(regional_balances[key], surplus, -1.)
        model.addSOS(gp.GRB.SOS_TYPE1, [price, surplus])
        rec['primary_surplus'] = surplus
        items[key] = dict(quantity=surplus, price=price, producer=producer,
                          total_production=quantities[key], original_price_lower=original_lower,
                          reference_price=rec['account'].domestic_price)
    model.update()
    if output_dir:
        pd.DataFrame(eligibility, columns=['country','commodity','year','status']).to_csv(
            Path(output_dir)/'primary_surplus_eligibility.csv', index=False)
    return dict(mode='feed_joint_output', items=items, quantity_scale=quantity_scale,
                eligibility=eligibility)


def marketed_sales_residuals(cache, *, value=None):
    """Reconcile marketed tonnes after disposal is put on its physical lower bound."""
    read = value if value is not None else lambda variable: float(variable.X)
    state = cache.get('primary_product_surplus', {})
    rows = []
    for key, item in state.get('items', {}).items():
        trade = cache['armington_ces']['records'][key]
        scale = state['quantity_scale']
        marketed = read(item['total_production'])*scale - max(0., read(item['quantity'])*scale)
        sales = read(trade['domestic'])*scale + read(trade['exports'])*scale
        # The published coproduct account reconciles at 10 grams plus its sales-relative precision.
        tolerance = 1e-5 + 1e-10*abs(sales)
        difference = abs(marketed-sales)
        rows.append(dict(account=str(key), equation='primary_marketed_sales', unit='t',
                         lhs=marketed, rhs=sales, absolute_residual=difference, tolerance=tolerance,
                         normalized_residual=difference/tolerance, passed=bool(difference<=tolerance)))
    return rows


def audit_primary_surplus(state, options, *, value=None):
    read = value if value is not None else lambda variable: float(variable.X)
    rows = []
    scale = state.get('quantity_scale', 1.)
    for key, item in state.get('items', {}).items():
        surplus, price = read(item['quantity']), read(item['price'])
        # Normalized product checks the actual SOS1 condition without treating
        # a tonne of unsold output as paid demand or adding it to Qd.
        output = max(1./scale, abs(read(item['total_production'])))
        rows.append(residual_record((price/item['reference_price'])*(surplus/output), 0.,
            unit='normalized_value', options=options, account=key, equation='primary_surplus_zero_value'))
        rows.append(residual_record(min(surplus, 0.)*scale, 0., unit='t', options=options,
            account=key, equation='primary_surplus_nonnegative'))
    return rows


def export_primary_surplus(model):
    cache = model._nzf_cache
    state = cache.get('primary_product_surplus', {})
    if not state or not cache.get('output_dir'):
        return
    scale = float(cache['qty_scale'])
    rows = []
    for key, item in state['items'].items():
        rec = cache['armington_ces']['records'][key]
        factor = cache['price_ref_by_comm'][key[1]] if cache['use_relative_price'] else 1.
        total, surplus = item['total_production'].X*scale, item['quantity'].X*scale
        price = item['price'].X*factor
        land = cache['cropland_demand_effective_expr_by_region_year'][key[0], key[2]]
        coefficient = sum(land.getCoeff(i) for i in range(land.size())
                          if land.getVar(i).index == item['total_production'].index)
        rows.append(dict(country=key[0],commodity=key[1],year=key[2],total_production_t=total,
            marketed_production_t=total-surplus,primary_surplus_t=surplus,
            domestic_sales_t=rec['domestic'].X*scale,exports_t=rec['exports'].X*scale,
            primary_price=price,producer_net_price=item['producer'].X*factor,
            marketed_sales_value=(total-surplus)*price,surplus_sales_value=0.,
            surplus_food_t=0.,surplus_exports_t=0.,
            total_production_cropland_ha=coefficient*item['total_production'].X*cache['land_scale'],
            # Eij uses ktCO2e; the exported ledger explicitly uses tonnes.
            total_production_emissions_tco2e=1000.*cache['Eij'][key].X,
            emissions_basis='solver_Eij_only_excludes_country_LUC_and_FAO_postprocessing',
            resource_credit_per_t=(item['producer'].X-item['price'].X)*factor))
    pd.DataFrame(rows).to_csv(Path(cache['output_dir'])/'primary_product_surplus.csv', index=False)
