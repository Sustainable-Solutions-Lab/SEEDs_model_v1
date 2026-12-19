"""Explicit resource and NET-trade scarcity feedback for native CE scenarios.

Domestic, producer-net, exporter and purchaser import prices are separate.
Land allocation is priced as a whole linear network. Numerical conversion
tie-breaks are excluded from economic costs. Physical rows and caps are kept.
"""
from pathlib import Path
import math

import gurobipy as gp
import pandas as pd

from linear_resource_kkt import add_linear_resource_prices, ResourcePriceNetwork
from model_response import residual_record


def resource_quote_units(market_reference, dollar_reference, calibration_reference, relative_price):
    """Map one native quote unit to 2017 USD per physical product unit."""
    units = {}
    for commodity, native_p0 in market_reference.items():
        if commodity not in dollar_reference or commodity not in calibration_reference:
            raise ValueError(f'Missing resource cost price reference for {commodity}')
        usd_p0 = dollar_reference[commodity]
        if not math.isfinite(usd_p0) or usd_p0 <= 0.:
            raise ValueError(f'Invalid 2017 USD price reference for {commodity}: {usd_p0}')
        if not math.isclose(native_p0, calibration_reference[commodity], rel_tol=1e-8, abs_tol=1e-12):
            raise ValueError(f'Resource price bridge for {commodity} expects P0={calibration_reference[commodity]}, '
                             f'but the model uses {native_p0}')
        units[commodity] = usd_p0 if relative_price else usd_p0 / native_p0
    return units


def initialize_market_prices(model, domestic, world, *, base_year, producer_floor_by_commodity=None,
                             scope='resource_trade_network', gross_quote_headroom=1., mixed_joint_supply=()):
    model.update()
    floors = dict(producer_floor_by_commodity or {})
    if producer_floor_by_commodity is not None:
        for (_, commodity, year), value in domestic.items():
            if year <= base_year or not isinstance(value, gp.Var):
                continue
            floor = floors.get(commodity)
            if floor is None or not math.isfinite(floor) or not 0. < floor <= value.UB:
                raise ValueError(f'Invalid explicit producer net-price floor for {commodity}: {floor}')
    state = dict(producer={}, export={}, imported={}, domestic=domestic, world=world,
                 mixed_joint_supply=set(mixed_joint_supply), joint_return_bounds={},
                 producer_floor_by_commodity=floors, mode=scope, domestic_quote_bounds={})
    for key, value in domestic.items():
        r,j,t = key
        if t <= base_year or not isinstance(value,gp.Var):
            state['producer'][key] = value
            continue
        net_ceiling = value.UB
        quoted_ceiling = net_ceiling * gross_quote_headroom
        if gross_quote_headroom != 1.:
            value.UB = quoted_ceiling
        state['domestic_quote_bounds'][key] = (net_ceiling, quoted_ceiling)
        for name,prefix in [('producer','Ps'),('export','Pe'),('imported','Pm')]:
            source = world[j,t] if name == 'imported' else value
            if scope in {'crop_residue', 'feed_resources'} and name != 'producer':
                state[name][key] = source
                continue
            lower = floors[j] if name == 'producer' and producer_floor_by_commodity is not None else source.LB
            upper = net_ceiling if name == 'producer' else quoted_ceiling if name == 'export' else source.UB
            state[name][key] = model.addVar(lb=lower,ub=upper,name=f'{prefix}[{r},{j},{t}]')
    model.update()
    return state


def _add_producer_net_return(model, state, key, producer, net):
    # A tonne of cottonseed is already produced with lint. The marginal cost
    # of additional oilcrops can exceed the selling price of that joint output.
    if key in state.get('mixed_joint_supply', ()):
        premium = model.addVar(lb=0., name=f'JointOilQuoteAboveFloor{key}')
        shortfall = model.addVar(lb=0., name=f'JointOilMarginalShortfall{key}')
        model.addConstr(premium == producer - producer.LB, name=f'joint_oil_quote_premium{key}')
        model.addSOS(gp.GRB.SOS_TYPE1, [premium, shortfall])
        state['joint_return_bounds'][key] = (premium, shortfall)
        net = net + shortfall
    model.addConstr(producer == net, name=f'net_resource_return{key}')


def attach_crop_residue_prices(model, state, *, quantities, ces, reference_quantities,
                               quantity_scale, price_reference, relative_price,
                               active_producer_prices, feed_resource_row_units_tdm,
                               output_dir=None, currency_per_quote=None):
    """Price existing residue/all-feed balances without land or trade rents.

    Feed demand is already in each physical row. Its marginal cost is charged
    to livestock and the jointly generated residue is credited to the parent
    crop. Both products retain their original market and land balances.
    """
    model.update()
    qs = {key:v for key,v in quantities.items() if isinstance(v,gp.Var)}
    rows = [r for r in model.getConstrs() if r.ConstrName.startswith('feed_source_available[')
            and (state['mode'] == 'feed_resources' or ',crop_residue,' in r.ConstrName)]
    reference = {v.VarName:float(reference_quantities.get(key,0.)) for key,v in qs.items()}
    scales = {}
    for row in rows:
        expression = model.getRow(row)
        scales[row.ConstrName] = max(1., abs(row.RHS), math.fsum(
            abs(expression.getCoeff(k)*(expression.getVar(k).LB if expression.getVar(k).LB == expression.getVar(k).UB
                else reference[expression.getVar(k).VarName])) for k in range(expression.size())))
    resource = add_linear_resource_prices(model, rows=rows, parameters=list(qs.values()), allocations=[],
        row_currency_units={r.ConstrName:100.*feed_resource_row_units_tdm[r.ConstrName] for r in rows},
        allocation_currency_units={}, row_slack_scales=scales, prefix='FeedResource' if state['mode'] == 'feed_resources' else 'CropResidue')
    costs, import_only = {}, {}
    for key, producer in list(state['producer'].items()):
        if key not in state['imported']:
            continue
        if producer.VarName not in active_producer_prices:
            model.remove(producer)
            state['producer'][key] = state['domestic'][key]
            continue
        factor = float(price_reference[key[1]]) if relative_price else 1.
        if currency_per_quote is not None:
            factor = currency_per_quote[key[1]]
        output = qs.get(key)
        cost = resource.parameter_costs[output.VarName]/(quantity_scale*factor) if output is not None else gp.LinExpr(0.)
        charge = 0.
        if cost.size():
            charge = model.addVar(lb=-gp.GRB.INFINITY, name=f'ResourceCost[{key[0]},{key[1]},{key[2]}]')
            model.addConstr(charge == cost, name=f'resource_marginal_cost{key}')
            costs[key] = (charge, cost)
        _add_producer_net_return(model, state, key, producer, state['domestic'][key]-charge)
        account = ces['records'][key]['account']
        if reference_quantities.get(key) == 0. and account.domestic == 0. and account.imports > 0.:
            if cost.size():
                raise ValueError(f'Structural-zero import-only supply has an unidentified residue price: {key}')
            imported = state['imported'][key]
            mass = ces['source_pools'][key[1:]]['mass']
            balance = model.addVar(lb=0.,ub=0.,name=f'ImportOnlyPriceBalance{key}')
            model.addGenConstrNL(balance,producer*mass-imported,name=f'import_only_producer_price{key}')
            import_only[key] = (producer,imported,mass)
    state.update(resource_network=resource,quota_network=ResourcePriceNetwork({},{},{},{},[],[]),
                 resource_costs=costs,feed_credits={},adjustments={},theta={},
                 import_only_prices=import_only,quantity_scale=quantity_scale,
                 allocation_operating_costs={})
    if output_dir:
        destination = Path(output_dir)/'Diagnostics'; destination.mkdir(parents=True,exist_ok=True)
        filename = 'feed_resource_price_units.csv' if state['mode'] == 'feed_resources' else 'crop_residue_price_units.csv'
        pd.DataFrame(resource.audit).to_csv(destination/filename,index=False)
    model.update()
    return state


def attach_market_resource_prices(model, state, *, quantities, net_import, ces,
                                  reference_quantities, quantity_scale, land_scale,
                                  price_reference, relative_price, active_producer_prices,
                                  allocation_operating_costs=None, output_dir=None,
                                  feed_resource_row_units_tdm=None, currency_per_quote=None, exclusive_pairs=()):
    """Attach prices to the current model's physical rows, including its cap members."""
    model.update()
    qs = {key:v for key,v in quantities.items() if isinstance(v,gp.Var)}
    net = {key:v for key,v in net_import.items() if isinstance(v,gp.Var)}
    net_by_name = {v.VarName:key for key,v in net.items()}
    flow_prefixes = ('grass_to_','crop_to_','forest_to_','nonforest_to_',
                     'other_to_','bioenergy_crop_area[','bioenergy_plantation_source[','luc_d_crop[','luc_d_grass[','forage_import_used[','grazing_pasture_replacement[','residue_feed_origin[','residue_energy_production[',
                     'crop_expansion_need_','crop_contraction_need_',
                     'grass_expansion_need_','grass_contraction_need_')
    allocations = [v for v in model.getVars() if v.VarName.startswith(flow_prefixes)]
    allocation_ids = {v.index for v in allocations}
    families = {'land_source_C','land_source_G','land_source_F','luc_qs_forest_stock_cap',
        'feed_origin_retained_F','feed_origin_retained_O','forest_inflow_backed_by_ag_release',
        'forest_outflow_backed_by_ag_expansion','afforestation_source_cap_C','afforestation_source_cap_G',
        'cropland_actual_nonneg','grassland_actual_nonneg','forest_actual_nonneg',
        'cropland_actual_covers_demand','grassland_actual_covers_demand','land_total_conservation','landU',
        'luc_d_crop_def','luc_d_grass_def','feed_source_available','forage_import_not_above_feed',
        'grazing_source_available','grazing_replacement_not_above_feed'}
    resource_rows, quota_rows = [], []
    for row in model.getConstrs():
        name = row.ConstrName
        if name.startswith(('trade_cap_region_pos[','trade_cap_region_neg[')):
            quota_rows.append(row); continue
        expr = model.getRow(row)
        touches_allocation = any(expr.getVar(k).index in allocation_ids for k in range(expr.size()))
        if name.split('[')[0] in families or touches_allocation:
            # Accounting output definitions are checked by their own ledgers.
            if name.startswith(('E_def[','C_def[')):
                continue
            resource_rows.append(row)
    reference = {v.VarName:float(reference_quantities.get(key,0.)) for key,v in qs.items()}
    reference.update({v.VarName:0. for v in allocations})
    feed_units = feed_resource_row_units_tdm or {}
    scales = {}
    for row in resource_rows:
        expr = model.getRow(row); magnitudes = []
        for k in range(expr.size()):
            var = expr.getVar(k)
            value = var.LB if var.LB == var.UB else reference[var.VarName]
            magnitudes.append(abs(expr.getCoeff(k)*value))
        # These rows are in scaled tonnes, so a unit floor would mean one
        # million tonnes. Small real forage pools then became indistinguishable
        # complementarity faces. Use one physical tonne as their slack floor;
        # currency units and all original resource limits remain unchanged.
        quantity_row=row.ConstrName.startswith(('forage_import_not_above_feed[','grazing_replacement_not_above_feed['))
        slack_floor=1./quantity_scale if quantity_row else 1.
        if row.ConstrName.startswith(('feed_source_available[','grazing_source_available[')):
            # Feed-source rows can use different tonne-DM units. One model
            # unit can mean a million tonnes; use one physical tonne as the
            # floor, as for the allocation bounds. This only normalizes slack:
            # physical rows, currency units, capacities and KKT roots stay fixed.
            slack_floor=1./feed_units.get(row.ConstrName,1.)
        scales[row.ConstrName] = max(slack_floor,abs(row.RHS),math.fsum(magnitudes))
    row_units = {r.ConstrName:(100.*feed_units.get(r.ConstrName,1.) if r.ConstrName.startswith(('feed_source_available[','grazing_source_available['))
        else 100.*quantity_scale if r.ConstrName.startswith(('forage_import_not_above_feed[','grazing_replacement_not_above_feed['))
        else 1000.*land_scale) for r in resource_rows}
    allocation_units = {v.VarName:(100.*quantity_scale if v.VarName.startswith(('forage_import_used[','grazing_pasture_replacement[','residue_feed_origin[','residue_energy_production['))
                                  else 1000.*land_scale) for v in allocations}
    bound_scales={v.VarName:max([1./quantity_scale]+[abs(b) for b in (v.LB,v.UB) if abs(b)<gp.GRB.INFINITY])
        for v in allocations if v.VarName.startswith(('forage_import_used[','grazing_pasture_replacement[','residue_feed_origin[','residue_energy_production['))}
    resource = add_linear_resource_prices(model,rows=resource_rows,parameters=list(qs.values()),
        allocations=allocations,row_currency_units=row_units,allocation_currency_units=allocation_units,
        row_slack_scales=scales,allocation_slack_scales=bound_scales,allocation_costs=allocation_operating_costs,
        exclusive_pairs=exclusive_pairs,prefix='PhysicalResource')
    quota_units = {}
    for row in quota_rows:
        expr = model.getRow(row)
        commodities = {net_by_name[expr.getVar(k).VarName][1] for k in range(expr.size())
                       if expr.getVar(k).VarName in net_by_name}
        if len(commodities) != 1:
            raise ValueError(f'Expected one commodity in a net-trade quota: {row.ConstrName}')
        commodity = next(iter(commodities))
        quota_units[row.ConstrName] = float(price_reference[commodity])*quantity_scale
    quota = add_linear_resource_prices(model,rows=quota_rows,parameters=list(qs.values())+list(net.values()),
        allocations=[],row_currency_units=quota_units,allocation_currency_units={},prefix='TradeQuota')
    if currency_per_quote is None:
        currency_per_quote = {j:float(value) if relative_price else 1. for j,value in price_reference.items()}
    factors = {key:currency_per_quote[key[1]] for key in state['imported']}
    # A structural-zero route has no marginal purchase/sale price equation.
    # Its unused positive price bound must not constrain the NET quota rent.
    active_exports = {v.VarName for pool in ces['source_pools'].values() for v in pool['prices']}
    for key, pe in list(state['export'].items()):
        if pe.VarName not in active_exports:
            model.remove(pe)
            del state['export'][key]
    for key, pm in list(state['imported'].items()):
        if ces['records'][key]['account'].imports == 0.:
            model.remove(pm)
            del state['imported'][key]
            ces['records'][key]['pm'] = state['world'][key[1:]]
    resource_costs, feed_credits, adjustments, theta, import_only_prices = {}, {}, {}, {}, {}
    for key, ps in list(state['producer'].items()):
        if key not in factors:
            continue
        if ps.VarName not in active_producer_prices:
            model.remove(ps)
            state['producer'][key] = state['domestic'][key]
            continue
        factor = factors[key]; q = qs.get(key)
        cost = resource.parameter_costs[q.VarName]/(quantity_scale*factor) if q is not None else gp.LinExpr(0.)
        credit = -quota.parameter_costs[q.VarName]/(quantity_scale*factor) if q is not None else gp.LinExpr(0.)
        charge = model.addVar(lb=-gp.GRB.INFINITY,name=f'ResourceCost[{key[0]},{key[1]},{key[2]}]')
        benefit = model.addVar(lb=-gp.GRB.INFINITY,name=f'TradeFeedCredit[{key[0]},{key[1]},{key[2]}]')
        model.addConstr(charge == cost,name=f'resource_marginal_cost{key}')
        model.addConstr(benefit == credit,name=f'trade_feed_credit{key}')
        _add_producer_net_return(model, state, key, ps, state['domestic'][key]-charge+benefit)
        resource_costs[key] = (charge,cost); feed_credits[key] = (benefit,credit)
        account = ces['records'][key]['account']
        if (key in reference_quantities and reference_quantities[key] == 0.
                and account.domestic == 0. and account.imports > 0.):
            # A nonexistent domestic producer cannot supply an independent
            # cross-price signal. Use the actual import replacement cost per
            # physical tonne; the raw elasticity and zero output stay intact.
            pm = state['imported'][key]
            mass = ces['source_pools'][key[1:]]['mass']
            balance = model.addVar(lb=0., ub=0., name=f'ImportOnlyPriceBalance{key}')
            model.addGenConstrNL(balance, ps*mass-pm, name=f'import_only_producer_price{key}')
            import_only_prices[key] = (ps,pm,mass)
    for key, factor in factors.items():
        ni = net.get(key)
        wedge = quota.parameter_costs[ni.VarName]/(quantity_scale*factor) if ni is not None else gp.LinExpr(0.)
        theta[key] = wedge
        if key in state['export']:
            model.addConstr(state['export'][key] == state['domestic'][key]-wedge,name=f'trade_export_price{key}')
        if key in state['imported']:
            pool = ces['source_pools'][key[1:]]
            adjustment = model.addVar(lb=-gp.GRB.INFINITY,name=f'TradeBorderAdjustment[{key[0]},{key[1]},{key[2]}]')
            model.addGenConstrNL(adjustment,wedge*pool['mass'],name=f'trade_border_adjustment{key}')
            model.addConstr(state['imported'][key] == state['world'][key[1:]]+adjustment,
                            name=f'trade_import_price{key}')
            adjustments[key] = (adjustment,wedge,pool['mass'])
    state.update(resource_network=resource,quota_network=quota,resource_costs=resource_costs,
                 feed_credits=feed_credits,adjustments=adjustments,theta=theta,
                 import_only_prices=import_only_prices,
                 mode='resource_trade_network',quantity_scale=quantity_scale,
                 allocation_variables=allocations, allocation_currency_units=allocation_units,
                 allocation_operating_costs=dict(allocation_operating_costs or {}))
    if output_dir:
        dest = Path(output_dir)/'Diagnostics'; dest.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(resource.audit).to_csv(dest/'physical_resource_price_units.csv',index=False)
        pd.DataFrame(quota.audit).to_csv(dest/'net_trade_price_units.csv',index=False)
        pd.DataFrame([dict(region=key[0],commodity=key[1],year=key[2],
            price_basis='national_import_expenditure_per_physical_tonne',
            reason='zero_reference_production_and_import_only_market_with_active_cross_price')
            for key in import_only_prices],columns=['region','commodity','year','price_basis','reason']).to_csv(
                dest/'import_only_supply_price_references.csv',index=False)
        pd.DataFrame([dict(variable=name,currency_per_model_unit=value)
                      for name,value in (allocation_operating_costs or {}).items()],
                     columns=['variable','currency_per_model_unit']).to_csv(
                         dest/'resource_allocation_operating_costs.csv',index=False)
    model.update()
    return state


def audit_market_resource_prices(state, options):
    """Recompute products and monetary price links independently after solving."""
    rows = []
    for network in [state['resource_network'],state['quota_network']]:
        for name,rent,slack in network.complementarity_pairs:
            rows.append(residual_record(float(rent.X)*float(slack.X),0.,unit='normalized_value',
                options=options,account=name,equation='resource_trade_complementarity'))
        if network.exclusive_upper_rents:
            allocations={v.VarName:v for v in state['allocation_variables']}
            for (a,b),(ra,rb) in network.exclusive_upper_rents.items():
                for left,right in ((allocations[a],allocations[b]),(allocations[a],ra),
                                   (allocations[b],rb),(ra,rb)):
                    rows.append(residual_record(left.X*right.X,0.,unit='normalized_value',
                        options=options,account=(left.VarName,right.VarName),equation='national_forest_retirement'))
    for key,(actual,wedge,mass) in state['adjustments'].items():
        rows.append(residual_record(float(actual.X),float(wedge.getValue())*float(mass.X),unit='price',
            options=options,account=key,equation='net_trade_import_price_adjustment'))
    for key,(charge,cost) in state['resource_costs'].items():
        rows.append(residual_record(float(charge.X),float(cost.getValue()),unit='price',
            options=options,account=key,equation='resource_marginal_price_cost'))
    for key,(credit,expression) in state['feed_credits'].items():
        rows.append(residual_record(float(credit.X),float(expression.getValue()),unit='price',
            options=options,account=key,equation='trade_feed_allowance_credit'))
    for key,(premium,shortfall) in state.get('joint_return_bounds', {}).items():
        price = state['producer'][key]
        charge = state['resource_costs'].get(key)
        credit = state['feed_credits'].get(key)
        marginal = state['domestic'][key].X - (charge[0].X if charge else 0.) + (credit[0].X if credit else 0.)
        rows.append(residual_record(price.X, max(price.LB, marginal), unit='price', options=options,
                                    account=key, equation='joint_oil_incremental_supply_quote'))
        rows.append(residual_record(shortfall.X, max(0., price.LB - marginal), unit='price', options=options,
                                    account=key, equation='joint_oil_inactive_marginal_cost'))
    for key,(price,import_price,mass) in state.get('import_only_prices',{}).items():
        rows.append(residual_record(float(price.X),float(import_price.X)/float(mass.X),unit='price',
            options=options,account=key,equation='import_only_supply_price_reference'))
    if state.get('market_feed_price_feedback'):
        from market_feed_prices import audit_market_feed_prices
        rows.extend(audit_market_feed_prices(state,options))
    return rows
