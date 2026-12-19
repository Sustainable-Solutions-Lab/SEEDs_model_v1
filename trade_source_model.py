"""Model equations and residuals for the calibrated aggregate import pool."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from trade_source_ces import source_pools_from_ledger


def initialize_source_pools(model, *, ledger, elasticities, pd_vars, pm_vars,
                            market_keys, reference_prices, native=False):
    import gurobipy as gp
    pools = source_pools_from_ledger(ledger, elasticities, price_reference=reference_prices)
    records = {}
    audit = []
    for j, t in sorted({(j, t) for _, j, t in market_keys}):
        account = pools[j]
        prices = [pd_vars[r, j, t] for r in account.regions]
        world = pm_vars[j, t]
        # Euler's cost identity gives M <= max(source price)/min(source price).
        # Concavity and the calibrated unit reference give M >= 1.
        lower = min(float(p.LB) for p in prices)
        upper = max(float(p.UB) for p in prices)
        if not 0 < lower <= upper < 1e30:
            raise ValueError(f'Finite positive source price domain required: {(j, t)}')
        mass = model.addVar(lb=1., ub=upper/lower, name=f'ImportMass[{j},{t}]')
        quantity = model.addVar(lb=0., name=f'ImportIndexTotal[{j},{t}]')
        rec = dict(account=account, prices=prices, world=world, mass=mass,
            quantity=quantity, export_rows={}, exports={}, native=native,
            iterate=dict(prices=np.full(len(prices), account.reference_price),
                world=account.reference_price, mass=1.,
                quantity=float(ledger.loc[ledger.commodity.eq(j), 'exports'].sum())))
        if native:
            from gurobipy import nlfunc
            from armington_ces import _native_source_log, _native_ces_log_cost
            logs = [_native_source_log(model, p, account.reference_price) for p in prices]
            lw = _native_source_log(model, world, account.reference_price)
            if len(prices) == 1:
                rec['cprice'] = model.addConstr(world == prices[0], name=f'source_pool_price[{j},{t}]')
                hicks = [1.]
            else:
                power = 1.-account.sigma
                if abs(power) < 1e-8:
                    rec['cprice'] = model.addConstr(lw == gp.quicksum(w*lp for w,lp in zip(account.shares,logs)), name=f'source_pool_price[{j},{t}]')
                else:
                    rec['cprice'] = _native_ces_log_cost(model, index=lw, sources=logs,
                        shares=account.shares, power=power,
                        index_bounds=(math.log(float(world.LB)/account.reference_price),
                                      math.log(float(world.UB)/account.reference_price)),
                        source_bounds=[(math.log(float(p.LB)/account.reference_price),
                                        math.log(float(p.UB)/account.reference_price)) for p in prices],
                        name=f'source_pool_price[{j},{t}]')
                hicks = []; hicks_intervals = []
                price_lower=np.array([float(p.LB) for p in prices])
                price_upper=np.array([float(p.UB) for p in prices])
                for k,(r,w,lp) in enumerate(zip(account.regions,account.shares,logs)):
                    # The cost index and each source price are coupled. For
                    # positive sigma, own Hicks demand decreases with own price
                    # and increases with every other price: opposite corners
                    # give its extrema over the unchanged original price box.
                    corner=price_upper.copy();corner[k]=price_lower[k]
                    hmax=float(account.hicks(corner)[1][k])
                    corner=price_lower.copy();corner[k]=price_upper[k]
                    hmin=float(account.hicks(corner)[1][k])
                    margin=1e-12*max(1.,abs(math.log(hmin)),abs(math.log(hmax)))
                    hlo=math.nextafter(hmin*math.exp(-margin),0.)
                    hhi=min(upper/lower,math.nextafter(hmax*math.exp(margin),math.inf))
                    hicks_intervals.append((hlo,hhi))
                    h = model.addVar(lb=hlo, ub=hhi, name=f'ExportHicks[{r},{j},{t}]')
                    # Expose the affine exponent, as for national Hicks demand.
                    # The combined tree can falsely reject the calibrated
                    # two-country equilibrium when both CES levels have bounds.
                    argument = model.addVar(lb=math.nextafter(math.log(hlo),-math.inf),
                        ub=math.nextafter(math.log(hhi),math.inf),
                        name=f'ExportHicksLogArgument[{r},{j},{t}]')
                    model.addConstr(argument==math.log(w)+account.sigma*(lw-lp),
                        name=f'source_pool_hicks_argument[{r},{j},{t}]')
                    model.addGenConstrNL(h, nlfunc.exp(argument), name=f'source_pool_hicks[{r},{j},{t}]')
                    hicks.append(h)
                mass.UB=min(upper/lower,math.nextafter(math.fsum(v[1] for v in hicks_intervals),math.inf))
            rec['cmass'] = model.addConstr(mass == gp.quicksum(hicks), name=f'source_pool_mass[{j},{t}]')
            rec['hicks'] = dict(zip(account.regions, hicks))
        else:
            rec['cprice'] = model.addConstr(world == gp.quicksum(w*p for w,p in zip(account.shares,prices)), name=f'source_pool_price[{j},{t}]')
            rec['cmass'] = model.addConstr(mass == 1., name=f'source_pool_mass[{j},{t}]')
        records[j,t] = rec
        for r, w in zip(account.regions, account.shares):
            audit.append(dict(region=r, commodity=j, year=t, export_reference_share=w,
                source_substitution_elasticity=account.sigma,
                calibration='reconciled_2020_export_volume',
                source_elasticity='existing_Armington_input_ESUBM',
                trade_cost_benchmark='zero_transport_and_tariff_cost',
                scope='aggregate_world_pool_not_observed_bilateral_routes'))
    return records, pd.DataFrame(audit)


def attach_source_exports(model, state, *, quantity_scale):
    for (j,t), pool in state['source_pools'].items():
        pool['iterate']['quantity'] /= quantity_scale
        weights = dict(zip(pool['account'].regions, pool['account'].shares))
        for (r,c,y), rec in state['records'].items():
            if (c,y) != (j,t): continue
            exp = rec['exports']; pool['exports'][r] = exp
            if pool['native'] and r in pool['hicks']:
                h = pool['hicks'][r]
                if isinstance(h, float):
                    row = model.addConstr(exp == h*pool['quantity'], name=f'source_pool_exports[{r},{j},{t}]')
                else:
                    row = model.addGenConstrNL(exp, h*pool['quantity'], name=f'source_pool_exports[{r},{j},{t}]')
            else:
                row = model.addConstr(exp == weights.get(r,0.)*pool['quantity'], name=f'source_pool_exports[{r},{j},{t}]')
            pool['export_rows'][r] = row
        if not pool['native'] and len(pool['prices']) > 1:
            # These are numerical restoration coordinates, fixed at exact zero
            # except during fallback initialization. Physical accounts stay hard.
            temporary = []
            cost_gap = model.addVar(lb=0., ub=0., name=f'source_pool_iteration_price[{j},{t}]')
            pool['cost_restoration'] = cost_gap
            model.chgCoeff(pool['cprice'], cost_gap, pool['account'].reference_price)
            temporary.append(cost_gap)
            for label, row, unit in [('mass', pool['cmass'], 1.)] + [
                    (f'export_{r}', pool['export_rows'][r], 1.) for r in pool['account'].regions]:
                for side, sign in [('pos', -1.), ('neg', 1.)]:
                    gap = model.addVar(lb=0., ub=0., name=f'source_pool_iteration_{label}_{side}[{j},{t}]')
                    model.chgCoeff(row, gap, sign*unit)
                    temporary.append(gap)
            state.setdefault('source_linearization_slacks', []).extend(temporary)
            state['linearization_slacks'].extend(temporary)


def pool_values(state, value):
    return {key:dict(prices=np.array([value(p) for p in rec['prices']]),
        world=value(rec['world']), mass=value(rec['mass']), quantity=value(rec['quantity']))
        for key,rec in state.get('source_pools',{}).items()}


def attach_import_only_supply_prices(model, state, *, fixed_zero_supply,
                                     active_price_names, output_dir=None):
    """Tie otherwise unidentified supply cross-prices to landed physical cost.

    This identification is independent of optional scarcity/KKT feedback.
    It applies only to actual fixed-zero supply and an import-only origin mix;
    reference-zero accounts that can enter production keep their own price.
    """
    from pathlib import Path
    records = {}
    for key in sorted(fixed_zero_supply):
        rec = state['records'].get(key)
        if (rec is None or rec['pd'].VarName not in active_price_names
                or rec['account'].domestic != 0. or rec['account'].imports <= 0.):
            continue
        pool = rec['source_pool']
        price, imported, mass = rec['pd'], rec['pm'], pool['mass']
        if state.get('native_nonlinear'):
            row = model.addGenConstrNL(price, imported/mass,
                                      name=f'import_only_supply_price{key}')
        else:
            # Exact at the common reference (mass=1). Subsequent tangents and
            # acceptance use the same quotient, independently of scarcity rents.
            row = model.addConstr(price == imported,
                                  name=f'import_only_supply_price{key}')
        records[key] = dict(price=price, imported=imported, mass=mass, row=row)
    state['import_only_supply_prices'] = records
    if output_dir:
        destination = Path(output_dir)/'Diagnostics'
        destination.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([dict(region=k[0],commodity=k[1],year=k[2],
            price_basis='national_import_expenditure_per_physical_tonne',
            reason='fixed_zero_supply_import_only_with_active_supply_cross_price',
            economic_price_feedback='none') for k in records], columns=[
                'region','commodity','year','price_basis','reason','economic_price_feedback']).to_csv(
                    destination/'import_only_supply_price_references.csv',index=False)
    model.update()


def linearize_source_pools(model, state, values, *, cloned=False, initial=False):
    """Linearize origin demand after substituting its explicit cost identity."""
    for key, rec in state.get('source_pools',{}).items():
        at=values[key];p=at['prices'];q=at['quantity'];a=rec['account']
        # At a feasible point Pw=cost(p), so this is the same source equation.
        # During restoration Pw need not yet satisfy that identity. Evaluating
        # shares*(Pw/p)**sigma there can create coefficients above 1e30.
        # Eliminate Pw only inside Hicks demand; retain the price equation and
        # the independent original-equation residual check.
        cost, h=a.hicks(p)
        world=model.getVarByName(rec['world'].VarName) if cloned else rec['world']
        quantity=model.getVarByName(rec['quantity'].VarName) if cloned else rec['quantity']
        prices=[model.getVarByName(v.VarName) if cloned else v for v in rec['prices']]
        cp=model.getConstrByName(rec['cprice'].ConstrName) if cloned else rec['cprice']
        cm=model.getConstrByName(rec['cmass'].ConstrName) if cloned else rec['cmass']
        gap=rec.get('cost_restoration')
        if cloned and gap is not None:gap=model.getVarByName(gap.VarName)
        for price, hi in zip(prices, h): model.chgCoeff(cp,price,-float(hi))
        cp.RHS=cost-float(h@p)
        # cp gives world + reference*gap = cost + h@(prices-p).
        # Reusing that expression implements the full cross-origin Jacobian
        # without a dense price block, even while restoration is nonzero.
        mass_cost=-a.sigma*float(h.sum())/cost
        model.chgCoeff(cm,world,mass_cost)
        if gap is not None:model.chgCoeff(cm,gap,mass_cost*a.reference_price)
        for price, pi, hi in zip(prices,p,h):model.chgCoeff(cm,price,a.sigma*float(hi)/pi)
        cm.RHS=float(h.sum())
        origin_index=dict(zip(a.regions,range(len(a.regions))))
        for r,row in rec['export_rows'].items():
            if r not in origin_index:continue
            i=origin_index[r];con=model.getConstrByName(row.ConstrName) if cloned else row
            model.chgCoeff(con,quantity,-float(h[i]))
            cost_coefficient=0. if initial else -q*a.sigma*float(h[i])/cost
            model.chgCoeff(con,world,cost_coefficient)
            if gap is not None:model.chgCoeff(con,gap,cost_coefficient*a.reference_price)
            model.chgCoeff(con,prices[i],0. if initial else q*a.sigma*float(h[i])/p[i])
            con.RHS=0.
        if not cloned:rec['iterate']=dict(at)
    for key, rec in state.get('import_only_supply_prices', {}).items():
        at = values[key[1:]]
        imported, mass = float(at['world']), float(at['mass'])
        row = model.getConstrByName(rec['row'].ConstrName) if cloned else rec['row']
        pm = model.getVarByName(rec['imported'].VarName) if cloned else rec['imported']
        mv = model.getVarByName(rec['mass'].VarName) if cloned else rec['mass']
        model.chgCoeff(row, pm, -1./mass)
        model.chgCoeff(row, mv, imported/mass**2)
        row.RHS = imported/mass


def source_pool_residuals(state, value):
    maximum=0.;rows=[]
    for (j,t),rec in state.get('source_pools',{}).items():
        a=rec['account'];p=np.array([value(v) for v in rec['prices']]);pw=value(rec['world'])
        cost,_=a.hicks(p);h=np.asarray(a.shares)*np.exp(a.sigma*np.log(pw/p))
        quantity=value(rec['quantity']);mass=value(rec['mass'])
        origin=dict(zip(a.regions,h))
        price_error=abs(pw-cost)/max(cost,1e-8)
        mass_error=abs(mass-h.sum())/max(1.,mass)
        source_error=max((abs(value(v)-origin.get(r,0.)*quantity)/max(abs(value(v)),abs(origin.get(r,0.)*quantity),1e-6)
                          for r,v in rec['exports'].items()),default=0.)
        exports=np.array([value(rec['exports'][r]) for r in a.regions])
        value_error=abs(float(p@exports)-pw*quantity)/max(1e-8,abs(float(p@exports)),abs(pw*quantity))
        maximum=max(maximum,price_error,mass_error,source_error,value_error)
        rows.append(dict(commodity=j,year=t,world_index_price=pw,unit_cost=cost,
            import_mass_factor=mass,source_price_error=price_error,source_mass_error=mass_error,
            source_quantity_error=source_error,trade_value_error=value_error))
    for key, rec in state.get('import_only_supply_prices', {}).items():
        actual = value(rec['price'])
        expected = value(rec['imported'])/value(rec['mass'])
        error = abs(actual-expected)/max(expected, 1e-8)
        maximum = max(maximum, error)
        rows.append(dict(region=key[0],commodity=key[1],year=key[2],
            import_only_supply_price=actual,physical_import_cost=expected,
            import_only_supply_price_error=error))
    return maximum,rows


def update_source_pool_approximation(model,state,damping):
    from ces_proximal_solver import _values,ces_error,linearize_at
    error,_=ces_error(state)
    state['history'].append(dict(iteration=len(state['history']),max_relative_residual=error,
        price_closure='source_ces_pool'))
    if error<=1e-7 and all(abs(v.X)<=1e-9 for v in state.get('linearization_slacks',[])):
        state['converged']=True
        return error
    values=_values(state);damping=state.get('damping_override',min(damping,.3))
    for key,rec in state['records'].items():
        values[key]=tuple(damping*a+(1-damping)*b for a,b in zip(values[key],rec['iterate']))
    for key,rec in state['source_pools'].items():
        current=values['_source_pools'][key];old=rec['iterate']
        values['_source_pools'][key]={k:damping*current[k]+(1-damping)*old[k] for k in current}
    linearize_at(model,state,values)
    bounds=state.setdefault('price_bounds',{})
    for key,rec in state['records'].items():
        var=rec['pd'];center=values[key][0]
        if var.index not in bounds:bounds[var.index]=(var,float(var.LB),float(var.UB))
        _,lower,upper=bounds[var.index];factor=state.get('trust_factor',2.)
        var.LB=max(lower,center/factor);var.UB=min(upper,max(center*factor,lower))
    model.update();model.reset()
    return error
