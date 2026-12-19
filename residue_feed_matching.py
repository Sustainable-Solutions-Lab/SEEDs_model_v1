"""Country feed recourse using domestic harvest, admitted market crops and whole-ration nutrition."""
from config_paths import get_data_path
import gzip
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, diags, vstack
from config_paths import get_input_base

PACKAGE = Path(get_data_path('residue_feed_matching_v1_json_gz'))
REFERENCE_SHA256 = '3e308200580f3b4a54198836def2a9d3007df78cb2608c29fbd6de4ccef789ac'
MASS_ATOL_T = 1e-5
MASS_RTOL = 1e-8


def _closest_optimal_ration(cost, equalities, eq_rhs, inequalities, ub_rhs, lower, upper,
                           bound_tolerance, preferred, optimum, cash_tolerance, label, marginal_lo, marginal_hi, marginal_ub, dual_face=False):
    """Choose a unique herd diet in physical dry tonnes on the attained minimum-cost face."""
    import gurobipy as gp
    visible = np.isfinite(preferred)
    reference = np.where(visible, preferred, optimum)
    sign = np.array(['='] * len(eq_rhs) + ['<'] * len(ub_rhs) + ['='])
    matrix = vstack((equalities, inequalities, csr_matrix(cost[None, :])), format='csr')
    bill = cost.astype(np.longdouble) @ optimum.astype(np.longdouble)
    rhs = np.r_[eq_rhs, ub_rhs, bill]
    shift = np.asarray(rhs - matrix.astype(np.longdouble) @ reference.astype(np.longdouble), float)
    scale = abs(matrix).max(axis=1).toarray().ravel()
    scale[scale == 0.] = 1.
    radius = np.linalg.norm(optimum[visible] - reference[visible])
    lo, hi = lower - reference, upper - reference
    lo[visible] = np.maximum(lo[visible], -radius)
    hi[visible] = np.minimum(hi[visible], radius)
    with gp.Model('nearest_herd_ration_at_same_cost') as model:
        model.Params.OutputFlag = 0
        model.Params.Threads = 1
        model.Params.Method = 2
        model.Params.NumericFocus = 3
        model.Params.BarConvTol = 1e-12
        model.Params.FeasibilityTol = 1e-9
        model.Params.OptimalityTol = 1e-9
        delta = model.addMVar(len(cost), lb=lo, ub=hi)
        model.addMConstr(matrix.multiply((1. / scale)[:, None]).tocsr(), delta, sign, shift / scale)
        distance = delta @ diags(visible.astype(float)) @ delta
        model.setObjective(distance)
        if dual_face:
            model.update()
        else:
            model.optimize()
        if dual_face or model.Status != gp.GRB.OPTIMAL:
            # A nearly parallel cost equality can be numerically singular. On an optimal
            # LP face each strictly priced bound and inequality must hold with equality.
            # Recenter the exact optimal face at the LP's physically audited point.
            # Zero movement is an explicit feasible witness even for binding rows
            # whose attainable floating-point values are a few ulps from their RHS.
            model.remove(model.getConstrs())
            model.update()
            reference = optimum.copy()
            lo,hi=lower-reference,upper-reference
            desired=np.where(visible,preferred-reference,0.)
            lo[visible]=np.maximum(lo[visible],desired[visible]-radius)
            hi[visible]=np.minimum(hi[visible],desired[visible]+radius)
            fixed=((marginal_lo>1e-8) & (abs(optimum-lower)<=bound_tolerance)) | (
                (marginal_hi<-1e-8) & (abs(optimum-upper)<=bound_tolerance))
            lo[fixed]=0.;hi[fixed]=0.
            delta.LB=lo;delta.UB=hi
            signs=sign[:-1].copy()
            strict=abs(marginal_ub)>1e-8
            signs[len(eq_rhs):][strict]='='
            slack=np.maximum(0.,ub_rhs-inequalities@optimum)
            slack[strict]=0.
            b=np.r_[np.zeros(len(eq_rhs)),slack]
            model.addMConstr(matrix[:-1].multiply((1./scale[:-1])[:,None]).tocsr(),delta,signs,b/scale[:-1])
            moved=delta-desired
            model.setObjective(moved@diags(visible.astype(float))@moved)
            model.reset()
            model.Params.Presolve=0
            model.Params.Method=2
            model.optimize()
            if model.Status!=gp.GRB.OPTIMAL:
                model.reset();model.Params.Method=0;model.optimize()
        if model.Status != gp.GRB.OPTIMAL:
            raise ValueError(f'{label}: minimum-distance ration did not converge, Gurobi {model.Status}')
        chosen = reference + delta.X
        zero = visible & (optimum == 0.) & (lower == 0.)
        dust = zero & (chosen > 0.) & (chosen <= np.minimum(bound_tolerance, 1e-7))
        rounded = np.clip(chosen, lower, upper)
        rounded[dust] = 0.
        if dust.any() and abs(cost.astype(np.longdouble) @ (rounded.astype(np.longdouble) - optimum)) > cash_tolerance:
            # Recover the original LP's genuine zero purchases without introducing a
            # fictitious trace feed or moving the monetary optimum by rounding it away.
            lb, ub = delta.LB, delta.UB
            lb[dust] = ub[dust] = -reference[dust]
            delta.LB, delta.UB = lb, ub
            model.reset()
            model.Params.Presolve = 0
            model.Params.Method = 0
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                model.reset()
                model.Params.Method = 2
                model.optimize()
            # A failed numerical refit leaves the original certified QP point in
            # chosen. Its physical and cash rows are checked directly after clipping.
            if model.Status == gp.GRB.OPTIMAL:
                chosen = reference + delta.X
                dust = zero & (chosen > 0.) & (chosen <= np.minimum(bound_tolerance, 1e-7))
        chosen[dust] = 0.
        return chosen


def _solve_ration_stage(cost, equalities, eq_rhs, inequalities, ub_rhs, bounds, mass_unit, label, *,
                        column_units=None, row_units=None, preferred=None, price_objective=False):
    """Return a physically verified point before fixing a lexicographic priority."""
    tol={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9}
    column_units = np.full(len(cost), mass_unit) if column_units is None else column_units
    if row_units is None:
        row_units = np.full(len(eq_rhs), mass_unit), np.full(len(ub_rhs), mass_unit)
    eq_units, ub_units = row_units
    # Near an equal-cost feed mix, a sub-nanodollar marginal over a large herd
    # can change its annual bill beyond the comparison tolerance. Use an exact
    # power-of-two unit for the purchase LP and convert its duals back to USD.
    objective_scale = 65536. if price_objective else 1.
    scaled_cost = cost * (column_units / mass_unit) * objective_scale
    marginal_unit = mass_unit / objective_scale
    def scale_rows(matrix, units):
        return matrix.multiply(column_units / mass_unit).multiply((mass_unit / units)[:, None]).tocsr()
    scaled_eq = scale_rows(equalities, eq_units)
    scaled_ub = scale_rows(inequalities, ub_units)
    lower=np.array([lo for lo,_ in bounds])*column_units
    upper=np.array([np.inf if hi is None else hi for _,hi in bounds])*column_units
    bound_tolerance = np.where(column_units < mass_unit, np.minimum(MASS_ATOL_T,1e-9*column_units), MASS_ATOL_T)
    def verified(physical):
        point=np.clip(physical,lower,upper)
        if not np.allclose(physical,point,atol=bound_tolerance,rtol=1e-11):
            return None, 'violates input or purchase bounds'
        for name,mat,rhs,units in (('equality',equalities,eq_rhs,eq_units),('upper',inequalities,ub_rhs,ub_units)):
            residual=mat@point-rhs
            violation=abs(residual) if name=='equality' else residual
            abs_tolerance = np.where(units < mass_unit, np.minimum(MASS_ATOL_T,1e-9*units), MASS_ATOL_T)
            tolerance=abs_tolerance+1e-9*(abs(mat)@point+abs(rhs))
            bad=np.flatnonzero(violation>tolerance)
            if bad.size:
                i=bad[np.argmax(violation[bad]/tolerance[bad])]
                return None, f'{name} row {i}, residual {violation[i]:.9g}, tolerance {tolerance[i]:.9g}'
        return point, None

    failures=[]
    attempts = [('highs', True, False), ('highs-ipm', False, False), ('highs-ds', False, False)]
    if price_objective:
        attempts.extend([('highs-ds', False, True), ('gurobi-dual', False, True)])
    for method, presolve, physical_units in attempts:
        if physical_units:
            # Avoid rounding twice through the national mass unit on purchase retries.
            scaled_eq = equalities.multiply(column_units).multiply((1. / eq_units)[:, None]).tocsr()
            scaled_ub = inequalities.multiply(column_units).multiply((1. / ub_units)[:, None]).tocsr()
        if method == 'gurobi-dual':
            # Degenerate purchases in Rwanda and Italy can leave all HiGHS methods
            # without a certified optimum. Solve the same national LP and recover
            # its simplex duals for selecting an equally cheap diet.
            import gurobipy as gp
            with gp.Model('national_feed_purchase') as model:
                model.Params.OutputFlag = 0
                model.Params.Threads = 1
                model.Params.Method = 1
                model.Params.NumericFocus = 3
                model.Params.FeasibilityTol = 1e-9
                model.Params.OptimalityTol = 1e-9
                variables = model.addMVar(len(cost), lb=lower/column_units, ub=upper/column_units, obj=scaled_cost)
                model.addMConstr(scaled_eq, variables, '=', eq_rhs/eq_units)
                upper_rows = model.addMConstr(scaled_ub, variables, '<', ub_rhs/ub_units)
                model.optimize()
                if model.Status != gp.GRB.OPTIMAL:
                    failures.append(f'{method}: solver status {model.Status}')
                    continue
                scaled_solution = variables.X
                reduced_cost = variables.RC
                marginal_lo = np.maximum(0., reduced_cost)
                marginal_hi = np.minimum(0., reduced_cost)
                marginal_ub = upper_rows.Pi
        else:
            result=linprog(scaled_cost,A_eq=scaled_eq,b_eq=eq_rhs/eq_units,A_ub=scaled_ub,b_ub=ub_rhs/ub_units,
                           bounds=bounds,method=method,options=dict(tol,presolve=presolve))
            if not result.success:
                failures.append(f'{method}: {result.message}')
                continue
            scaled_solution = result.x
            marginal_lo, marginal_hi = result.lower.marginals, result.upper.marginals
            marginal_ub = result.ineqlin.marginals
        if physical_units:
            method += '+direct_physical_units'
        optimum, error = verified(scaled_solution*column_units)
        if error is not None:
            failures.append(f'{method}: {error}')
            continue
        if preferred is not None and np.isfinite(preferred).any():
            # Keep the current diet if it is still feasible and cost-optimal.
            # Source and unmet variables retain the new LP's certified allocation.
            trial = np.where(np.isfinite(preferred), preferred, optimum)
            kept, error = verified(trial)
            cash_tolerance = max(1e-6, 16. * np.spacing(abs(cost @ optimum)))
            if error is None and abs(cost.astype(np.longdouble) @ (kept.astype(np.longdouble) - optimum)) <= cash_tolerance:
                return kept, method+'+retained_optimum'
            # Retry the same certified LP optimum if the first QP's reported optimum fails original validation.
            for dual_face in (False, True):
                candidate = _closest_optimal_ration(cost, equalities, eq_rhs, inequalities, ub_rhs, lower, upper,
                                                    bound_tolerance, preferred, optimum, cash_tolerance, label,
                                                    marginal_lo*marginal_unit/column_units,
                                                    marginal_hi*marginal_unit/column_units,
                                                    marginal_ub*marginal_unit/ub_units, dual_face=dual_face)
                checked, error = verified(candidate)
                if error:
                    # Preserve a small herd's exactly agreed physical level when both its
                    # preferred ration and the independently certified cost optimum use it.
                    agreed = (column_units < mass_unit) & np.isfinite(preferred) & (preferred == optimum)
                    if np.any(agreed):
                        restored = candidate.copy()
                        restored[agreed] = optimum[agreed]
                        restored_checked, restored_error = verified(restored)
                        if restored_error is None:
                            checked, error = restored_checked, None
                if error and error.startswith('equality row ') and np.any(eq_units < mass_unit):
                    # Retain the minimum-distance choice. Restore the equalities of
                    # small herds directly on their already active feed coordinates.
                    adjusted = np.clip(candidate, lower, upper)
                    incident = (equalities[eq_units < mass_unit].getnnz(axis=0) > 0)
                    interior = incident & (adjusted > lower + bound_tolerance) & (adjusted < upper - bound_tolerance)
                    affected = equalities[:, interior].getnnz(axis=1) > 0
                    if affected.any():
                        block = equalities[affected][:, interior].toarray()
                        error_at_start = (eq_rhs[affected].astype(np.longdouble)
                                          - equalities[affected].astype(np.longdouble) @ adjusted.astype(np.longdouble))
                        norm = np.linalg.norm(block, axis=1)
                        delta = np.linalg.lstsq(block / norm[:, None], np.asarray(error_at_start, float) / norm, rcond=None)[0]
                        if np.all(abs(delta) <= 1e-9 + 1e-11 * abs(adjusted[interior])):
                            adjusted[interior] += delta
                            checked, error = verified(adjusted)
                restored_small_herd = False
                if error and dual_face:
                    # The distance QP works in tonnes. Restore the certified LP choice
                    # for herds smaller than its absolute mass precision, then recheck
                    # every national nutrition, resource and cost constraint.
                    tiny = column_units < MASS_ATOL_T
                    if tiny.any():
                        recovered = candidate.copy()
                        recovered[tiny] = optimum[tiny]
                        checked, error = verified(recovered)
                        restored_small_herd = error is None
                if error is None and abs(cost.astype(np.longdouble) @ (checked.astype(np.longdouble) - optimum)) > cash_tolerance:
                    # Reconcile the QP solution with the certified LP bill at physical precision.
                    # Keep genuine zero/upper bounds and all shared active nutrient/resource rows.
                    interior = (checked > lower + bound_tolerance) & (checked < upper - bound_tolerance)
                    tight_tolerance = MASS_ATOL_T + 1e-9 * abs(ub_rhs)
                    tight = (abs(inequalities @ checked - ub_rhs) <= tight_tolerance) & (
                        abs(inequalities @ optimum - ub_rhs) <= tight_tolerance)
                    surface = vstack((equalities, inequalities[tight], csr_matrix(cost[None,:])), format='csr')
                    active = surface[:,interior].toarray()
                    norms = np.linalg.norm(active,axis=1)
                    rows = norms>0.
                    displacement = checked.astype(np.longdouble)-optimum
                    target = -np.asarray(surface[rows].astype(np.longdouble) @ displacement,float)/norms[rows]
                    correction = np.linalg.lstsq(active[rows]/norms[rows,None],target,rcond=None)[0]
                    if np.any(abs(correction)>bound_tolerance[interior]+1e-9*abs(checked[interior])):
                        if not dual_face:
                            continue
                        # Both endpoints meet the physical constraints. Keep the largest
                        # admissible part of the move toward the closest-ration solution
                        # at the actual LP-optimal bill.
                        low, high = 0., 1.
                        kept = optimum
                        for _ in range(53):
                            fraction = (low + high) / 2.
                            mixed, issue = verified(optimum + fraction * (checked - optimum))
                            if issue is None and abs(cost.astype(np.longdouble) @ (mixed.astype(np.longdouble)-optimum)) <= cash_tolerance:
                                low, kept = fraction, mixed
                            else:
                                high = fraction
                        return kept, method+f'+cost_certified_segment_{low:.10g}'
                    reconciled=checked.copy()
                    reconciled[interior]+=correction
                    checked,error=verified(reconciled)
                    if dual_face and error is None:
                        # Reconcile the remaining bill on already-purchased feeds, then recheck every physical row.
                        bill_error = cost.astype(np.longdouble) @ (checked.astype(np.longdouble) - optimum)
                        paid = (cost > 0.) & (checked > lower + bound_tolerance) & (checked < upper - bound_tolerance)
                        if abs(bill_error) > cash_tolerance and paid.any():
                            prices = cost[paid]
                            delta = -float(bill_error) * prices / (prices @ prices)
                            precision = np.minimum(bound_tolerance[paid] + 1e-9 * abs(checked[paid]),
                                                   1e-9 + 1e-11 * abs(checked[paid]))
                            if np.any(abs(delta) > precision):
                                # Share the cash correction across the actual precision of each
                                # purchased feed, including the smallest herds.
                                delta = -float(bill_error) * precision / (prices @ precision)
                            if np.all(abs(delta) <= precision):
                                corrected = checked.copy()
                                corrected[paid] += delta
                                checked, error = verified(corrected)

                if error or abs(cost.astype(np.longdouble) @ (checked.astype(np.longdouble) - optimum)) > cash_tolerance:
                    if not dual_face:
                        continue
                    if error is None:
                        gap = float(cost.astype(np.longdouble) @ (checked.astype(np.longdouble) - optimum))
                        error = f'purchase bill differs by {gap:.9g} USD2017 (tolerance {cash_tolerance:.9g})'
                    failures.append(f'{method}: {error}')
                    break
                if restored_small_herd:
                    return checked, method+'+cost_certified_small_herd'
                return checked, method+'+closest_cost_optimum'
            continue
        return optimum,method
    raise ValueError(f'Country ration LP failed at {label}: '+ ' | '.join(failures))


@lru_cache(maxsize=2)
def load_reference(package_hash, feed_sources_hash=None):
    raw = PACKAGE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != package_hash:
        raise ValueError('Residue feed reference differs from its configuration fingerprint')
    data = json.loads(gzip.decompress(raw))
    if data['schema'] != 1 or data['reference_year'] != 2020:
        raise ValueError('Unsupported residue feed reference')
    if feed_sources_hash is not None and data['feed_sources_sha256'] != feed_sources_hash:
        raise ValueError('Active feed_sources.csv differs from the nutrient and ration reference')
    return {(h['country'],h['animal']):h for h in data['accounts']}


def market_snapshot(model, point=None):
    """Take quantities and actual BIO removals from the same solver point, in physical tonnes."""
    import gurobipy as gp
    from market_resource_prices import resource_quote_units
    from response_diagnostics import original_variable_bounds
    from trade_source_ces import nested_physical_mix
    cache = model._nzf_cache
    land = cache['land_accounting_options']
    contract = land['nonmarket_feed']
    scale = cache['qty_scale']
    values = point if point is not None else dict(zip(model.VarName,model.X))
    def value(expr):
        if isinstance(expr,gp.LinExpr):
            return expr.getConstant()+sum(expr.getCoeff(i)*values[expr.getVar(i).VarName] for i in range(expr.size()))
        return values[expr.VarName] if isinstance(expr,gp.Var) else float(expr)
    historical_end = cache['hist_end_year']
    quantities = {key:max(0.,value(v)*scale) for key,v in cache['Qs'].items()
                  if key[2]>historical_end and isinstance(v,gp.Var)}
    basis = contract.get('residue_feed_price_basis', 'market_usd2017')
    if basis not in {'market_usd2017', 'reference_usd2017'}:
        raise ValueError(f'Unknown residue feed purchase price basis: {basis}')
    candidates = contract.get('ration_purchase_candidates')
    if candidates is None:
        accounts = load_reference(REFERENCE_SHA256)
        candidates = {(country, crop) for (country, _), herd in accounts.items() for crop, _, _ in herd['crops']}
    years = sorted({t for _, _, t in quantities})
    dollar_ref = land['resource_cost_price_reference_usd2017']
    native_ref = land['resource_cost_price_reference_p0']
    commodity_refs = cache.get('price_ref_by_comm') or native_ref
    eligible = sorted(set(map(tuple, candidates)))
    crops = {crop for _, crop in eligible}
    units = resource_quote_units({crop: commodity_refs[crop] for crop in crops}, dollar_ref,
                                 native_ref, cache['use_relative_price'])
    markets = (cache.get('armington_ces') or {}).get('records')
    market_bounds = original_variable_bounds(model)
    prices, price_audit = {}, []
    for country, crop in eligible:
        for year in years:
            key = country, crop, year
            row = dict(country=country, crop=crop, year=year, price_basis=basis,
                       reference_usd2017_per_wet_t=dollar_ref[crop], usd2017_per_quote_unit=units[crop])
            price_audit.append(row)
            demand = cache['Qd'].get(key)
            # Land selection temporarily fixes all variables at their current
            # quantities. A zero purchase in that solution can grow next round.
            if not isinstance(demand, gp.Var) or market_bounds.get(demand.index, (0., demand.UB))[1] <= 0:
                row['pricing_source'] = 'no_active_domestic_demand_account'
                continue
            if markets is not None and key not in markets:
                row['pricing_source'] = 'no_calibrated_domestic_purchase_market'
                continue
            if basis == 'reference_usd2017':
                price = dollar_ref[crop]
                row['pricing_source'] = 'commodity_base_year_price'
            elif markets is None:
                quote = value(cache['Pc'][key])
                price = quote * units[crop]
                row.update(pricing_source='domestic_physical_quote', domestic_quote=quote)
            else:
                rec = markets[key]
                domestic, imported = value(rec['pd']), value(rec['pm'])
                pool = rec.get('source_pool')
                mass = value(pool['mass']) if pool is not None else 1.
                if not np.isfinite([domestic, imported, mass]).all() or min(domestic, imported) < 0. or mass <= 0.:
                    raise ValueError(f'Invalid purchase price or physical import mass for {key}: {(domestic, imported, mass)}')
                index_price, import_share, index_per_t = nested_physical_mix(rec['account'], domestic, imported, mass)
                price = index_price * index_per_t * units[crop]
                row.update(pricing_source='cleared_domestic_import_mix', domestic_quote=domestic, import_quote=imported,
                           import_mass_factor=mass, ces_unit_cost=index_price, ces_units_per_wet_t=index_per_t,
                           physical_import_share=import_share)
            if not np.isfinite(price) or price < 0.:
                raise ValueError(f'Invalid {basis} wet-tonne purchase price for {key}: {price}')
            prices[key] = price
            row['price_usd2017_per_wet_t'] = price
    origins = defaultdict(lambda:defaultdict(float))
    joint = defaultdict(dict)
    country_years = {(r,t) for r,_,t in quantities}
    supply = defaultdict(list)
    for s in contract['supply']:
        if s['kind']=='crop_residue' and s.get('feed_eligible',True):
            supply[s['region']].append(s)
    for r,t in sorted(country_years):
        for s in supply[r]:
            pool = s['pool']
            group = contract.get('nonmarket_quality_aliases',{}).get((r,'crop_residue',pool),pool)
            parent = s.get('resource_parent_commodity',s['parent_commodity'])
            factor = contract.get('future_resource_supply_factors',{}).get((r,t,'crop_residue',pool),1.)
            harvest = s['exogenous_kg']
            if s['parent_commodity']!='__exogenous__' and s['kg_dm_per_t']>0.:
                harvest += s['kg_dm_per_t']*quantities[r,s['parent_commodity'],t]
            origins[r,t][pool,group,parent] += (factor*harvest-s['other_uses_kg'])/1000.
    joint_state = cache.get('joint_residue_state',{})
    for (r,t,parent),s in joint_state.items():
        if t<=historical_end:
            continue
        limit = s['limit']
        gross = value(s['gross_kg'])
        joint[r,t][parent] = (gross*limit.removal_fraction-value(s['competing_kg'])-value(s['energy_kg']))/1000.
    for (r,t),sources in origins.items():
        for pool,group,parent in sources:
            if parent not in joint[r,t]:
                withdrawal = contract.get('energy_withdrawals_kg',{}).get((r,t,'crop_residue',pool),0.)
                sources[pool,group,parent] -= withdrawal/1000.
    return dict(quantities=quantities,prices=prices,price_audit=price_audit,origins=dict(origins),joint=dict(joint),
                aliases=contract.get('nonmarket_quality_aliases',{}))


@dataclass
class FeedPlan:
    # Per tonne of livestock output for product herds, physical tonnes for background herds.
    removal: dict
    purchases: dict
    dm_change: dict
    unmet: list
    source_checks: list

    def change(self, other, state, accounts):
        largest=0.
        for left,right in ((self.removal,other.removal),(self.purchases,other.purchases)):
            for key in left.keys()|right.keys():
                r,a,t,_=key
                activity = 1. if accounts[r,a]['activity']=='background' else state['quantities'][r,a,t]
                x=left.get(key,0.)*activity
                y=right.get(key,0.)*activity
                largest=max(largest,abs(x-y)/(MASS_ATOL_T+MASS_RTOL*max(abs(x),abs(y))))
        return largest


def read_ration_start(path, fingerprint, order, original, accounts):
    """Read a numerical diet for this original market and reconstruct its dry matter."""
    entry = json.loads(gzip.decompress(Path(path).read_bytes()))
    if (entry['format'] != 1 or entry['reference'] != REFERENCE_SHA256
            or entry['fingerprint'] != fingerprint or entry['variable_order'] != order):
        raise ValueError(f'Ration start does not match market {fingerprint} and its feed reference: {path}')
    plan = FeedPlan({}, {}, {}, [], [])
    for column in ('removal','purchases'):
        target = getattr(plan,column)
        for r,a,t,item,amount in entry[column]:
            key = r,a,t,item
            if key in target or not np.isfinite(amount) or amount < 0.:
                raise ValueError(f'Invalid {column} in starting ration for {key}: {amount}')
            herd = accounts[r,a]
            if column == 'removal':
                kg = (original['background_residue_by_herd'][key] if herd['activity']=='background'
                      else original['coefficients'][r,a,t,'crop_residue',item])
                if amount*1000. > kg + 1e-9*max(1.,kg):
                    raise ValueError(f'Starting ration replaces more than the recorded straw for {key}')
                dry_matter = -amount
            else:
                fraction = next((dm for crop,dm,_ in herd['crops'] if crop==item),None)
                if fraction is None:
                    raise ValueError(f'Starting ration uses an unadmitted feed crop for {key}')
                dry_matter = fraction*amount
            target[key] = amount
            plan.dm_change[r,a,t] = plan.dm_change.get((r,a,t),0.) + dry_matter
    return plan


def match_feed(original, state, accounts, applied=None):
    """Maximize usable local straw, then minimize the cost of additional crop purchases."""
    plan=_match_feed(original,state,accounts,applied)
    unresolved={(row['country'],row['year']) for row in plan.unmet if row['unmatched_tdm']>MASS_ATOL_T}
    if not unresolved:
        return plan
    expanded=_match_feed(original,state,accounts,applied,companions=unresolved)
    def unmatched(plan):
        totals=defaultdict(float)
        for row in plan.unmet:
            totals[row['country'],row['year']]+=row['unmatched_tdm']
        return totals
    before,after=unmatched(plan),unmatched(expanded)
    selected={k for k in unresolved if before[k]-after[k]>MASS_ATOL_T}
    if selected:
        for field in ('removal','purchases','dm_change'):
            original_rows=getattr(plan,field)
            for key in list(original_rows):
                if (key[0],key[2]) in selected:
                    del original_rows[key]
            original_rows.update({k:v for k,v in getattr(expanded,field).items() if (k[0],k[2]) in selected})
        for field in ('unmet','source_checks'):
            kept=[r for r in getattr(plan,field) if (r['country'],r['year']) not in selected]
            kept.extend(r for r in getattr(expanded,field) if (r['country'],r['year']) in selected)
            setattr(plan,field,kept)
    return plan


def _match_feed(original, state, accounts, applied, companions=None):
    activities=state['quantities']
    need=defaultdict(lambda:defaultdict(float))
    for (r,a,t,kind,p),coef in original['coefficients'].items():
        if kind=='crop_residue' and (r,a,t) in activities:
            need[r,t][a,p] += coef*activities[r,a,t]/1000.
    for (r,a,t,p),kg in original['background_residue_by_herd'].items():
        if (r,t) in state['origins']:
            need[r,t][a,p] += kg/1000.
    plan=FeedPlan({}, {}, {}, [], [])
    for (r,t),amounts in need.items():
        if companions is not None and (r,t) not in companions:
            continue
        sources=state['origins'][r,t]
        joint=state['joint'].get((r,t),{})
        group=lambda p:state['aliases'].get((r,'crop_residue',p),p)
        target=defaultdict(float)
        for (a,p),v in amounts.items():
            target[group(p)] += v
        caps=defaultdict(float)
        parents=defaultdict(set)
        buckets=defaultdict(float)
        for (p,g,parent),v in sources.items():
            buckets[g,parent]+=max(0.,v)
            parents[parent].add(g)
        for (g,parent),v in buckets.items():
            caps[g]+=min(v,max(0.,joint[parent])) if parent in joint else v
        shared = {g for parent, gs in parents.items() if parent in joint and len(gs)>1 for g in gs}
        short={g for g,v in target.items() if v>caps[g]+MASS_ATOL_T+MASS_RTOL*v}
        short |= shared & set(target)
        if not short:
            continue
        if companions is not None:
            # Two residues may have to be replaced together to preserve the full ration's nutrients.
            short.update(g for g,v in target.items() if v>0.)

        # Only the origins competing for a shared parent and the affected diets need enter this LP.
        variable=[]; limits=[]; costs=[]; by_group=defaultdict(dict); by_parent=defaultdict(dict)
        nutrition=defaultdict(list); deficit=[]; removed=[]; dmi={}; requirements={}
        def new(key, upper=None, cost=0.):
            k=len(variable)
            variable.append(key); limits.append((0.,upper)); costs.append(cost)
            return k
        for (p,g,parent),cap in sources.items():
            if g not in short or g not in shared:
                continue
            k=new(('origin',p,g,parent),max(0.,cap))
            by_group[g][k]=1.
            if parent in joint:by_parent[parent][k]=1.
        for g in sorted(short):
            k=new(('unmatched',g),target[g])
            by_group[g][k]=1.
            deficit.append(k)
        by_animal=defaultdict(dict)
        for (a,p),v in amounts.items():
            if v>0.:by_animal[a][p]=v
        for a, original_straw in by_animal.items():
            h=accounts.get((r,a))
            if h is None:continue
            crops=[(c,dm,grade) for c,dm,grade in h['crops'] if (r,c,t) in state['prices']]
            affected=[(p,base,grade) for p,base,grade in h['straw'] if group(p) in short and p in original_straw]
            if not affected or not crops:continue
            base_mass=sum(x[1] for x in h['straw'])
            current=sum(original_straw.get(p,0.) for p,_,_ in h['straw'])
            dm_scale=current/base_mass
            # All sources for this herd must correspond to the same nutrition reference.
            if any(abs(original_straw.get(p,0.)-base*dm_scale)>MASS_ATOL_T+MASS_RTOL*current for p,base,_ in h['straw']):
                raise ValueError(f'Scenario ration differs from released nutrient reference: {r}/{a}/{t}')
            dmi[a]=dm_scale*h['dm_kg']
            requirements[a]=h
            for p,base,grade in affected:
                k=new(('removed',a,p),original_straw[p])
                by_group[group(p)][k]=1.
                nutrition[a].append((k,-1.,np.asarray(grade)))
                removed.append(k)
            for c,dm,grade in crops:
                k=new(('crop',a,c,dm),cost=state['prices'][r,c,t]/dm)
                nutrition[a].append((k,1.,np.asarray(grade)))
        n=len(variable)
        eq=[]; eq_rhs=[]; ub=[]; ub_rhs=[]
        for g,line in by_group.items():
            if companions is not None and g not in shared:
                # Extra removal may cover a nutritional constraint even when this pool has local supply.
                # The next objective limits that displacement to the minimum needed.
                ub.append({i:-v for i,v in line.items()})
                ub_rhs.append(-max(0.,target[g]-caps[g]))
            else:
                eq.append(line);eq_rhs.append(target[g] if g in shared else max(0.,target[g]-caps[g]))
        for parent,line in by_parent.items():
            ub.append(line);ub_rhs.append(max(0.,joint[parent]))
        herd_rows = []
        for a, entries in nutrition.items():
            first_eq, first_ub = len(eq), len(ub)
            h=requirements[a]; names=h['nutrients']; base=np.asarray(h['mean'])
            by_mass={i:s for i,s,v in entries}
            ub.append(by_mass);ub_rhs.append(0.)  # intake cannot exceed the original ration
            equal=['protein_monogastric','pig_ME'] if h['species']=='Pigs' else ['protein','gross_energy']
            for nutrient in equal:
                k=names.index(nutrient)
                eq.append({i:s*v[k] for i,s,v in entries});eq_rhs.append(0.)
            if h['species']!='Pigs':
                k=names.index('digestible_energy')
                ub.append({i:-s*v[k] for i,s,v in entries});ub_rhs.append(0.)
            for nut,lo,hi in h['bounds']:
                k=names.index(nut)
                for sign,bound in ((-1.,lo),(1.,hi)):
                    ub.append({i:sign*s*(v[k]-bound) for i,s,v in entries})
                    margin=sign*(bound-base[k])
                    if -32*np.finfo(float).eps*max(1.,abs(bound))<=margin<0.:
                        margin=0.
                    ub_rhs.append(margin*dmi[a])
            herd_rows.append((a, slice(first_eq,len(eq)), slice(first_ub,len(ub))))
        def matrix(rows):
            rr=[];cc=[];dd=[]
            for j,row in enumerate(rows):
                for i,v in row.items():
                    if v:rr.append(j);cc.append(i);dd.append(v)
            return csr_matrix((dd,(rr,cc)),shape=(len(rows),n))
        # Unmatched straw is a diagnostic for this trial point. The market retains
        # that quantity as a hard local demand until production or trade adjusts.
        # First consume every usable local tonne. Only the remaining deficit may
        # be replaced, even if discarding more of another straw would lower cost.
        shared_shortfall=[k for g in sorted(shared & short) for k in by_group[g] if variable[k][0]!='origin']
        priorities=([deficit,removed] if companions is not None else
                    ([shared_shortfall] if shared_shortfall else [])+[deficit])
        # Scale China's national tonnage and the smallest herds in the same LP.
        # The final residual checks below always use the original physical units.
        mass_unit=max(1.,max(target[g] for g in short)/100000.)
        # At tiny positive livestock output, national tonnes can be below solver
        # precision even when the implied per-unit ration violates intake limits.
        # Express each such herd's changes as fractions of its own dry-matter
        # intake while preserving physical national balances and objective costs.
        units = np.full(n,mass_unit)
        eq_units = np.full(len(eq),mass_unit)
        ub_units = np.full(len(ub),mass_unit)
        for herd, eq_rows, ub_rows in herd_rows:
            unit = min(mass_unit,dmi[herd])
            units[[i for i,_,_ in nutrition[herd]]] = unit
            eq_units[eq_rows] = unit
            ub_units[ub_rows] = unit
        lp_bounds=[(0.,None if hi is None else hi/units[i]) for i,(_,hi) in enumerate(limits)]
        preferred = None
        if applied is not None:
            preferred = np.full(n,np.nan)
            for k,key in enumerate(variable):
                if key[0] not in ('removed','crop'):
                    continue
                a,p=key[1:3]
                activity = 1. if requirements[a]['activity']=='background' else activities[r,a,t]
                if key[0]=='removed':
                    preferred[k]=applied.removal.get((r,a,t,p),0.)*activity
                else:
                    preferred[k]=applied.purchases.get((r,a,t,p),0.)*activity*key[3]
        methods=[]
        for stage,objective in enumerate(priorities+[None],1):
            c=np.asarray(costs) if objective is None else np.zeros(n)
            if objective is not None:c[objective]=1.
            solution,method=_solve_ration_stage(c,matrix(eq),np.asarray(eq_rhs),matrix(ub),
                np.asarray(ub_rhs),lp_bounds,mass_unit,f'{r}/{t} priority {stage}',
                column_units=units,row_units=(eq_units,ub_units),
                preferred=preferred if objective is None else None, price_objective=objective is None)
            methods.append(method)
            if objective is not None:
                optimum=float(c@solution)
                if optimum==0.:
                    for k in objective:lp_bounds[k]=(0.,0.)
                else:
                    ub.append(dict.fromkeys(objective,1.));ub_rhs.append(optimum+1e-7+2e-12*optimum)
                    ub_units=np.append(ub_units,mass_unit)
        for key,x in zip(variable,solution):
            if x<=0.:continue
            if key[0]=='unmatched':
                plan.unmet.append(dict(country=r,year=t,quality_pool=key[1],unmatched_tdm=x))
            if key[0] not in {'removed','crop'}:continue
            a,p=key[1:3]
            act=1. if requirements[a]['activity']=='background' else activities[r,a,t]
            key_out=(r,a,t,p)
            if key[0]=='removed':
                plan.removal[key_out]=x/act
                plan.dm_change[r,a,t]=plan.dm_change.get((r,a,t),0.)-x/act
            else:
                plan.purchases[key_out]=x/key[3]/act
                plan.dm_change[r,a,t]=plan.dm_change.get((r,a,t),0.)+x/act
        plan.source_checks.append(dict(country=r,year=t,quality_pools=len(short),stage_methods='|'.join(methods)+('|necessary_companion' if companions is not None else ''),
            straw_removed_tdm=float(solution[removed].sum()),unmatched_tdm=float(solution[deficit].sum())))
    return plan


def apply_plan(plan, original, base_crop, base_background, accounts):
    contract=dict(original)
    contract['coefficients']=dict(original['coefficients'])
    contract['background']=dict(original['background'])
    crops=dict(base_crop)
    background=dict(base_background)
    for (r,a,t,p),v in plan.removal.items():
        if accounts[r,a]['activity']=='background':
            key=r,t,'crop_residue',p
            contract['background'][key]=max(0.,contract['background'][key]-v*1000.)
        else:
            key=r,a,t,'crop_residue',p
            contract['coefficients'][key]=max(0.,contract['coefficients'][key]-v*1000.)
    for (r,a,t,c),v in plan.purchases.items():
        if accounts[r,a]['activity']=='background':
            key=r,c,t
            background[key]=background.get(key,0.)+v
        else:
            key=r,c,a,t
            crops[key]=crops.get(key,0.)+v
    return contract,crops,background


def _market_purchase_tonnes(plan, snapshot, accounts):
    totals = defaultdict(float)
    for (country, herd, year, crop), rate in plan.purchases.items():
        activity = 1. if accounts[country, herd]['activity'] == 'background' else snapshot['quantities'][country, herd, year]
        totals[country, crop, year] += rate * activity
    return totals


def _price_feedback_trial(original, snapshot, accounts, applied, proposed, previous, purchased, groups=None):
    """Use two cleared price observations to choose the next feasible trial ration.

    Both endpoints are optimized at this market's herd, local straw and nutrient
    requirements. Only the trial uses a local estimate of each crop's price change.
    The final acceptance always uses the unadjusted prices from its own market.
    """
    prior_prices, prior_purchases = previous
    prices = snapshot['prices']
    slopes = {}
    for key in prices.keys() & prior_prices.keys():
        quantity = purchased.get(key, 0.)
        before = prior_purchases.get(key, 0.)
        if abs(quantity-before) > MASS_ATOL_T + MASS_RTOL*max(quantity, before):
            slope = (prices[key]-prior_prices[key])/(quantity-before)
            if slope > 0.:
                slopes[key] = slope
    if not slopes:
        return proposed, {}
    # Compare both prices on the identical set of currently available purchases.
    former = {key: prior_prices.get(key, price) for key, price in prices.items()}
    alternate_state = {**snapshot, 'prices': former}
    if groups is not None:
        alternate_state['origins'] = {key: value for key, value in snapshot['origins'].items() if key in groups}
        alternate_state['quantities'] = {key: amount for key, amount in snapshot['quantities'].items()
                                         if (key[0], key[2]) in groups}
    alternate = match_feed(original, alternate_state, accounts, applied=applied)
    candidate = _market_purchase_tonnes(proposed, snapshot, accounts)
    other = _market_purchase_tonnes(alternate, snapshot, accounts)
    # Along the segment q = proposed + t*(alternate-proposed), minimize the
    # integral of the local inverse supply prices. Its derivative is affine in t.
    directions = defaultdict(list)
    missing_quote = set()
    for key in sorted(candidate.keys() | other.keys()):
        diff = other.get(key, 0.) - candidate.get(key, 0.)
        if diff == 0.:
            continue
        country, _, year = key
        if groups is not None and (country, year) not in groups:
            continue
        if key not in prior_prices:
            missing_quote.add((country, year))
            continue
        slope = slopes.get(key, 0.)
        predicted_price = prices[key] + slope*(candidate.get(key, 0.)-purchased.get(key, 0.))
        observed_move = purchased.get(key, 0.) - prior_purchases.get(key, 0.)
        directions[country, year].append((prices[key]*diff, former[key]*diff, predicted_price*diff,
                                         slope*diff*diff, observed_move*diff))
    unresolved = {(row['country'], row['year']) for plan in (alternate, proposed)
                  for row in plan.unmet if row['unmatched_tdm'] > MASS_ATOL_T}
    companion_groups = [{(row['country'],row['year']) for row in plan.source_checks
                         if 'necessary_companion' in row['stage_methods']} for plan in (alternate, proposed)]
    unresolved.update(companion_groups[0] ^ companion_groups[1])
    unresolved.update(missing_quote)
    weights = {}
    for group, direction in directions.items():
        current_bill, old_bill, derivative, curvature, alignment = map(math.fsum, zip(*direction))
        if group not in unresolved and current_bill > 0. and old_bill < 0. and curvature > 0.:
            weight = min(1., max(0., -derivative/curvature))
            if weight in (0., 1.) and alignment > 0.:
                # Both markets preferred opposite endpoints and purchased quantities
                # moved in that direction. A one-sided price slope can extrapolate
                # outside the current feasible recipes when herd and harvest change.
                # Interpolate the measured bill differences across that bracket.
                weight = -old_bill/(current_bill-old_bill)
            if weight > 0.:
                weights[group] = weight
    if not weights:
        return proposed, {}
    trial = FeedPlan({}, {}, {}, [], [])
    for field in ('removal', 'purchases', 'dm_change'):
        first, second = getattr(proposed, field), getattr(alternate, field)
        combined = getattr(trial, field)
        for key in first.keys() | second.keys():
            weight = weights.get((key[0], key[2]), 0.)
            value = (1.-weight)*first.get(key, 0.) + weight*second.get(key, 0.)
            if value != 0.:
                combined[key] = value
    return trial, weights


def _historical_price_trial(original, snapshot, accounts, applied, proposed, history, purchased):
    """Keep the nearest cleared opposing quote for each open country/year recipe."""
    target = _market_purchase_tonnes(proposed, snapshot, accounts)
    remaining = {(key[0], key[2]) for key in target.keys() | purchased.keys()
                 if abs(target.get(key, 0.) - purchased.get(key, 0.)) >
                 MASS_ATOL_T + MASS_RTOL * max(target.get(key, 0.), purchased.get(key, 0.))}
    selected = proposed
    sources = {}
    for step, prior_prices, prior_purchases in reversed(history):
        if not remaining:
            break
        trial, weights = _price_feedback_trial(original, snapshot, accounts, applied, proposed,
                                              (prior_prices, prior_purchases), purchased, remaining)
        if not weights:
            continue
        # These countries have an observed price reversal at both ends. A country's
        # whole feasible recipe moves together with its straw and nutrient accounts.
        result = FeedPlan({}, {}, {}, [], [])
        for field in ('removal', 'purchases', 'dm_change'):
            merged = getattr(result, field)
            merged.update((key, value) for key, value in getattr(selected, field).items()
                          if (key[0], key[2]) not in weights)
            merged.update((key, value) for key, value in getattr(trial, field).items()
                          if (key[0], key[2]) in weights)
        selected = result
        sources.update({group: (step, value) for group, value in weights.items()})
        remaining.difference_update(weights)
    return selected, sources


def solve_with_feed_matching(solve, original, base_crop, base_background, accounts, output, canonical, *, max_passes=12):
    """Reclear crop demand and certify the final ration at that same market's harvest and herd sizes."""
    import shutil
    import tempfile
    output.mkdir(parents=True,exist_ok=True)
    run=Path(tempfile.mkdtemp(prefix='run_',dir=output))
    current=FeedPlan({}, {}, {}, [], [])
    journal=[]
    price_history = []
    unadjusted_plan = None
    for step in range(1,max_passes+1):
        contract,crops,background=apply_plan(current,original,base_crop,base_background,accounts)
        contract['look_up_ration_start'] = step==1
        folder=run/f'pass_{step}'
        folder.mkdir()
        result=solve(contract,crops,background,folder)
        if 'ration_numerical_start' in result:
            start = result['ration_numerical_start']
            current = read_ration_start(start['path'],start['fingerprint'],start['variable_order'],original,accounts)
            (folder/'ration_numerical_start.json').write_text(json.dumps(start,indent=2)+'\n')
            folder.rename(run/'reference_market')
            folder.mkdir()
            contract,crops,background=apply_plan(current,original,base_crop,base_background,accounts)
            result=solve(contract,crops,background,folder)
        snapshot=result.pop('residue_feed_snapshot',None)
        quality=result.get('response_solver_quality',{})
        accepted=result.get('status')==2 and quality.get('accepted') and quality.get('solution_count',0)>0
        row=dict(step=step,solver_status=result.get('status'),accepted_market=bool(accepted),
                 market_snapshot=snapshot is not None,applied_crop_links=len(current.purchases))
        verified=False
        if snapshot is not None:
            if 'price_audit' in snapshot:
                quotes = pd.DataFrame(snapshot['price_audit'])
                if not accepted:
                    row['market_point_source'] = 'unaccepted_market_trial'
                    quotes['market_point_source'] = row['market_point_source']
                quotes.to_csv(folder/'feed_purchase_prices.csv', index=False)
            proposed=match_feed(original,snapshot,accounts,applied=current)
            distance=current.change(proposed,snapshot,accounts)
            row.update(change_in_mass_tolerances=float(distance),
                       unresolved_resource_tdm=sum(x['unmatched_tdm'] for x in proposed.unmet),
                       proposed_crop_links=len(proposed.purchases))
            verified=bool(accepted and distance<=1. and row['unresolved_resource_tdm']<=MASS_ATOL_T)
            write_plan(folder,current,snapshot,accounts,'applied')
            write_plan(folder,proposed,snapshot,accounts,'proposed')
            pd.DataFrame(proposed.source_checks,columns=['country','year','quality_pools','straw_removed_tdm','unmatched_tdm','stage_methods']).to_csv(folder/'feed_checks.csv',index=False)
            pd.DataFrame(proposed.unmet,columns=['country','year','quality_pool','unmatched_tdm']).to_csv(folder/'unmatched_straw.csv',index=False)
        row['verified_at_accepted_market']=verified
        if unadjusted_plan is not None:
            row['used_price_feedback_trial'] = True
            if not accepted and step < max_passes:
                row['next_attempt'] = 'retry_previous_unadjusted_least_cost_ration'
                journal.append(row)
                (run/'passes.json').write_text(json.dumps(journal,indent=2)+'\n')
                current, unadjusted_plan = unadjusted_plan, None
                continue
            unadjusted_plan = None
        journal.append(row)
        (run/'passes.json').write_text(json.dumps(journal,indent=2)+'\n')
        if verified or snapshot is None or distance<=1. or step==max_passes or (not accepted and step>=2):
            # All earlier attempts retain their own original solver diagnostics.
            shutil.copytree(folder,canonical,dirs_exist_ok=True)
            summary=dict(policy='domestic_first',trace=str(run.relative_to(output.parent)),
                         countries_with_residue_recipe=len({r for r,_ in accounts}),passes=journal,
                         verified_at_accepted_market=verified)
            (output/'result.json').write_text(json.dumps(summary,indent=2)+'\n')
            if accepted and not verified:
                raise ValueError(f'Market ration has not closed at its actual outputs. See {run}/passes.json')
            result['residue_feed_plan']=current
            return result,contract,crops,background
        next_plan = proposed
        if accepted and snapshot.get('prices') and original.get('residue_feed_price_basis', 'market_usd2017') == 'market_usd2017':
            purchased = _market_purchase_tonnes(current, snapshot, accounts)
            if price_history:
                next_plan, sources = _historical_price_trial(original, snapshot, accounts, current, proposed, price_history, purchased)
                if sources:
                    unadjusted_plan = proposed
                    write_plan(folder, next_plan, snapshot, accounts, 'next_market_trial')
                    (folder/'next_market_trial.json').write_text(json.dumps([
                        dict(country=r, year=t, prior_accepted_market_step=previous_step, prior_price_ration_weight=w)
                        for (r,t),(previous_step,w) in sorted(sources.items())], indent=2)+'\n')
            price_history.append((step, snapshot['prices'], purchased))
        current = next_plan


def write_plan(folder,plan,state,accounts,label):
    rows=[]
    for category,items in [('local_residue_replaced',plan.removal),('additional_market_feed',plan.purchases)]:
        for (r,a,t,p),coef in items.items():
            bg=accounts[r,a]['activity']=='background'
            activity=1. if bg else state['quantities'][r,a,t]
            rows.append(dict(country=r,livestock_commodity=a,year=t,account=category,item=p,
                background_herd=bg,tonnes=coef*activity,unit='t_DM' if category=='local_residue_replaced' else 't_as_fed'))
    pd.DataFrame(rows,columns=['country','livestock_commodity','year','account','item','background_herd','tonnes','unit']).to_csv(
        folder/f'{label}_feed.csv',index=False)
