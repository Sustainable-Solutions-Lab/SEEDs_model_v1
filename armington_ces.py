"""Calibrated two-origin CES accounts and sequential-LP integration.

Quantities in the physical ledger are tonnes. ``composite`` is a CES quantity
index calibrated to physical absorption only at reference prices. Source
prices and the CES price use the same commodity price normalization.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CESAccount:
    domestic: float
    imports: float
    domestic_price: float
    import_price: float
    sigma: float

    def __post_init__(self) -> None:
        values = (self.domestic, self.imports, self.domestic_price, self.import_price, self.sigma)
        if not all(math.isfinite(v) for v in values):
            raise ValueError('CES calibration requires finite quantities, prices and elasticity')
        if min(self.domestic, self.imports) < 0 or self.domestic + self.imports <= 0:
            raise ValueError('CES reference sources must be nonnegative with positive absorption')
        if min(self.domestic_price, self.import_price, self.sigma) <= 0:
            raise ValueError('CES prices and elasticity must be strictly positive')

    @property
    def quantity(self) -> float:
        return self.domestic + self.imports

    @property
    def price(self) -> float:
        return (self.domestic * self.domestic_price + self.imports * self.import_price) / self.quantity

    def hicks(self, domestic_price: float, import_price: float) -> tuple[float, float, float]:
        """Return unit cost and physical source quantities per composite unit.

        Calibrated-share form includes the sigma=1 Cobb–Douglas limit.
        A reference source with zero flow remains a structural zero; no
        artificial epsilon trade flow or silently imputed elasticity is used.
        """
        if self.domestic == 0 and import_price > 0:
            return import_price, 0., 1.
        if self.imports == 0 and domestic_price >= 0:
            return domestic_price, 1., 0.
        if domestic_price == 0 and import_price > 0 and self.sigma > 1.:
            # Exact right-hand limit: a free domestic good displaces imports.
            sd = self.domestic*self.domestic_price/(self.quantity*self.price)
            return 0., (self.domestic/self.quantity)*sd**(-self.sigma/(self.sigma-1.)), 0.
        if min(domestic_price, import_price) <= 0:
            raise ValueError('CES evaluation requires positive source prices')
        sd = self.domestic * self.domestic_price / (self.quantity * self.price)
        si = self.imports * self.import_price / (self.quantity * self.price)
        ld = math.log(domestic_price / self.domestic_price)
        li = math.log(import_price / self.import_price)
        power = 1.0 - self.sigma
        if abs(power) < 1e-8:
            lp = sd * ld + si * li
        else:
            terms = [math.log(s) + power * p for s, p in ((sd, ld), (si, li)) if s > 0]
            peak = max(terms)
            lp = (peak + math.log(sum(math.exp(v - peak) for v in terms))) / power
        cost = self.price * math.exp(lp)
        hd = (self.domestic / self.quantity) * math.exp(self.sigma * (lp - ld))
        hi = (self.imports / self.quantity) * math.exp(self.sigma * (lp - li))
        return cost, hd, hi

    def aggregate(self, domestic: float, imports: float) -> float:
        if min(domestic, imports) < 0:
            raise ValueError('CES source quantities cannot be negative')
        if self.domestic == 0:
            return imports
        if self.imports == 0:
            return domestic
        sd = self.domestic * self.domestic_price / (self.quantity * self.price)
        if self.sigma == 1.0:
            if min(domestic, imports) == 0:
                return 0.0
            return self.quantity * math.exp(sd * math.log(domestic / self.domestic) + (1-sd) * math.log(imports / self.imports))
        rho = (self.sigma - 1.0) / self.sigma
        if min(domestic, imports) == 0 and rho < 0:
            return 0.0
        return self.quantity * (sd * (domestic / self.domestic) ** rho + (1-sd) * (imports / self.imports) ** rho) ** (1/rho)


def balance_reference_accounts(frame: pd.DataFrame) -> pd.DataFrame:
    """Separate raw trade from capacity-constrained reference calibration."""
    from trade_reference import calibrate_trade_accounts
    return calibrate_trade_accounts(frame)


def attach_ces_sources(model: Any, *, idx: dict, qs: dict, qd: dict, net: dict,
                       pd_vars: dict, pm_vars: dict, trade_net: dict, trade_volume: dict,
                       sigma_map: dict, base_year: int, quantity_scale: float,
                       price_reference: dict, relative_price: bool, bioenergy: dict,
                       output_dir: str | None, external_balance: bool = False,
                       entry_region_map: dict | None = None,
                       observed_trade_reference: pd.DataFrame | None = None,
                       future_import_share_floor: dict | None = None,
                       native_nonlinear: bool = False,
                       world_price_closure: str = 'arithmetic_mean',
                       source_sigma_by_comm: dict | None = None,
                       export_source_reference_mode: str = 'calibrated_only',
                       export_price_vars: dict | None = None,
                       national_import_price_vars: dict | None = None,
                       zero_domestic_price_keys: set | None = None) -> dict:
    """Create physical source balances and CES local approximation rows."""
    import gurobipy as gp
    from pathlib import Path
    future_floors = {}
    for key, raw in (future_import_share_floor or {}).items():
        if not isinstance(key, tuple) or len(key) != 3 or key not in net or key[2] <= base_year:
            raise ValueError(f'Future import reference share has an invalid future market key: {key}')
        value = float(raw)
        if not math.isfinite(value) or not 0. <= value <= 1.:
            raise ValueError(f'Future import reference share must be finite and in [0, 1]: {key}')
        future_floors[key] = value
    future_share_audit = []
    rows = []
    active_pairs = {(r,j) for r,j,_ in net}
    active_commodities = {j for _,j in active_pairs}
    # Historical calibration is independent of future diet coverage. Keep
    # historical imports even when that country has no future use of the item.
    historical_pairs = {(r,j) for (r,j,t), row in idx.items() if t == base_year
                        and j in active_commodities and
                        (float(row['Q0']) > 0. or float(row.get('D0',0.)) > 0.
                         or float(trade_volume.get((r,j),0.)) > 0.)}
    pairs = sorted(active_pairs | historical_pairs)
    for r,j in pairs:
        historical = idx.get((r,j,base_year))
        row = historical if historical is not None else idx[next(k for k in net if k[:2] == (r,j))]
        volume = float(trade_volume.get((r,j), 0.0))
        ni = float(trade_net.get((r,j), 0.0))
        demand_reference = max(0.,float(row.get('D0',0.)))
        historical_basis = 'base_year_node' if historical is not None else 'implicit_reference_node'
        if historical is None and row.get('profile_demand_only_node'):
            if float(row['Q0']) != 0.:
                raise ValueError(f'Future diet-only entry has unexpected historical production: {(r,j)}')
            # Its D0 is a future profile quantity, never observed historical use.
            demand_reference = max(0., ni)
            historical_basis = 'future_food_entry_historical_trade_only'
        rows.append(dict(region=r, commodity=j, production=max(0., float(row['Q0'])),
                         imports=max(0., (volume+ni)/2), exports=max(0., (volume-ni)/2),
                         reference_price=float(row['P0']),demand_reference=demand_reference,
                         historical_reference_basis=historical_basis,
                         active_in_future_market=(r,j) in active_pairs))
    ledger = balance_reference_accounts(pd.DataFrame(rows))
    # Existing model input uses a common commodity world-price benchmark.
    # Some zero-production nodes still contain the generic Node default P0=1;
    # use the same observed commodity benchmark for entry accounts as well.
    ledger['original_reference_price']=ledger.reference_price
    ledger['reference_price']=ledger.groupby('commodity').reference_price.transform('median')
    ledger['reference_price_source']='common_commodity_benchmark_median_of_model_reference_prices'
    if output_dir:
        destination = Path(output_dir) / 'Diagnostics'
        destination.mkdir(parents=True, exist_ok=True)
        ledger.to_csv(destination / 'armington_reference_accounts.csv', index=False)
    future_ledger = ledger
    export_entry_audit = pd.DataFrame()
    if world_price_closure == 'source_ces_pool':
        from trade_export_entry import future_export_source_reference
        excluded = {(r,j) for r,j,t in net if idx[(r,j,t)].get('resident_production_scope_excluded')}
        future_ledger, export_entry_audit = future_export_source_reference(
            ledger, observed_trade_reference, mode=export_source_reference_mode, excluded=excluded)
        if output_dir:
            future_ledger.to_csv(Path(output_dir)/'Diagnostics'/'armington_future_source_reference.csv', index=False)
            export_entry_audit.to_csv(Path(output_dir)/'Diagnostics'/'armington_export_origin_entry.csv', index=False)
    elif export_source_reference_mode != 'calibrated_only':
        raise ValueError('Observed export entry requires source_ces_pool world prices')
    export_entry_status = {(row.region, row.commodity): row.status
        for row in export_entry_audit.itertuples(index=False)
        if row.status in {'observed_domestic_export_entry_proxy', 'historical_domestic_export_entry_proxy'}}
    lookup = future_ledger.set_index(['region','commodity']).to_dict('index')
    entry_parameters = regional_import_entry_parameters(future_ledger, entry_region_map or {},
                                                        observed_trade_reference=observed_trade_reference)
    entry_lookup = entry_parameters.set_index(['region','commodity']).to_dict('index') if not entry_parameters.empty else {}
    if output_dir:
        entry_parameters.to_csv(Path(output_dir)/'Diagnostics'/'armington_import_entry_parameters.csv',index=False)
    state: dict[str, Any] = {'records': {}, 'ledger': ledger, 'history': [], 'converged': False,
                            'linearization_slacks': [], 'price_linearization_slacks': []}
    state['price_closure'] = world_price_closure
    state['export_source_reference_mode'] = export_source_reference_mode
    state['future_source_ledger'] = future_ledger
    state['export_entry_audit'] = export_entry_audit
    if world_price_closure == 'source_ces_pool':
        from trade_source_model import initialize_source_pools
        references = {j:float(g.reference_price.iloc[0])/(float(price_reference.get(j,1.)) if relative_price else 1.)
                      for j,g in ledger.groupby('commodity')}
        state['source_pools'], state['source_pool_calibration'] = initialize_source_pools(
            model, ledger=future_ledger, elasticities=source_sigma_by_comm or {},
            pd_vars=export_price_vars if export_price_vars is not None else pd_vars,
            pm_vars=pm_vars, market_keys=net,
            reference_prices=references, native=native_nonlinear)
        state['source_pool_calibration']['reference_mode'] = export_source_reference_mode
        if export_source_reference_mode != 'calibrated_only':
            state['source_pool_calibration']['calibration'] = 'balanced_future_reference_with_' + export_source_reference_mode + '_proxy'
    if native_nonlinear:
        state['method'] = 'native_nonlinear'
        state['native_nonlinear'] = True
    for key in net:
        r,j,t = key
        row = lookup[r,j]
        sigma = sigma_map.get((r,j), sigma_map.get(j))
        if sigma is None or not math.isfinite(float(sigma)) or float(sigma) <= 0:
            raise ValueError(f'CES elasticity missing or invalid: {(r,j)}')
        pref = float(price_reference.get(j,1.0)) if relative_price else 1.0
        p0 = row['reference_price'] / pref
        d0, i0 = row['domestic_sales'], row['imports']
        reference_status = export_entry_status.get((r,j), 'calibrated_positive_absorption')
        entry=entry_lookup.get((r,j))
        if entry and entry['status'] in {'observed_import_entry', 'regional_import_entry'}:
            # A future entry prior, not a revision of observed 2020 trade.
            absorption=max(d0+i0,1.)
            i0=absorption*entry['import_share'];d0=absorption-i0
            reference_status=('zero_import_observed_entry_prior' if entry['status']=='observed_import_entry'
                              else 'zero_import_regional_entry_prior')
        if d0+i0 <= 0:
            # At zero absorption the mix is unidentified. Explicit entry policy:
            # an observed producer starts domestic-only; a nonproducer starts
            # import-only. Unit normalization here is not an invented trade flow
            # in the preserved calibration ledger.
            pool=float(row['production'])+float(row.get('original_imports',0.))
            if row.get('original_imports',0.)>0 and pool>0:
                d0=float(row['production'])/pool;i0=float(row['original_imports'])/pool
                reference_status='zero_absorption_observed_origin_mix'
            else:
                d0, i0 = (1.,0.) if row['production'] > 0 else (0.,1.)
                reference_status = 'zero_absorption_domestic_entry' if d0 else 'zero_absorption_import_entry'
        if idx[key].get('resident_production_scope_excluded'):
            # Explicit scope withdrawal is a future import-only boundary; keep
            # the original calibration ledger and imported physical demand.
            d0, i0 = 0.0, max(d0+i0, 1.0)
            reference_status = 'verified_resident_scope_excluded_import_only'
        if key in future_floors:
            absorption = d0+i0
            previous_share = i0/absorption
            share = max(previous_share, future_floors[key])
            if share > previous_share:
                i0 = absorption*share
                d0 = absorption-i0
                reference_status = 'sourced_future_import_share_floor'
            future_share_audit.append(dict(region=r, commodity=j, year=t,
                previous_reference_import_share=previous_share,
                scenario_reference_share_floor=future_floors[key],
                applied_reference_import_share=share))
        account = CESAccount(d0, i0, p0, p0, float(sigma))
        source_pool = state.get('source_pools', {}).get((j,t))
        zero_boundary = bool(key in (zero_domestic_price_keys or set()) and d0 > 0.
                             and (i0 == 0. or float(sigma) > 1.) and source_pool
                             and r not in source_pool['account'].regions)
        dp = pd_vars[key]
        mp = national_import_price_vars[key] if national_import_price_vars is not None else pm_vars[j,t]
        pool = state.get('source_pools', {}).get((j,t))
        import_mass = pool['mass'] if pool else None
        if native_nonlinear and (float(dp.LB) <= 0 or float(mp.LB) <= 0):
            raise ValueError(f'Native CES requires configured positive source-price bounds: {key}')
        if d0 > 0 and not native_nonlinear:
            dp.LB = max(float(dp.LB), p0 * 1e-5)
        if i0 > 0 and not native_nonlinear:
            mp.LB = max(float(mp.LB), p0 * 1e-5)
        domestic = model.addVar(lb=0., name=f'Qdom[{r},{j},{t}]')
        imp = model.addVar(lb=0., name=f'Imports[{r},{j},{t}]')
        exp = model.addVar(lb=0., name=f'Exports[{r},{j},{t}]')
        composite = model.addVar(lb=0., name=f'CES_quantity[{r},{j},{t}]')
        price_lower, price_upper = p0*1e-5, gp.GRB.INFINITY
        if native_nonlinear:
            price_lower = account.hicks(float(dp.LB), float(mp.LB))[0]
            price_upper = account.hicks(float(dp.UB), float(mp.UB))[0]
        price = model.addVar(lb=price_lower, ub=price_upper, name=f'CES_price[{r},{j},{t}]')
        physical = qd[key] + float(bioenergy.get(key,0.))/quantity_scale
        model.addConstr(domestic + exp == qs[key], name=f'ces_production_split[{r},{j},{t}]')
        model.addConstr(domestic + imp == physical, name=f'ces_physical_use[{r},{j},{t}]')
        if not external_balance:
            model.addConstr(imp-exp == net[key], name=f'ces_net_trade[{r},{j},{t}]')
        if native_nonlinear:
            native = _attach_native_hicks(model, key=key, account=account, domestic=domestic,
                                          imports=imp, composite=composite, price=price,
                                          domestic_price=dp, import_price=mp,
                                          price_bounds=(price_lower, price_upper), import_mass=import_mass,
                                          zero_domestic_boundary=zero_boundary)
            state['records'][key] = dict(account=account, reference_status=reference_status,
                domestic=domestic, imports=imp, exports=exp, composite=composite,
                price=price, pd=dp, pm=mp, physical=physical, qd=qd[key],
                bio=float(bioenergy.get(key,0.))/quantity_scale, source_pool=pool,
                zero_domestic_boundary=zero_boundary, **native)
            continue
        cost, hd, hi = account.hicks(p0,p0)
        # A concave CES cost lies below its tangent away from the expansion
        # point. A hard tangent can therefore block an otherwise feasible seed.
        # This dimensionless restoration opens only in the fallback seed phase;
        # every accepted solve must fix it back to exact zero.
        price_restoration = 0.
        if d0 > 0 and i0 > 0:
            price_restoration = model.addVar(lb=0., ub=0., name=f'ces_price_iteration[{r},{j},{t}]')
            state['price_linearization_slacks'].append(price_restoration)
            state['linearization_slacks'].append(price_restoration)
        cprice = model.addConstr(price+p0*price_restoration == hd*dp+hi*mp,
                                 name=f'ces_price_index[{r},{j},{t}]')
        # Feasibility restoration is allowed only for intermediate LPs. The
        # exact nonlinear residual (including source demands) must vanish at
        # acceptance; these are not economic trade-deviation variables.
        sp = model.addVar(lb=0., name=f'ces_iteration_pos[{r},{j},{t}]')
        sn = model.addVar(lb=0., name=f'ces_iteration_neg[{r},{j},{t}]')
        state['linearization_slacks'].extend([sp, sn])
        cimport = model.addConstr(imp == hi/(hd+hi)*physical+sp-sn, name=f'ces_source_demand[{r},{j},{t}]')
        cquantity = model.addConstr((hd+hi)*composite == physical, name=f'ces_quantity_bridge[{r},{j},{t}]')
        state['records'][key] = dict(account=account, reference_status=reference_status,
             domestic=domestic, imports=imp, exports=exp,
             composite=composite, price=price, pd=dp, pm=mp, physical=physical, qd=qd[key],
             bio=float(bioenergy.get(key,0.))/quantity_scale, cprice=cprice, cimport=cimport,
             cquantity=cquantity, source_pool=pool, iterate=(p0,p0,max((d0+i0)/quantity_scale,1e-9)))
    if state.get('source_pools'):
        from trade_source_model import attach_source_exports
        attach_source_exports(model, state, quantity_scale=quantity_scale)
        if output_dir:
            state['source_pool_calibration'].to_csv(Path(output_dir)/'Diagnostics'/'trade_source_pool_calibration.csv', index=False)
    state['future_import_share_audit'] = pd.DataFrame(future_share_audit, columns=[
        'region', 'commodity', 'year', 'previous_reference_import_share',
        'scenario_reference_share_floor', 'applied_reference_import_share'])
    if output_dir:
        state['future_import_share_audit'].to_csv(
            Path(output_dir)/'Diagnostics'/'armington_future_import_share_audit.csv', index=False)
    model.update()
    return state


def attach_ces_sources_nonlinear(model: Any, **kwargs: Any) -> dict:
    """Use the same calibrated ledger/entry policy with exact native CES equations."""
    return attach_ces_sources(model, native_nonlinear=True, **kwargs)


def _native_source_log(model: Any, variable: Any, reference: float) -> Any:
    from gurobipy import nlfunc
    lower, upper = float(variable.LB), float(variable.UB)
    if not (0 < lower <= upper < 1e30 and reference > 0):
        raise ValueError(f'Finite positive CES price bounds/reference required: {variable.VarName}')
    cache = getattr(model, '_ces_native_logs', None)
    if cache is None:
        cache = {}; model._ces_native_logs = cache
    key = (variable.VarName, float(reference))
    if key not in cache:
        ratio = model.addVar(lb=lower/reference, ub=upper/reference,
                             name=f'ces_price_ratio_{len(cache)}')
        model.addConstr(ratio == variable/reference, name=f'ces_price_ratio_definition_{len(cache)}')
        value = model.addVar(lb=math.log(lower/reference), ub=math.log(upper/reference),
                             name=f'ces_log_price_{len(cache)}')
        model.addGenConstrNL(value, nlfunc.log(ratio), name=f'ces_log_definition_{len(cache)}')
        cache[key] = value
    return cache[key]


def _native_ces_log_cost(model, *, index, sources, shares, power,
                         index_bounds, source_bounds, name):
    """Express the CES cost by bounded expenditure weights summing to one.

    log(sum(w*exp(power*log_price)))/power can feed less than 1e-10
    into LOG inside the original price box. Gurobi implicitly excludes those
    values. Normalize by the unknown cost instead: all weights lie in [0, 1],
    and their sum is exactly one, with the same CES cost identity.
    """
    import gurobipy as gp
    from gurobipy import nlfunc
    weights = []
    for k, (source, share, bounds) in enumerate(zip(sources, shares, source_bounds)):
        endpoints = (power*(bounds[0]-index_bounds[1]),
                     power*(bounds[1]-index_bounds[0]))
        lower = math.nextafter(math.log(share)+min(endpoints), -math.inf)
        upper = min(0., math.nextafter(math.log(share)+max(endpoints), math.inf))
        argument = model.addVar(lb=lower, ub=upper, name=f'{name}_weight_log[{k}]')
        weight = model.addVar(lb=math.nextafter(math.exp(lower), 0.),
                              ub=min(1., math.nextafter(math.exp(upper), math.inf)),
                              name=f'{name}_weight[{k}]')
        model.addConstr(argument == math.log(share)+power*(source-index),
                        name=f'{name}_weight_argument[{k}]')
        model.addGenConstrNL(weight, nlfunc.exp(argument), name=f'{name}_weight_exp[{k}]')
        weights.append(weight)
    return model.addConstr(gp.quicksum(weights) == 1., name=name)


def _native_hicks_quantity(model: Any, *, output: Any, composite: Any,
                           log_index: Any, log_source: Any, log_share: float,
                           sigma: float, index_bounds: tuple[float, float],
                           source_bounds: tuple[float, float], name: str,
                           hicks_bounds: tuple[float, float] | None = None) -> tuple:
    """Expose scalar EXP before its quantity product; preserve the Hicks function."""
    from gurobipy import nlfunc
    lower = math.nextafter(math.fsum((log_share, sigma*index_bounds[0],
                                      -sigma*source_bounds[1])), -math.inf)
    upper = math.nextafter(math.fsum((log_share, sigma*index_bounds[1],
                                      -sigma*source_bounds[0])), math.inf)
    if hicks_bounds is not None:
        # Hicks demand decreases with its own source price and increases with
        # the other source price. These are implications of the same CES cost
        # index, unlike an independent index/source interval combination.
        hmin,hmax=hicks_bounds
        lower=max(lower,math.log(hmin)-1e-12*max(1.,abs(math.log(hmin))))
        upper=min(upper,math.log(hmax)+1e-12*max(1.,abs(math.log(hmax))))
    argument = model.addVar(lb=lower, ub=upper, name=name+'_log_argument')
    definition = model.addConstr(argument == log_share+sigma*(log_index-log_source),
                                 name=name+'_log_argument_definition')
    factor = model.addVar(lb=math.nextafter(math.exp(lower), 0.),
                          ub=math.nextafter(math.exp(upper), math.inf), name=name+'_factor')
    exponential = model.addGenConstrNL(factor, nlfunc.exp(argument), name=name+'_factor_definition')
    # The combined composite*EXP(affine) tree falsely rejected a verified
    # 14-variable subsystem of the global model on Gurobi 13.0.2.
    quantity = model.addGenConstrNL(output, composite*factor, name=name)
    return quantity, definition, exponential, factor


def _attach_native_hicks(model: Any, *, key: tuple, account: CESAccount,
                          domestic: Any, imports: Any, composite: Any, price: Any,
                          domestic_price: Any, import_price: Any,
                          price_bounds: tuple[float,float], import_mass: Any = None,
                          zero_domestic_boundary: bool = False) -> dict:
    """Symbolic calibrated-share Hicksian equations; no logarithm of quantities."""
    from gurobipy import nlfunc
    if account.domestic == 0 or account.imports == 0:
        only_domestic = account.imports == 0
        cp = model.addConstr(price == (domestic_price if only_domestic else import_price), name=f'ces_native_price{key}')
        cd = model.addConstr(domestic == (composite if only_domestic else 0.0), name=f'ces_native_domestic{key}')
        if import_mass is not None and not only_domestic:
            ci = model.addGenConstrNL(imports, import_mass*composite, name=f'ces_native_import{key}')
        else:
            ci = model.addConstr(imports == (0.0 if only_domestic else composite), name=f'ces_native_import{key}')
        return dict(cprice=cp, cimport=ci, cquantity=cd, native_constraints=(cp,cd,ci),
                    domestic_hicks_factor=1. if only_domestic else 0.,
                    import_hicks_factor=0. if only_domestic else 1.)
    if zero_domestic_boundary:
        return _attach_zero_domestic_hicks(model, key=key, account=account, domestic=domestic,
            imports=imports, composite=composite, price=price, domestic_price=domestic_price,
            import_price=import_price, import_mass=import_mass)
    ld = _native_source_log(model, domestic_price, account.domestic_price)
    li = _native_source_log(model, import_price, account.import_price)
    sd = account.domestic*account.domestic_price/(account.quantity*account.price)
    si = account.imports*account.import_price/(account.quantity*account.price)
    lp = model.addVar(lb=math.log(price_bounds[0]/account.price),
                      ub=math.log(price_bounds[1]/account.price), name=f'ces_log_index{key}')
    if abs(account.sigma-1.0) < 1e-8:
        clp = model.addConstr(lp == sd*ld+si*li, name=f'ces_native_log_index{key}')
    else:
        power = 1.0-account.sigma
        # Keep tiny positive calibrated shares inside the exponent. Otherwise
        # Gurobi may discard a small MULTIPLY constant as numerical zero.
        clp = _native_ces_log_cost(model, index=lp, sources=[ld, li], shares=[sd, si], power=power,
            index_bounds=(math.log(price_bounds[0]/account.price), math.log(price_bounds[1]/account.price)),
            source_bounds=[(math.log(float(domestic_price.LB)/account.domestic_price),
                            math.log(float(domestic_price.UB)/account.domestic_price)),
                           (math.log(float(import_price.LB)/account.import_price),
                            math.log(float(import_price.UB)/account.import_price))],
            name=f'ces_native_log_index{key}')
    cp = model.addGenConstrNL(price, account.price*nlfunc.exp(lp), name=f'ces_native_price{key}')
    index_bounds = tuple(math.log(bound/account.price) for bound in price_bounds)
    _,hd_upper,hi_lower=account.hicks(domestic_price.LB,import_price.UB)
    _,hd_lower,hi_upper=account.hicks(domestic_price.UB,import_price.LB)
    cd, ddefinition, dexponential, hd = _native_hicks_quantity(model, output=domestic,
        composite=composite, log_index=lp, log_source=ld,
        log_share=math.log(account.domestic/account.quantity), sigma=account.sigma,
        index_bounds=index_bounds,
        source_bounds=(math.log(domestic_price.LB/account.domestic_price),
                       math.log(domestic_price.UB/account.domestic_price)),
        name=f'ces_native_domestic{key}', hicks_bounds=(hd_lower,hd_upper))
    import_index = imports if import_mass is None else model.addVar(lb=0., name=f'CES_import_index{key}')
    ci, idefinition, iexponential, hi = _native_hicks_quantity(model, output=import_index,
        composite=composite, log_index=lp, log_source=li,
        log_share=math.log(account.imports/account.quantity), sigma=account.sigma,
        index_bounds=index_bounds,
        source_bounds=(math.log(import_price.LB/account.import_price),
                       math.log(import_price.UB/account.import_price)),
        name=f'ces_native_import{key}', hicks_bounds=(hi_lower,hi_upper))
    native_constraints=(clp,cp,cd,ci,ddefinition,dexponential,idefinition,iexponential)
    if import_mass is not None:
        ci = model.addGenConstrNL(imports, import_index*import_mass, name=f'ces_native_import_mass{key}')
        native_constraints += (ci,)
    return dict(cprice=cp, cimport=ci, cquantity=cd, log_price=lp,
                domestic_hicks_factor=hd, import_hicks_factor=hi,
                native_constraints=native_constraints)



def _attach_zero_domestic_hicks(model, *, key, account, domestic, imports, composite,
                                price, domestic_price, import_price, import_mass):
    """Exact sigma>1 CES on the closed domestic-price domain, including zero.

    The usual log form excludes free joint output. Normalize the two source
    prices by their sum; all power bases stay in [0,1] and the weight is positive.
    This is algebraically the original Hicks function at every positive price.
    """
    from gurobipy import nlfunc
    if account.sigma <= 1.:
        raise ValueError('A finite free-domestic Hicks limit requires sigma > 1')
    sd = account.domestic*account.domestic_price/(account.quantity*account.price)
    si = 1.-sd
    exponent = account.sigma-1.
    p = domestic_price/account.domestic_price
    q = import_price/account.import_price
    share = model.addVar(lb=0., ub=1., name=f'CES_zero_price_share{key}')
    weight = model.addVar(lb=min(sd,si)*2.**min(1.-exponent,0.), ub=1., name=f'CES_zero_weight{key}')
    factor = model.addVar(lb=1., name=f'CES_zero_hicks_factor{key}')
    ratio = model.addVar(lb=1., name=f'CES_zero_cost_factor{key}')
    cshare = model.addGenConstrNL(share, p/(p+q), name=f'ces_zero_price_share{key}')
    cw = model.addGenConstrNL(weight, sd*(1.-share)**exponent+si*share**exponent, name=f'ces_zero_weight{key}')
    cf = model.addGenConstrNL(factor, weight**(-account.sigma/exponent), name=f'ces_zero_hicks_factor{key}')
    cr = model.addGenConstrNL(ratio, weight**(-1./exponent), name=f'ces_zero_cost_factor{key}')
    hd = model.addVar(lb=0., name=f'ces_native_domestic{key}_factor')
    hi = model.addVar(lb=0., name=f'ces_native_import{key}_factor')
    chd = model.addGenConstrNL(hd, (account.domestic/account.quantity)*(1.-share)**account.sigma*factor,
                              name=f'ces_zero_domestic_factor{key}')
    chi = model.addGenConstrNL(hi, (account.imports/account.quantity)*share**account.sigma*factor,
                              name=f'ces_zero_import_factor{key}')
    cp = model.addGenConstrNL(price, account.price*p*(1.-share)*ratio, name=f'ces_native_price{key}')
    cd = model.addGenConstrNL(domestic, composite*hd, name=f'ces_native_domestic{key}')
    ci = model.addGenConstrNL(imports, composite*hi*(import_mass if import_mass is not None else 1.),
                             name=f'ces_native_import{key}')
    return dict(cprice=cp,cimport=ci,cquantity=cd,domestic_hicks_factor=hd,import_hicks_factor=hi,
                native_constraints=(cshare,cw,cf,cr,chd,chi,cp,cd,ci))


def regional_import_entry_parameters(ledger: pd.DataFrame, region_map: dict, *,
                                     observed_trade_reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Restore observed import access before using same-region entry priors.

    Reference mass calibration can set a recorded positive import to zero.
    That zero does not establish the absence of a source. Use the country's
    original physical mix for future entry; preserve the calibrated mass ledger.
    Genuinely unobserved imports keep the existing same-region donor policy.
    """
    columns=['region','commodity','market_region','import_share','donor_count','donors','status',
             'observed_production','observed_imports','observed_exports','observed_domestic_sales',
             'observed_mix_issue']
    observed = {}
    if observed_trade_reference is not None:
        keys=['region','commodity']
        fields=['original_production','original_imports','original_exports']
        source=observed_trade_reference[keys+fields]
        if source[keys].isna().any().any() or source.duplicated(keys).any():
            raise ValueError('Missing or duplicate observed trade source account')
        values=source[fields].to_numpy(float)
        if not np.isfinite(values).all() or (values<0).any():
            raise ValueError('Invalid observed trade source quantities')
        observed=source.set_index(keys).to_dict('index')
    if not region_map and not observed:
        return pd.DataFrame(columns=columns)
    table=ledger.copy()
    table['market_region']=table.region.map(region_map)
    donors=table[table.domestic_sales.gt(0)&table.imports.gt(0)&table.market_region.notna()]
    rows=[]
    for row in table[table.imports.eq(0)&table.production.gt(0)].itertuples(index=False):
        source=observed.get((row.region,row.commodity))
        own_mix_identified=(source is not None and source['original_imports']>0
                            and source['original_exports']<=source['original_production'])
        if own_mix_identified:
            domestic=source['original_production']-source['original_exports']
            share=source['original_imports']/(domestic+source['original_imports'])
            rows.append(dict(region=row.region,commodity=row.commodity,market_region=row.market_region,
                import_share=share,donor_count=1,donors=str(row.region),status='observed_import_entry',
                observed_production=source['original_production'],observed_imports=source['original_imports'],
                observed_exports=source['original_exports'],observed_domestic_sales=domestic))
            continue
        eligible=donors[donors.commodity.eq(row.commodity)&donors.market_region.eq(row.market_region)]
        share=float(eligible.imports.sum()/eligible.absorption.sum()) if len(eligible) else math.nan
        rows.append(dict(region=row.region,commodity=row.commodity,market_region=row.market_region,
            import_share=share,donor_count=len(eligible),donors=';'.join(eligible.region.astype(str)),
            status='regional_import_entry' if 0<share<1 else 'zero_import_no_same_region_donor',
            observed_mix_issue=('exports_exceed_production_keep_regional_prior'
                if source is not None and source['original_imports']>0 else '')))
    return pd.DataFrame(rows,columns=columns)



def update_ces_approximation(model: Any, state: dict, *, damping: float = 1.0) -> float:
    if state.get('native_nonlinear'):
        raise ValueError('Native nonlinear CES cannot be updated by the sequential-LP linearizer')
    """Linearize exact CES equations around the current positive-price iterate.

    Return the maximum scaled nonlinear residual before changing any rows.
    Tonne ledgers remain hard equalities at every inner LP solve.
    """
    if state.get('source_pools'):
        from trade_source_model import update_source_pool_approximation
        return update_source_pool_approximation(model, state, damping)
    error = 0.0
    values = []
    worst = []
    for key, rec in state['records'].items():
        dp, mp = rec['pd'].X, rec['pm'].X
        physical = rec['qd'].X + rec['bio']
        cost, hd, hi = rec['account'].hicks(dp,mp)
        h = hd+hi
        share = hi/h
        vals = (rec['price'].X-cost, rec['imports'].X-share*physical,
                rec['composite'].X-physical/h)
        err = max(abs(vals[0])/max(cost,1e-8), abs(vals[1])/max(physical,1e-6),
                  abs(vals[2])/max(physical/h,1e-6))
        error = max(error,err)
        if err > 1e-7:
            worst.append(dict(key=list(key),residual=err,pd=dp,pm=mp,physical=physical,
                              price_error=vals[0],imports_error=vals[1],quantity_error=vals[2]))
        values.append((key, dp,mp,physical,cost,hd,hi))
    state['history'].append(dict(iteration=len(state['history']), max_relative_residual=error,
                                worst=sorted(worst,key=lambda row:row['residual'],reverse=True)[:5]))
    if error <= 1e-7 and all(abs(v.X) <= 1e-9 for v in state.get('price_linearization_slacks', [])):
        state['converged'] = True
        return error
    for key, dp,mp,physical,_,_,_ in values:
        rec = state['records'][key]
        old = rec['iterate']
        damping=state.get('damping_override',min(damping,0.3))
        dp,mp,physical = tuple(damping*a+(1-damping)*b for a,b in zip((dp,mp,physical),old))
        account = rec['account']
        cost,hd,hi = account.hicks(dp,mp)
        h=hd+hi; share=hi/h
        # Shephard's lemma gives exact unit-cost derivatives. The physical
        # import share derivative follows the conditional source-demand ratio.
        dshare_dp=account.sigma*share*(1-share)/max(dp,1e-12)
        dshare_mp=-account.sigma*share*(1-share)/max(mp,1e-12)
        rows=[(rec['cprice'],rec['price'],0.,hd,hi,cost-hd*dp-hi*mp),
              (rec['cimport'],rec['imports'],share,physical*dshare_dp,physical*dshare_mp,
               -physical*(dshare_dp*dp+dshare_mp*mp)),
              # Composite is an accounting index, absent from physical demand
              # equations and the objective. A frozen positive bridge avoids a
              # Taylor step giving a negative index for a large price step.
              (rec['cquantity'],rec['composite'],1/h,0.,0.,0.)]
        for con,var,qcoef,pcoef,mcoef,intercept in rows:
            scale = h if var is rec['composite'] else 1.
            model.chgCoeff(con,var,scale)
            model.chgCoeff(con,rec['qd'],-qcoef*scale)
            model.chgCoeff(con,rec['pd'],-pcoef*scale)
            model.chgCoeff(con,rec['pm'],-mcoef*scale)
            con.RHS=(intercept+qcoef*rec['bio'])*scale
        rec['iterate']=(dp,mp,physical)
    # Keep successive price steps within the neighborhood where the source
    # equation is informative. These bounds are iteration safeguards only.
    bounds=state.setdefault('price_bounds',{})
    for rec in state['records'].values():
        # World price is shared and determined by the existing price closure;
        # separate country records must not impose inconsistent bounds on it.
        for name,center in [('pd',rec['iterate'][0])]:
            var=rec[name]
            if var.index not in bounds:
                bounds[var.index]=(var,float(var.LB),float(var.UB))
            _,lower,upper=bounds[var.index]
            factor=state.get('trust_factor',2.)
            var.LB=max(lower,center/factor)
            var.UB=min(upper,max(center*factor,lower))
    model.update()
    # The changed CES tangent can make the previous LP basis badly conditioned.
    # Discard that solve state only here; converged calls return above unchanged.
    model.reset()
    return error


def prepare_quantity_projection(model: Any, cache: dict) -> bool:
    """Eliminate uncoupled CES prices in the exact-nutrition allocation branch.

    With fixed physical food demand and no price-elastic supply, the domestic
    price is an inverse conditional-source-demand function. World prices are
    commodity numeraires, not averages of those inverse prices. The projection
    is valid ONLY when no remaining equation/objective uses a source or consumer
    price. Other demand branches continue to solve the coupled CES equations.
    """
    state = cache.get('armington_ces', {})
    if state.get('source_pools'):
        return False  # Source-cost equations couple prices even with fixed physical demand.
    if state.get('method') == 'analytic_price_elimination':
        return True
    if state.get('native_nonlinear'):
        return False
    if not cache.get('nutrition_supply_driven') or not state.get('records'):
        return False
    model.update()
    remove = {rec[name].index for rec in state['records'].values()
              for name in ('cprice', 'cimport', 'cquantity')}
    for _, j, t in state['records']:
        con = model.getConstrByName(f'world_price[{j},{t}]')
        if con is not None:
            remove.add(con.index)
    # Audit price independence before modifying the model, rather than silently
    # replacing a price-responsive demand equation with an ex-post calculation.
    matrix = model.getA().tocsc()
    price_vars = {rec[name].index: rec[name] for rec in state['records'].values()
                  for name in ('pd', 'pm', 'price', 'composite')}
    for index, var in price_vars.items():
        dependencies = set(matrix.indices[matrix.indptr[index]:matrix.indptr[index+1]]) - remove
        if dependencies or abs(var.Obj) > 0:
            raise ValueError(f'CES price elimination is invalid for {var.VarName}: '
                             f'{len(dependencies)} coupled equations, objective={var.Obj}')
    constraints = model.getConstrs()
    model.remove([constraints[index] for index in sorted(remove)])
    # A small interior domain prevents infinite inverse prices when both
    # reference sources are positive. It does not create a missing source.
    # This parameter is disclosed and sensitivity-checked with the run evidence.
    interior = float(state.get('interior_share', 1e-7))
    for key, rec in state['records'].items():
        account = rec['account']
        physical = rec['qd'] + rec['bio']
        if account.domestic == 0:
            model.addConstr(rec['domestic'] == 0, name=f'ces_import_only{key}')
        elif account.imports == 0:
            model.addConstr(rec['imports'] == 0, name=f'ces_domestic_only{key}')
        else:
            model.addConstr(rec['imports'] >= interior*physical, name=f'ces_import_interior{key}')
            model.addConstr(rec['domestic'] >= interior*physical, name=f'ces_domestic_interior{key}')
        # These are eliminated auxiliary coordinates. Reported values are the
        # exact inverse solution, never these placeholder LP coordinates.
        for name in ('pd', 'pm', 'price'):
            rec[name].LB = account.price
            rec[name].UB = account.price
        rec['composite'].LB = 0
        rec['composite'].UB = 0
    for var in state['linearization_slacks']:
        var.UB = 0
    state.update(method='analytic_price_elimination', interior_share=interior,
                 price_closure='commodity_world_benchmark_numeraire', history=[])
    model.update()
    return True


def recover_projected_ces(state: dict) -> float:
    """Recover and independently verify exact CES coordinates of an LP optimum."""
    error = 0.0
    for key, rec in state['records'].items():
        a = rec['account']
        d, i = max(0., rec['domestic'].X), max(0., rec['imports'].X)
        physical = max(0., rec['qd'].X + rec['bio'])
        pd, pm = a.domestic_price, a.import_price
        if min(a.domestic, a.imports) > 0 and physical > 1e-6:
            if min(d, i) <= 0:
                raise ValueError(f'CES interior lost to solver tolerance: {key}, D={d}, I={i}')
            log_relative = (math.log(i/d) - math.log(a.imports/a.domestic))/a.sigma
            pd = a.domestic_price*math.exp(log_relative)
        cost, hd, hi = a.hicks(pd, pm)
        composite = a.aggregate(d, i)
        residual = max(abs(d-composite*hd), abs(i-composite*hi), abs(d+i-physical))/max(physical, 1.)
        expenditure = pd*d + pm*i
        residual = max(residual, abs(cost*composite-expenditure)/max(expenditure, 1.))
        error = max(error, residual)
        rec['recovered'] = dict(pd=pd, pm=pm, price=cost, composite=composite,
                                relative_residual=residual)
    state['history'].append(dict(method=state['method'], max_relative_residual=error,
                                  interior_share=state['interior_share']))
    state['converged'] = error <= 1e-7
    if not state['converged']:
        raise RuntimeError(f'Projected CES verification failed: residual={error}')
    return error


def ces_value(record: dict, field: str) -> float:
    if field in record.get('recovered', {}):
        return float(record['recovered'][field])
    return float(record[field].X)
