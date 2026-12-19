"""Physical endpoint flux and annual-equivalent value of dated gross land conversions.

Coefficients price new gross conversions only. Existing forest, shifting,
historical legacy fluxes and harvested-wood products remain separate accounts.
"""
import math
from pathlib import Path
import numpy as np
import pandas as pd
from pasture_luc_accounts import gross_flows, ALL_OUT_NAMES as OUT_NAMES, normalize_m49, number, tolerance
from luc_response_adapter import run_transition_response
from luc_conversion_schedule import integer_year, normalize_path_mode, shape_power, year_shares


def annualize_gross(gross, *, base_year=2020, target_year=2080,
                    path_mode='linear_to_target', path_shape_power=2.0, other_natural_land_buffer_enabled=False,
                    afforestation_other_natural_enabled=False):
    flows = gross_flows(other_natural_land_buffer_enabled, afforestation_other_natural_enabled)
    shares = year_shares(base_year=base_year, target_year=target_year,
                         mode=path_mode, power=path_shape_power)
    rows=[]
    for row in gross.to_dict('records'):
        if 'year' in row and integer_year(row['year']) != integer_year(target_year):
            raise ValueError('Gross conversion year differs from the carbon-cost endpoint')
        for year, weight, _ in shares:
            entry={'M49_Country_Code':normalize_m49(row['M49_Country_Code']),'year':year}
            entry.update({OUT_NAMES[k]:number(row[OUT_NAMES[k]],k)*weight for k in flows})
            rows.append(entry)
    return pd.DataFrame(rows,columns=['M49_Country_Code','year']+[OUT_NAMES[k] for k in flows])


def run_gross(gross,spec):
    base_year = integer_year(spec.get('base_year', 2020), 'base_year')
    target_year = integer_year(spec['target_year'], 'target_year')
    if base_year != 2020:
        raise ValueError('SEEDS transition adapter requires a 2020 baseline')
    annual=annualize_gross(gross,base_year=base_year,
                          target_year=target_year,path_mode=spec['path_mode'],
                          path_shape_power=spec.get('path_shape_power', 2.0),
                          other_natural_land_buffer_enabled=spec.get('other_natural_land_buffer_enabled', False),
                          afforestation_other_natural_enabled=spec.get('afforestation_other_natural_enabled', False))
    from pasture_luc_accounts import check_schedule
    check_schedule(gross,annual)
    return run_transition_response(annual,cveg_by_m49=spec['cveg_by_m49'],csoil_by_m49=spec['csoil_by_m49'],
        params=spec['params'],years=list(range(base_year+1,target_year+1)),response_config=spec['response_config'],
        enable_shift=False,tau_shift=1.,harvest_intensity=0.,shift_area_mode='abs',shift_veg_frac=0.,shift_soil_frac=0.)


def price_knots(prices):
    """Validate the external policy once. A missing observation is never a zero price."""
    if prices is None:
        return {}
    if not isinstance(prices, dict):
        raise ValueError('Land carbon prices must map calendar years to prices')
    result = {}
    for key, value in prices.items():
        year = integer_year(key, 'carbon price year')
        if year in result:
            raise ValueError(f'Duplicate land carbon price year {year}')
        result[year] = number(value, f'carbon price {year}')
    return result


def valuation_schedule(spec, prices):
    """Each planting cohort receives a full planning horizon with end-of-year cash flows."""
    horizon = integer_year(spec['horizon'], 'carbon planning horizon')
    if horizon < 1:
        raise ValueError('Carbon planning horizon must be positive')
    rate = number(spec['discount_rate'], 'real discount rate')
    discount = np.power(1. + rate, -np.arange(1, horizon + 1, dtype=float))
    if discount.sum() <= 0:
        raise ValueError('Discount rate gives no finite annuity')
    knots = sorted(prices.items()) or [(spec['base_year'], 0.)]
    years, values = zip(*knots)
    cohorts = year_shares(base_year=spec['base_year'], target_year=spec['target_year'],
                          mode=spec['path_mode'], power=spec.get('path_shape_power', 2.))
    age = np.arange(horizon)
    frames = []
    for year, share, _ in cohorts:
        price = np.interp(year + age, years, values)
        frames.append(pd.DataFrame(dict(cohort_year=year, area_fraction=share, age=age,
            cash_year=year + age, price_per_tCO2=price, discount=discount,
            annuity_factor=1./discount.sum(), cash_weight=share * price * discount / discount.sum())))
    return pd.concat(frames, ignore_index=True)


def impulse_flux(gross, spec):
    """Run the original reporting kernel for one full-lived cohort at its actual scale."""
    first = spec['base_year'] + 1
    impulse = gross.assign(year=first)
    simulation = run_transition_response(impulse, cveg_by_m49=spec['cveg_by_m49'],
        csoil_by_m49=spec['csoil_by_m49'], params=spec['params'],
        years=list(range(first, first + spec['horizon'])), response_config=spec['response_config'],
        enable_shift=False, tau_shift=1., harvest_intensity=0., shift_area_mode='abs',
        shift_veg_frac=0., shift_soil_frac=0.)
    return simulation['carbon_response_annual'].assign(age=lambda df: df.year-first)


def build_coefficients(spec, prices=None):
    metric = spec.get('metric', 'annual_endpoint')
    if metric not in ('annual_endpoint', 'discounted_annual'):
        raise ValueError(f'Unknown land carbon price metric {metric!r}')
    prices = price_knots(prices)
    flows = gross_flows(spec.get('other_natural_land_buffer_enabled', False),
                        spec.get('afforestation_other_natural_enabled', False))
    rows = [dict(M49_Country_Code=normalize_m49(c), year=spec['target_year'],
                 **{OUT_NAMES[k]: 1. for k in flows}) for c in spec['countries']]
    gross = pd.DataFrame(rows)
    annual = run_gross(gross, spec)['carbon_response_annual']
    indices = ['M49_Country_Code', 'transition', 'pool']
    endpoint = annual.loc[annual.year.eq(spec['target_year'])].set_index(indices).flux_tC * (44./12.)
    schedule = None
    if metric == 'discounted_annual':
        schedule = valuation_schedule(spec, prices)
        weights = schedule.groupby('age').cash_weight.sum()
        impulse = impulse_flux(gross, spec)
        rental = (impulse.assign(value=impulse.flux_tC * (44./12.) * impulse.age.map(weights))
                  .groupby(indices).value.sum())
    else:
        rental = endpoint * prices.get(spec['target_year'], 0.)
    pools, total, rental_pools, rent = {}, {}, {}, {}
    for country in spec['countries']:
        code = normalize_m49(country)
        for flow in flows:
            key = (str(country), flow)
            for pool in ('veg', 'soil'):
                idx = (code, OUT_NAMES[flow], pool)
                pools[key + (pool,)] = float(endpoint.loc[idx])
                rental_pools[key + (pool,)] = float(rental.loc[idx])
            total[key] = pools[key + ('veg',)] + pools[key + ('soil',)]
            rent[key] = rental_pools[key + ('veg',)] + rental_pools[key + ('soil',)]
    return dict(total=total, pools=pools, rent=rent, rental_pools=rental_pools, schedule=schedule,
                metric=metric, target_year=spec['target_year'], scope='new_gross_conversions_only',
                response_config=spec['response_config'], path_mode=normalize_path_mode(spec['path_mode']),
                path_shape_power=shape_power(spec.get('path_shape_power', 2.0)))


def affine_cost_at_solution(expression):
    """Sum a solved Gurobi bill after accounting for offsetting signed charges."""
    quantities = {}
    for i in range(expression.size()):
        coefficient = expression.getCoeff(i)
        quantities.setdefault(abs(coefficient),[]).append(math.copysign(1.,coefficient)*expression.getVar(i).X)
    return math.fsum([expression.getConstant(),*(rate*math.fsum(amounts) for rate,amounts in quantities.items())])


def forest_management_from_hectares(gross, plantations, land_scale, rate):
    """Retain the hectare ledger's adjustments while avoiding per-row unit-rounding loss.

    Each pair is (original model area, independently reported hectares). A real
    difference in reported hectares is carried into the bill at the full rate.
    """
    native = []
    differences = []
    for sign, rows in ((1.,gross),(-1.,plantations)):
        for original,hectares in rows:
            native.append(sign*original)
            differences.append(sign*(hectares-original*land_scale))
    return math.fsum([math.fsum(native)*(rate*land_scale),math.fsum(differences)*rate])


def check_carbon_cost(ledger, coefficients, spec, *, prices=None, output_dir=None):
    """Recompute physical flux and monetary costs from realized hectares, separately."""
    target = spec['target_year']
    if not ledger.year.eq(target).all():
        raise ValueError('Carbon cost endpoint differs from land endpoint')
    gross = ledger.pivot(index='country', columns='direction', values='solver_area_ha').rename(columns=OUT_NAMES)
    if gross.isna().any().any():
        raise ValueError('Incomplete realized directional land account')
    gross.index = gross.index.map(normalize_m49)
    gross = gross.rename_axis('M49_Country_Code').reset_index().assign(year=target)
    annual = run_gross(gross, spec)['carbon_response_annual']
    idx = ['M49_Country_Code', 'transition', 'pool']
    actual = (annual.loc[annual.year.eq(target)].groupby(idx).flux_tC.sum() * (44./12.)).to_dict()
    endpoint_price = (prices or {}).get(target, 0.)
    schedule = coefficients['schedule']
    if schedule is not None:
        # Apply each calendar price before summing; the independent physical kernel
        # receives realized hectares, including the tail beyond the market endpoint.
        cash = impulse_flux(gross, spec)
        weights = schedule.groupby('age').cash_weight.sum()
        cash['value'] = cash.flux_tC * (44./12.) * cash.age.map(weights)
        actual_cost = cash.groupby(idx).value.sum().to_dict()
        if output_dir:
            schedule.to_csv(Path(output_dir)/'land_carbon_price_schedule.csv', index=False)
    else:
        actual_cost = {k:v*endpoint_price for k,v in actual.items()}
    checks = []
    for row in ledger.itertuples(index=False):
        for pool in ('veg','soil'):
            key = (str(row.country), row.direction, pool)
            lookup = (normalize_m49(row.country), OUT_NAMES[row.direction], pool)
            # The response kernel emits no events for an exactly inactive channel.
            observed = actual.get(lookup, 0.)
            recomputed_cost = actual_cost.get(lookup, 0.)
            area = float(row.solver_area_ha)
            predicted = coefficients['pools'][key]*area
            rent = coefficients['rental_pools'][key] if schedule is not None else coefficients['pools'][key]*endpoint_price
            cost = rent*area
            checks.append(dict(country=row.country, year=row.year, direction=row.direction, pool=pool,
                solver_area_ha=area, coefficient_tCO2_ha=coefficients['pools'][key],
                coefficient_flux_tCO2=predicted, recomputed_flux_tCO2=observed,
                residual_tCO2=observed-predicted, price_per_tCO2=endpoint_price, metric=coefficients['metric'],
                annual_cost_per_ha=rent, cost=cost, recomputed_cost=recomputed_cost,
                passed=math.isclose(observed,predicted,rel_tol=1e-9,abs_tol=1e-7)
                   and math.isclose(recomputed_cost,cost,rel_tol=1e-9,abs_tol=1e-6)))
    frame = pd.DataFrame(checks)
    if output_dir:
        frame.to_csv(Path(output_dir)/'luc_carbon_cost_checks.csv',index=False)
    if not frame.passed.all():
        raise ValueError('Directional land carbon price differs from physical cohort accounting')
    return frame


def make_carbon_spec(params,dict_v3_path,response_config,countries,*,target_year=2080,
                     path_mode='linear_to_target',path_shape_power=2.0,other_natural_land_buffer_enabled=False,
                     afforestation_other_natural_enabled=False):
    from luc_emission_module import _load_dict_v3_region,_build_region_maps,_build_country_luc_values
    region=_load_dict_v3_region(dict_v3_path)
    _,_,attrs,_=_build_region_maps(region)
    codes=[normalize_m49(c) for c in countries]
    if not params.get('cveg_lookup') or not params.get('csoil_lookup'):
        raise ValueError('Country carbon stock lookups required; no silent global-density fallback')
    veg,soil=_build_country_luc_values(codes,params['cveg_lookup'],params['csoil_lookup'],attrs)
    for code in codes:
        for pool,values in [('veg',veg),('soil',soil)]:
            if code not in values:raise ValueError(f'Missing {pool} carbon density {code}')
            for land in ('cropland','pasture','forest'):number(values[code].get(land),f'{code}/{pool}/{land}')
    if other_natural_land_buffer_enabled:
        for code in codes:
            number(veg[code].get('othernat'), f'{code}/veg/othernat')
            number(soil[code].get('othernat'), f'{code}/soil/othernat SOCref')
    year_shares(base_year=2020, target_year=target_year, mode=path_mode, power=path_shape_power)
    return dict(params=params,cveg_by_m49=veg,csoil_by_m49=soil,response_config=response_config,
                countries=list(countries),base_year=2020,target_year=integer_year(target_year),
                path_mode=normalize_path_mode(path_mode),path_shape_power=shape_power(path_shape_power),
                metric='annual_endpoint',other_natural_land_buffer_enabled=other_natural_land_buffer_enabled,
                afforestation_other_natural_enabled=afforestation_other_natural_enabled)
