"""Land shared by the seed-cotton farm and its marketed cottonseed coproduct."""
from __future__ import annotations

import math


def bind_oilcrop_land(farms: list[dict], idx: dict, base_year: int) -> dict:
    """Attach the exclusive non-cotton land slope to the existing oilcrop market."""
    joint = {}
    for farm in farms:
        country, year = farm['country'], farm['year']
        key = country, 'Oilpalm', year
        row = idx.get(key)
        reference = idx.get((country, 'Oilpalm', base_year))
        local_oil = float(reference['Q0']) if reference else 0.
        land_without_marketed_production = farm['other_oilcrops_base_ha'] > 0. and local_oil == 0.
        if not (farm['cotton_area_ha'] > 0 or farm['cotton_area_base_ha'] > 0
                or farm['cottonseed_food_balance_reference_t'] > 0 or land_without_marketed_production):
            continue
        farm = dict(farm)
        joint[country,year] = farm
        # A cotton field can grow fibre where there is no marketed oilcrop account.
        if not math.isfinite(farm['other_oilcrops_base_t']):
            if local_oil or farm['cottonseed_food_balance_reference_t'] > 0:
                raise ValueError(f'Missing oilcrop/cottonseed partition for {key} with {local_oil} t')
            other_t = 0.
        else:
            other_t = float(farm['other_oilcrops_base_t'])
        recorded_ha = farm['other_oilcrops_base_ha']
        if other_t > 0 and not (math.isfinite(recorded_ha) and recorded_ha > 0):
            raise ValueError(f'Missing non-cotton oilcrop area for {key} with {other_t} t')
        other_ha = float(recorded_ha) if math.isfinite(recorded_ha) else 0.
        # Reproduce FBS at the base year. Only cottonseed actually attributable
        # to a domestic field changes with its harvest. Imported lint has no seed.
        fbs_seed = farm['cottonseed_food_balance_reference_t']
        primary = farm['cottonseed_primary_reference_t']
        if not math.isfinite(fbs_seed):
            if local_oil != 0.:
                raise ValueError(f'Missing cottonseed FBS reference for a live oilcrop market {key}')
            fbs_seed = 0.  # No reported oilcrop market; the seed stays outside it.
        domestic_base = primary if math.isfinite(primary) else 0.
        marketed_fraction = min(fbs_seed,domestic_base)/domestic_base if domestic_base > 0. else 0.
        fixed_difference = max(0.,fbs_seed-domestic_base)
        marketed_seed = farm['cottonseed_supply_t'] * marketed_fraction
        fixed_supply = marketed_seed + fixed_difference
        if not math.isclose(fbs_seed+other_t,local_oil,rel_tol=1e-10,abs_tol=.001):
            raise ValueError(f'Oilcrop model reference differs from the FBS partition for {key}: '
                             f'{local_oil} vs {fbs_seed}+{other_t}')
        farm.update(marketed_seed_fraction=marketed_fraction, marketed_domestic_cottonseed_t=marketed_seed,
                    fbs_excess_fixed_t=fixed_difference, fixed_supply_t=fixed_supply)
        if other_t > 0:
            if row is None:
                raise ValueError(f'Missing oilcrop market for {key} with positive residual production')
            relative_yield = row['yield0'] / reference['yield0']
            if not math.isfinite(relative_yield) or relative_yield <= 0:
                raise ValueError(f'Invalid oilcrop physical yield change for {key}: {relative_yield}')
            slope = other_ha / (other_t * relative_yield)
        else:
            slope = 0.
        farm.update(other_reference_t=other_t, other_reference_ha=other_ha,
                    other_ha_per_t=slope, unmarketed_other_area_ha=other_ha if other_t == 0 else 0.)
        farm['oilcrop_market_account'] = row is not None
        if year == base_year:
            farm['historical_oilcrop_supply_t'] = local_oil
        if row is not None:
            row.update(fixed_supply_t=farm['fixed_supply_t'], other_reference_t=other_t,
                       other_ha_per_t=slope)
    return joint


def realized_joint_accounts(joint: dict, gross_supply: dict) -> list[dict]:
    rows = []
    for (country,year), farm in joint.items():
        key = country, 'Oilpalm', year
        if key in gross_supply:
            oil_t = gross_supply[key]
            source = 'solved_market'
        elif not farm['oilcrop_market_account']:
            oil_t = 0.
            source = 'no_market_account'
        elif 'historical_oilcrop_supply_t' in farm:
            # Future-only markets carry the historical production in their calibrated node.
            oil_t = farm['historical_oilcrop_supply_t']
            source = 'historical_market_reference'
        else:
            raise ValueError(f'Missing solved oilcrop supply for {country}/{year}')
        residual = oil_t - farm['fixed_supply_t']
        if residual < -max(1e-5,abs(oil_t)*1e-9):
            raise ValueError(f'Solved oilcrop supply below its joint output for {country}/{year}: {residual} t')
        physical_t = max(0.,residual)
        rows.append(dict(farm, oilcrop_supply_t=oil_t, oilcrop_supply_source=source, oilcrop_less_fixed_raw_t=residual,
                         other_oilcrops_supply_t=physical_t, other_oilcrops_area_ha=(
                             farm['unmarketed_other_area_ha'] + physical_t*farm['other_ha_per_t'])))
    return rows
