"""One physical bioenergy resource pool per scenario, country, year and fuel.

Carrier rows are alternative uses of the same resource, not independent sources.
This contract preserves requested quantities and allocates feasible quantities
proportionately. It does not optimize feedstock choice or infer missing capacity.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

POOL_KEYS = ['scenario', 'M49_Country_Code', 'year', 'feedstock']
SHARED_PHYSICAL_FIELDS = [
    'resource_available_t', 'resource_available_tdm', 'competing_use_t',
    'competing_use_tdm', 'sustainable_fraction', 'dry_matter_fraction',
    'eligible_land_area_ha', 'energy_crop_area_target_ha', 'yield_tdm_per_ha',
    'resource_source', 'resource_source_id', 'resource_source_sha256',
]


def _keys(frame):
    missing = [key for key in POOL_KEYS if key not in frame]
    if missing:
        raise ValueError('Missing bioenergy resource pool keys: ' + ','.join(missing))
    for key in POOL_KEYS:
        if frame[key].isna().any():
            raise ValueError('Missing bioenergy resource pool identity: ' + key)
    for key in ['M49_Country_Code', 'feedstock']:
        if frame[key].astype(str).str.strip().eq('').any():
            raise ValueError('Empty bioenergy resource pool identity: ' + key)
    year = pd.to_numeric(frame['year'], errors='coerce')
    if (~np.isfinite(year) | year.ne(np.floor(year))).any():
        raise ValueError('Invalid bioenergy resource pool year')


def _same(group, fields):
    for field in fields:
        if field not in group:
            continue
        values = group[field]
        # Unknown cannot be silently replaced by a different row's observation.
        if values.isna().any() and not values.isna().all():
            raise ValueError('Conflicting bioenergy shared resource field: ' + field)
        if values.dropna().nunique() > 1:
            raise ValueError('Conflicting bioenergy shared resource field: ' + field)


def validate_unique_resource_rows(resources):
    """Fail before interpolation/drop-last can conceal conflicting observations.

    Exact duplicates are harmless. A different source, numeric value, category,
    or note needs explicit upstream reconciliation; row order is not a policy.
    """
    if resources.empty:
        return resources
    _keys(resources)
    repeated = resources.duplicated(POOL_KEYS, keep=False)
    for _, group in resources.loc[repeated].groupby(POOL_KEYS, dropna=False, sort=False):
        _same(group, [name for name in resources if name not in POOL_KEYS])
    return resources


def collapse_resource_pool_rows(detail):
    """Collapse carrier uses for residue mass/emission handoff, counting stock once.

    This only combines the same named physical feedstock. Different residue
    streams sharing a parent crop retain their separate scientific boundaries.
    """
    if detail.empty:
        return detail.copy()
    _keys(detail)
    copied = SHARED_PHYSICAL_FIELDS + [
        'country_name', 'feedstock_category', 'parent_commodity', 'model_commodity',
        'market_link', 'energy_basis', 'sustainable_supply_tdm', 'residue_carbon_pct',
        'residue_nitrogen_pct', 'residue_quality_n_obs', 'solver_supply_control',
    ]
    summed = ['feedstock_demand_tdm', 'feedstock_demand_t',
        'feasible_feedstock_demand_tdm', 'feasible_feedstock_demand_t',
        'resource_gap_tdm', 'resource_gap_t', 'energy_target_tj',
        'energy_supplied_tj', 'feasible_energy_supplied_tj', 'unmet_energy_tj']
    records = []
    for key, group in detail.groupby(POOL_KEYS, dropna=False, sort=False):
        _same(group, copied)
        rec = dict(zip(POOL_KEYS, key))
        for name in copied:
            if name in group:
                rec[name] = group[name].iloc[0]
        for name in summed:
            if name not in group:
                continue
            values = _series(group[name], group, name)
            if values.isna().any() and not values.isna().all():
                raise ValueError('Unknown component of bioenergy residue pool: ' + name)
            rec[name] = values.sum(min_count=1)
        for name in ['source', 'notes', 'carrier']:
            if name in group:
                rec[name] = ';'.join(sorted(set(group[name].dropna().astype(str))))
        rec['resource_pool_carrier_rows'] = len(group)
        records.append(rec)
    return pd.DataFrame(records)


def _series(values, frame, name, *, boolean=False):
    if not isinstance(values, pd.Series) or not values.index.equals(frame.index):
        raise ValueError('Bioenergy resource input must have aligned row index: ' + name)
    if boolean:
        if values.isna().any() or not values.map(lambda x: isinstance(x, (bool, np.bool_))).all():
            raise ValueError('Bioenergy resource mask must contain booleans: ' + name)
        return values.astype(bool)
    result = pd.to_numeric(values, errors='coerce')
    if ((values.notna() & result.isna()).any() or np.isinf(result).any() or result.lt(0).any()
            or values.map(lambda x: isinstance(x, (bool, np.bool_))).any()):
        raise ValueError('Invalid bioenergy resource quantity: ' + name)
    return result.astype(float)


def _market(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.lower().strip() in {'true', 'false', '1', '0', 'yes', 'no'}:
        return value.lower().strip() in {'true', '1', 'yes'}
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    raise ValueError('Invalid bioenergy market_link flag')


def _dedicated(value):
    value = str(value).lower().strip()
    return ('energy_crop' in value or 'dedicated' in value or value in {
        'short_rotation_coppice', 'miscanthus', 'switchgrass', 'eucalypt', 'poplar', 'willow'})


def allocate_shared_resource_limits(detail, demand_tdm, sustainable_supply_tdm, constrained):
    """Return aligned allocation rows and a nonduplicated physical pool audit.

    ``sustainable_supply_tdm`` is the already calculated gross resource times
    sustainable fraction minus competing use (bounded below by zero). A source
    eligible-land cap, when known for dedicated energy crops, is also binding.
    Unknown quantities remain unknown; market-linked demand remains with the
    market solver. Country-wide pools cannot be duplicated by adding a carrier
    or conversion-site label.
    """
    _keys(detail)
    if not detail.index.is_unique:
        raise ValueError('Bioenergy resource allocation requires unique row index')
    demand = _series(demand_tdm, detail, 'demand_tdm')
    supply = _series(sustainable_supply_tdm, detail, 'sustainable_supply_tdm')
    capped = _series(constrained, detail, 'constrained', boolean=True)
    market = detail['market_link'].map(_market)
    fields = [
        'feasible_tdm', 'resource_gap_tdm', 'resource_use_ratio', 'allocation_share',
        'allocated_eligible_land_ha', 'allocated_cropland_target_ha',
        'effective_pool_capacity_tdm',
    ]
    out = pd.DataFrame(np.nan, index=detail.index, columns=fields)
    audit = []
    for key, group in detail.groupby(POOL_KEYS, dropna=False, sort=False):
        idx = group.index
        _same(group, SHARED_PHYSICAL_FIELDS + ['feedstock_category', 'parent_commodity'])
        if market.loc[idx].nunique() != 1 or capped.loc[idx].nunique() != 1:
            raise ValueError('Conflicting bioenergy shared resource market/constraint scope')
        if supply.loc[idx].isna().any() != supply.loc[idx].isna().all() or supply.loc[idx].dropna().nunique() > 1:
            raise ValueError('Conflicting bioenergy shared sustainable supply')
        is_market = bool(market.loc[idx].iloc[0])
        is_capped = bool(capped.loc[idx].iloc[0])
        control=group.get('solver_supply_control',pd.Series('',index=idx)).fillna('')
        if control.nunique()!=1:raise ValueError('Conflicting solver supply control inside resource pool')
        solver_land=control.iloc[0]=='cropland_trade'
        solver_residue=control.iloc[0]=='parent_output'
        if control.iloc[0] not in {'','cropland_trade','parent_output','parent_output_verified'}:
            raise ValueError('Unknown resource solver control')
        if control.iloc[0].startswith('parent_output') and (is_market or not group.feedstock_category.eq('crop_residue').all()
                or group.parent_commodity.fillna('').str.strip().eq('').any()):
            raise ValueError('Parent-output control only applies to identified crop residues')
        if solver_land and (is_market or not group.feedstock_category.map(_dedicated).all()):
            raise ValueError('Land trade control only applies to dedicated biomass')
        cap = float(supply.loc[idx].iloc[0])
        if is_capped and (is_market or not math.isfinite(cap)):
            raise ValueError('Invalid bioenergy shared resource constraint scope')
        if not is_market and math.isfinite(cap) and not is_capped and not solver_land and not solver_residue:
            raise ValueError('Known bioenergy nonmarket resource cannot bypass its cap')
        q = demand.loc[idx]
        if len(idx) > 1 and q.isna().any():
            raise ValueError('Cannot allocate a shared bioenergy pool with unknown demand')
        total = float(q.sum(min_count=1))
        share = (q / total if total > 0 else
                 pd.Series(0.0 if total == 0 else np.nan, index=idx))
        land = float(group.get('eligible_land_area_ha', pd.Series([np.nan])).iloc[0])
        cropland = float(group.get('energy_crop_area_target_ha', pd.Series([np.nan])).iloc[0])
        crop_yield = float(group.get('yield_tdm_per_ha', pd.Series([np.nan])).iloc[0])
        for name, value in [('eligible_land_area_ha', land), ('energy_crop_area_target_ha', cropland), ('yield_tdm_per_ha', crop_yield)]:
            if math.isinf(value) or value < 0:
                raise ValueError('Invalid bioenergy shared land field: ' + name)
        dedicated = group.get('feedstock_category', pd.Series('', index=idx)).map(_dedicated)
        land_cap = land * crop_yield if dedicated.all() and math.isfinite(land) and crop_yield > 0 else np.nan
        effective = min(cap, land_cap) if is_capped and math.isfinite(land_cap) else cap
        if is_capped:
            # Preserve the original single-use minimum exactly; proportional
            # allocation is needed only when several carrier rows share a pool.
            feasible = (q.clip(upper=effective) if len(idx) == 1 else
                        q * min(1.0, effective / total) if total > 0 else q.copy())
            gap = q - feasible
        else:
            feasible = q.copy()
            gap = pd.Series(np.nan, index=idx)
        out.loc[idx, 'feasible_tdm'] = feasible
        out.loc[idx, 'resource_gap_tdm'] = gap
        out.loc[idx, 'resource_use_ratio'] = total / effective if effective > 0 else np.nan
        out.loc[idx, 'allocation_share'] = share
        out.loc[idx, 'allocated_eligible_land_ha'] = share * land
        out.loc[idx, 'allocated_cropland_target_ha'] = share * cropland
        out.loc[idx, 'effective_pool_capacity_tdm'] = effective
        actual = float(feasible.sum(min_count=1))
        audit.append(dict(zip(POOL_KEYS, key), rows=len(idx), market_link=is_market,
            constrained=is_capped, requested_tdm=total, sustainable_supply_tdm=cap,
            eligible_land_area_ha=land, eligible_land_supply_tdm=land_cap,
            energy_crop_area_target_ha=cropland, effective_capacity_tdm=effective,
            feasible_tdm=actual, resource_gap_tdm=float(gap.sum(min_count=1)),
            sources=';'.join(sorted(set(group.get('source', pd.Series(dtype=str)).dropna().astype(str)))),
            status='residue_parent_solver_required' if solver_residue else 'land_trade_solver_required' if solver_land else 'market_solver_demand' if is_market else ('shared_cap_applied' if is_capped else 'unknown_resource_cap')))
    return out, pd.DataFrame(audit)
