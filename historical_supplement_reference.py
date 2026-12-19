"""Restore original account additive quantities from the frozen source boundary.

Only supplement demands are restored; the 702 supply pools (including swill)
remain unchanged. Inactive resident accounts are never reintroduced. A source
quantity larger than the independently estimated account DMI is a conflict,
not permission to increase DMI or silently cap the source quantity.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

KEY = ['M49_Country_Code', 'livestock_commodity']
POOL = ['M49_Country_Code', 'source_kind', 'source_item']
MATERIAL = KEY + ['source_kind', 'source_item']
POLICY = 'restore_original_source_account_additives_same_total_DM'
DOWNSCALE_POLICY = 'source_activity_downscaled_historical_supplement'


def _read_pinned(path, digest):
    path = Path(path)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Historical source missing or SHA changed')
    return pd.read_csv(path, low_memory=False)


def restore_historical_supplements(recipe, accounts, original_sources_path,
                                   original_sources_sha256, frozen_supply_path,
                                   frozen_supply_sha256, *, expected_pool_rows=702,
                                   reject_conflicts=True, demand_policy=POLICY):
    """Return recipe, account audit, and unresolved conflict rows.

    ``reject_conflicts=False`` is diagnostic only: conflicted accounts retain
    their input recipe and are explicitly returned. Such output is not a
    completed historical-reference candidate.
    """
    if demand_policy not in {POLICY, DOWNSCALE_POLICY}:
        raise ValueError('Unknown historical supplement demand policy')
    source = _read_pinned(original_sources_path, original_sources_sha256)
    frozen = _read_pinned(frozen_supply_path, frozen_supply_sha256)
    needed = POOL + ['historical_reference_dm_kg', 'exogenous_available_dm_kg',
                     'reference_year', 'capacity_basis', 'supply_policy']
    if not set(needed) <= set(frozen) or len(frozen) != expected_pool_rows or frozen.duplicated(POOL).any():
        raise ValueError('Complete unique historical supply boundary required')
    if (not frozen.reference_year.eq(2020).all()
            or not frozen.capacity_basis.eq('historical_fixed_reference').all()
            or not frozen.supply_policy.eq('fixed_2020_quantity').all()):
        raise ValueError('Invalid frozen supply policy')
    if not set(MATERIAL + ['annual_dm_kg', 'reference_year', 'source_id']) <= set(source):
        raise ValueError('Original account source metadata missing')
    if source.duplicated(MATERIAL).any() or not source.reference_year.eq(2020).all():
        raise ValueError('Original source needs unique account materials and year 2020')
    if not np.isfinite(source.annual_dm_kg).all() or source.annual_dm_kg.lt(0).any():
        raise ValueError('Invalid original source DM')
    selected = source.merge(frozen[POOL], on=POOL, how='inner', validate='many_to_one')
    totals = selected.groupby(POOL).annual_dm_kg.sum()
    check = frozen.set_index(POOL).join(totals.rename('original_account_dm_kg'))
    values = check[['historical_reference_dm_kg', 'exogenous_available_dm_kg', 'original_account_dm_kg']].to_numpy(float)
    if (not np.isfinite(values).all() or (values < 0).any()
            or not np.allclose(values[:, 0], values[:, 1], rtol=1e-12, atol=1e-6)
            or not np.allclose(values[:, 0], values[:, 2], rtol=1e-12, atol=1e-6)):
        raise ValueError('Original account quantities do not reproduce the frozen supply pools')
    if (not set(KEY + ['annual_total_dmi_kg']) <= set(accounts) or accounts.duplicated(KEY).any()
            or not set(MATERIAL + ['annual_dm_kg', 'dm_share']) <= set(recipe)
            or not recipe.index.is_unique):
        raise ValueError('Unique recipe and target account keys required')
    if not np.isfinite(recipe.annual_dm_kg).all() or recipe.annual_dm_kg.lt(0).any():
        raise ValueError('Invalid current recipe DM')
    out = recipe.copy(deep=True)
    meta = accounts.set_index(KEY)
    original = selected[selected.source_kind.eq('external_supplement')].set_index(MATERIAL)
    original_whole_dm = source.groupby(KEY).annual_dm_kg.sum()
    audit, conflicts = [], []
    for key, indices in out.groupby(KEY).groups.items():
        if key not in meta.index:
            raise ValueError('Recipe account missing target activity')
        target = float(meta.loc[key, 'annual_total_dmi_kg'])
        rows = out.loc[indices]
        current_total = float(rows.annual_dm_kg.sum())
        if not np.isfinite(target):
            if current_total > 0:
                raise ValueError('Positive recipe has unknown target DMI')
            continue
        if target < 0:
            raise ValueError('Negative target DMI')
        if target == 0:
            out.loc[indices, ['annual_dm_kg', 'dm_share']] = 0.
            audit.append(dict(zip(KEY, key)) | dict(status='inactive_not_restored', target_dm_kg=0., original_fixed_dm_kg=0.))
            continue
        original_group = original.loc[[idx for idx in original.index if idx[:2] == key]]
        supplements = rows[rows.source_kind.eq('external_supplement')]
        original_total = float(original_whole_dm.get(key, np.nan))
        scale = 1.
        if not original_group.empty and demand_policy == DOWNSCALE_POLICY:
            if not np.isfinite(original_total) or original_total <= 0:
                raise ValueError('Positive original supplements need original whole-account DMI')
            scale = min(1., target / original_total)
        row_keys = set(rows[MATERIAL].itertuples(index=False, name=None))
        if any(idx not in row_keys for idx in original_group.index):
            raise ValueError('Active original supplement material missing from current recipe')
        revised = supplements.annual_dm_kg.copy()
        for material, material_indices in supplements.groupby(MATERIAL).groups.items():
            if material in original.index:
                weights=supplements.loc[material_indices, 'annual_dm_kg']
                weights=weights/weights.sum() if weights.sum()>0 else pd.Series(1./len(weights),index=weights.index)
                revised.loc[material_indices] = weights * float(original.loc[material, 'annual_dm_kg']) * scale
        fixed = float(revised.sum())
        basal = rows.index[~rows.source_kind.eq('external_supplement')]
        basal_mass = float(rows.loc[basal, 'annual_dm_kg'].sum())
        reason = ('original_additives_exceed_independent_DMI' if fixed > target + max(1e-6, target * 1e-12)
                  else 'no_basal_recipe_for_remaining_DM' if basal_mass <= 0 and target > fixed + 1e-6 else '')
        if reason:
            conflicts.append(dict(zip(KEY, key)) | dict(reason=reason, target_dm_kg=target,
                             original_fixed_dm_kg=fixed, conflict_dm_kg=fixed-target))
            continue
        out.loc[supplements.index, 'annual_dm_kg'] = revised
        if basal_mass > 0:
            out.loc[basal, 'annual_dm_kg'] = rows.loc[basal, 'annual_dm_kg'] * max(0., target-fixed) / basal_mass
        out.loc[indices, 'dm_share'] = out.loc[indices, 'annual_dm_kg'] / target
        audit.append(dict(zip(KEY, key)) | dict(status='restored', target_dm_kg=target,
                     recipe_input_dm_kg=current_total, current_fixed_dm_kg=float(supplements.annual_dm_kg.sum()),
                     original_fixed_dm_kg=fixed, source_account_materials=len(original_group),
                     original_whole_account_dm_kg=original_total, activity_downscale_factor=scale,
                     demand_policy=demand_policy,
                     after_dm_kg=float(out.loc[indices, 'annual_dm_kg'].sum())))
    conflicts = pd.DataFrame(conflicts, columns=KEY + ['reason', 'target_dm_kg', 'original_fixed_dm_kg', 'conflict_dm_kg'])
    if reject_conflicts and not conflicts.empty:
        raise ValueError('Historical supplement restoration conflicts: ' + conflicts.to_json(orient='records'))
    out['historical_supplement_policy'] = demand_policy
    out['historical_supplement_reference_sha256'] = original_sources_sha256
    out['historical_supplement_frozen_supply_sha256'] = frozen_supply_sha256
    out['historical_supplement_input_dm_kg'] = recipe.annual_dm_kg
    out['historical_supplement_delta_dm_kg'] = out.annual_dm_kg - recipe.annual_dm_kg
    return out, pd.DataFrame(audit), conflicts
