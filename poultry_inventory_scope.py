"""Explicit poultry population scopes and independent annual feed budgets.

An annual DOC/placement flow is not an inventory and cannot be multiplied by
365 days. This module preserves reported counts; annual mean head equivalents
are diagnostics, never substituted into the source census column. No resource
capacity or target FCR is an argument to these calculations.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


def _positive(value, label, *, zero=False):
    value = float(value)
    if not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError(f'Invalid {label}')
    return value


def _source(source, label):
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f'Missing source: {label}')
    return source


def reconcile_population_components(reported_total, components, *, rounding_heads):
    """Check a published mixed-scope aggregate without declaring it physical stock."""
    required = {'component', 'reported_heads', 'population_scope', 'source_id'}
    if not required.issubset(components.columns) or components.empty:
        raise ValueError('Population components are incomplete')
    if components.component.duplicated().any():
        raise ValueError('Population components must be disjoint and unique')
    allowed = {'annual_placements', 'point_inventory', 'multi_year_cohort_inventory'}
    if not components.population_scope.isin(allowed).all():
        raise ValueError('Unreviewed population scope')
    for row in components.itertuples():
        _positive(row.reported_heads, 'reported component', zero=True)
        _source(row.source_id, row.component)
    reported_total = _positive(reported_total, 'reported aggregate', zero=True)
    tolerance = _positive(rounding_heads, 'declared rounding', zero=True)
    residual = reported_total - float(components.reported_heads.sum())
    if abs(residual) > tolerance:
        raise ValueError('Source population aggregate does not reconcile')
    return {'reported_total': reported_total,
            'component_sum': float(components.reported_heads.sum()),
            'rounding_residual_heads': residual,
            'is_physical_point_inventory': bool(components.population_scope.eq('point_inventory').all()),
            'source_ids': components.source_id.tolist()}


def annual_placement_budget(*, reported_heads, population_scope, schedule,
                            dry_matter_fraction, source_id,
                            mortality_policy='no_feed_discount', year_days=365.):
    """Integrate one complete cycle per annual placement.

    Schedule columns: age_days, cumulative_feed_as_fed_kg, survival_fraction.
    Feed increments describe a surviving bird, and survival is interpolated
    linearly within each interval. ``interval_mean_survival`` is explicitly a
    mortality-timing estimate; ``no_feed_discount`` conservatively gives every
    placed bird the full cycle feed while retaining mortality in animal-days.
    Neither method repeats the annual count for several production cycles.
    """
    if population_scope != 'annual_placements':
        raise ValueError('Complete-cycle calculation requires annual placements')
    heads = _positive(reported_heads, 'annual placements', zero=True)
    year_days = _positive(year_days, 'year duration')
    dm = _positive(dry_matter_fraction, 'dry matter fraction')
    if dm > 1:
        raise ValueError('Dry matter fraction exceeds one')
    source_id = _source(source_id, 'annual placement budget')
    names = ['age_days', 'cumulative_feed_as_fed_kg', 'survival_fraction']
    if not set(names).issubset(schedule) or len(schedule) < 2:
        raise ValueError('A complete sourced age/feed/survival schedule is required')
    values = schedule[names].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Missing or nonfinite cycle schedule')
    age, feed, survival = values.T
    if age[0] != 0 or feed[0] != 0 or survival[0] != 1:
        raise ValueError('Cycle must start at hatch, with zero cumulative feed and full survival')
    if (np.diff(age) <= 0).any() or age[-1] > year_days:
        raise ValueError('Cycle ages must increase within one year')
    if (np.diff(feed) < 0).any() or feed[-1] <= 0:
        raise ValueError('Cumulative feed must increase')
    if (np.diff(survival) > 0).any() or (survival < 0).any() or (survival > 1).any():
        raise ValueError('Survival must decline within zero and one')
    mean_survival = (survival[:-1] + survival[1:]) / 2
    animal_days = heads * float(np.dot(np.diff(age), mean_survival))
    if mortality_policy == 'interval_mean_survival':
        cycle_feed = float(np.dot(np.diff(feed), mean_survival))
    elif mortality_policy == 'no_feed_discount':
        cycle_feed = float(feed[-1])
    else:
        raise ValueError('Unknown mortality/feed integration policy')
    return dict(reported_heads=heads, population_scope=population_scope,
                animal_days=animal_days, mean_live_head_equivalent=animal_days/year_days,
                annual_total_dmi_kg=heads*cycle_feed*dm,
                completed_cycle_days=float(age[-1]),
                expected_surviving_birds=heads*float(survival[-1]),
                cycle_feed_as_fed_kg=cycle_feed, dry_matter_fraction=dm,
                mortality_policy=mortality_policy, source_id=source_id,
                includes_breeders=False)


def whole_flock_product_budget(*, production_t, dm_per_kg_product,
                               includes_breeders, source_id):
    """Transfer an explicitly whole-flock coefficient, not a grow-out-only FCR.

    Includes the source coefficient's breeders and mortality. It must not be
    combined with a second budget for those same birds. This is a declared
    transfer estimate, not a national observation or physiological validation.
    """
    if includes_breeders is not True:
        raise ValueError('A whole-flock coefficient must explicitly include breeders')
    mass = _positive(production_t, 'product mass', zero=True)
    intensity = _positive(dm_per_kg_product, 'whole-flock dry matter intensity')
    return dict(annual_total_dmi_kg=mass*1000*intensity, includes_breeders=True,
                production_t=mass, dm_per_kg_product=intensity,
                method='source_system_whole_flock_product_intensity_transfer',
                source_id=_source(source_id, 'whole-flock coefficient'))


def resident_system_activity(activity, reviews, *, reference_year):
    """Separate slaughter output from resident whole-life production drivers.

    Reviews cover every model system of each named country. A census-backed
    absence of meat farming may remove a system's lifetime feeding driver; it
    never deletes reported food production. Eggs assigned by historical model
    shares to an absent system must transfer explicitly to a reviewed resident
    system. Countries without reviews retain their activity unchanged.
    """
    keys = ['M49_Country_Code', 'system']
    quantities = ['carcass_kg', 'egg_kg']
    required = set(keys + ['resident_policy', 'source_id', 'source_locator',
                           'source_sha256', 'start_year', 'end_year'])
    if not set(keys + quantities).issubset(activity) or not required.issubset(reviews):
        raise ValueError('Incomplete system activity or residency review')
    if activity.duplicated(keys).any() or reviews.duplicated(keys).any():
        raise ValueError('Duplicate production system residency key')
    values = activity[quantities].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Invalid original production-system activity')
    allowed = {'resident_whole_system', 'nonresident_slaughter_only'}
    if not reviews.resident_policy.isin(allowed).all():
        raise ValueError('Unknown resident-system policy')
    for country, group in reviews.groupby('M49_Country_Code'):
        if set(group.system) != set(activity.loc[activity.M49_Country_Code.eq(country), 'system']):
            raise ValueError('Residency review must cover all systems of a named country')
    out = activity.copy()
    out['resident_carcass_kg'] = out.carcass_kg
    out['resident_egg_kg'] = out.egg_kg
    out['resident_policy'] = 'original_activity_no_country_residency_review'
    out['residency_source_id'] = ''
    out['eggs_transferred_in_kg'] = 0.
    out['eggs_transferred_out_kg'] = 0.
    out['lifetime_driver_excluded_carcass_kg'] = 0.
    for row in reviews.to_dict('records'):
        for field in ['source_id', 'source_locator', 'source_sha256']:
            _source(row[field], field)
        sha = row['source_sha256']
        if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
            raise ValueError('Residency source requires a SHA256 pin')
        if not int(row['start_year']) <= reference_year <= int(row['end_year']):
            raise ValueError('Residency review does not cover the activity year')
        mask = out[keys].eq(pd.Series({key: row[key] for key in keys})).all(axis=1)
        ix = out.index[mask][0]
        out.at[ix, 'resident_policy'] = row['resident_policy']
        out.at[ix, 'residency_source_id'] = row['source_id'] + ';sha256=' + sha
        if row['resident_policy'] == 'resident_whole_system':
            continue
        eggs = float(out.at[ix, 'egg_kg'])
        if eggs > 0:
            destination = row.get('egg_transfer_system')
            target_review = reviews[reviews.M49_Country_Code.eq(row['M49_Country_Code']) &
                                    reviews.system.eq(destination)]
            if len(target_review) != 1 or target_review.iloc[0].resident_policy != 'resident_whole_system':
                raise ValueError('Positive eggs require an explicit reviewed resident destination')
            target = out.index[out.M49_Country_Code.eq(row['M49_Country_Code']) & out.system.eq(destination)][0]
            out.at[target, 'resident_egg_kg'] += eggs
            out.at[target, 'eggs_transferred_in_kg'] += eggs
            out.at[ix, 'eggs_transferred_out_kg'] = eggs
        out.at[ix, 'resident_egg_kg'] = 0.
        out.at[ix, 'resident_carcass_kg'] = 0.
        out.at[ix, 'lifetime_driver_excluded_carcass_kg'] = out.at[ix, 'carcass_kg']
    for country, group in out.groupby('M49_Country_Code'):
        if not math.isclose(group.egg_kg.sum(), group.resident_egg_kg.sum(), rel_tol=1e-12, abs_tol=1e-6):
            raise ValueError('Resident-system transfer lost or duplicated national eggs')
    return out


def apply_account_budget(accounts, reviews):
    """Apply exact pinned candidate budgets; preserve original inventory/output.

    Reviews must pin country, product, old DM and old estimation method. No
    account is discovered from a suspicious ratio, and no production/stock
    observation is silently replaced. All related DM coefficients are updated
    coherently and the original total remains available for sensitivity runs.
    """
    keys = ['M49_Country_Code', 'livestock_commodity']
    if accounts.duplicated(keys).any() or reviews.duplicated(keys).any():
        raise ValueError('Duplicate account or reviewed key')
    out = accounts.copy()
    audit = []
    for review in reviews.to_dict('records'):
        hit = out[keys].eq(pd.Series({k: review[k] for k in keys})).all(axis=1)
        if hit.sum() != 1:
            raise ValueError('Reviewed poultry account is absent')
        ix = out.index[hit][0]
        old = float(out.at[ix, 'annual_total_dmi_kg'])
        if not math.isclose(old, float(review['expected_old_dmi_kg']), rel_tol=0, abs_tol=.001):
            raise ValueError('Poultry DMI source pin changed')
        if out.at[ix, 'estimation_method'] != review['expected_old_method']:
            raise ValueError('Poultry estimation method source pin changed')
        new = _positive(review['annual_total_dmi_kg'], 'reviewed feed budget')
        source = _source(review['source_id'], 'candidate budget')
        method = _source(review['method'], 'candidate method')
        out.at[ix, 'poultry_scope_original_dmi_kg'] = old
        out.at[ix, 'poultry_scope_delta_dmi_kg'] = new-old
        out.at[ix, 'poultry_scope_source_id'] = source
        out.at[ix, 'annual_total_dmi_kg'] = new
        out.at[ix, 'estimation_method'] = method
        out.at[ix, 'source_id'] = source
        basis = review.get('intake_basis')
        if basis is None or pd.isna(basis):
            basis = 'source_scoped_whole_flock_feed_budget'
        out.at[ix, 'intake_basis'] = _source(basis, 'candidate intake basis')
        out.at[ix, 'coefficient_interpretation'] = 'reported_head_ratio_is_not_physiological_daily_DMI'
        for name, divisor in [('annual_dmi_kg_per_reported_head', 'stock2020'),
                              ('dmi_kg_per_head_yr', 'stock2020'),
                              ('annual_dmi_kg_per_head', 'stock2020')]:
            if name in out:
                denominator = float(out.at[ix, divisor])
                out.at[ix, name] = new/denominator if denominator > 0 else np.nan
        for name, scale in [('feed_dm_kg_per_t_output', 1),
                            ('feed_dm_kg_per_kg_output', 1000)]:
            if name in out:
                denominator = float(out.at[ix, 'output_t_2020']) * scale
                out.at[ix, name] = new/denominator if denominator > 0 else np.nan
        # The old allocation sensitivity is retained as an old scenario,
        # rather than mislabelled as a bound on this new source-scope budget.
        for name in ('annual_total_dmi_kg_milk_half', 'annual_total_dmi_kg_milk_double'):
            if name in out:
                out.at[ix, 'poultry_scope_original_'+name] = out.at[ix, name]
                out.at[ix, name] = new
        audit.append({**{k: review[k] for k in keys}, 'before_dmi_kg': old,
                      'after_dmi_kg': new, 'delta_dmi_kg': new-old,
                      'method': method, 'source_id': source})
    return out, pd.DataFrame(audit)
