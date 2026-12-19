"""Complete resident feed accounts from independently estimated whole herds.

Targets are calculated upstream from physical populations and an explicitly
sourced energy/cohort model. Resource capacities are deliberately not an input.
Missing product mass stays missing. A background account means feed has no
calibrated market-output allocation; it does not assert that output was zero.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ['M49_Country_Code', 'livestock_commodity']
HERD = ['M49_Country_Code', 'species']
POLICY = 'resident_feed_without_imputed_market_output'


def validate_dated_population_partition(row):
    """Keep the observed parent, transferred species share, and dates distinct.

    FAOSTAT stock year N covers enumerations from October N-1 to September N.
    A national parent split with another country's species share is an estimate,
    even when its parent is observed inside that reference window. The unmodelled
    sibling remains an explicit residual; it cannot become additional ducks.
    """
    methods = {'national_population_reporting_window',
               'national_parent_regional_species_share_estimate'}
    if row.method not in methods:
        return
    date = pd.to_datetime(getattr(row, 'source_reference_date', None), errors='coerce')
    if (pd.isna(date) or date.tzinfo is not None or
            date.year != row.source_year or not
            pd.Timestamp(int(row.year)-1, 10, 1) <= date < pd.Timestamp(int(row.year), 10, 1)):
        raise ValueError('Population reference date must be inside the declared FAOSTAT stock-year window')
    if row.method != 'national_parent_regional_species_share_estimate':
        return
    fields = ['source_parent_heads', 'share_species_heads', 'share_parent_heads',
              'share_source_year', 'residual_heads']
    values = {f: getattr(row, f, np.nan) for f in fields}
    if any(not np.isfinite(v) for v in values.values()):
        raise ValueError('Regional population partition requires finite parent, share and residual evidence')
    p, s, total = (values[f] for f in fields[:3])
    if p <= 0 or total <= 0 or not 0 < s < total or values['residual_heads'] <= 0:
        raise ValueError('Regional population partition cannot erase the other species')
    if not float(values['share_source_year']).is_integer() or values['share_source_year'] > row.year:
        raise ValueError('Regional population share requires its actual historical source year')
    for f in ['source_parent_species', 'share_source_country', 'share_source_id', 'residual_species']:
        v = getattr(row, f, None)
        if pd.isna(v) or not str(v).strip():
            raise ValueError('Regional population partition requires both source identities and residual species')
    if row.species == row.residual_species:
        raise ValueError('Population partition residual must be a separate species')
    if not np.isclose(row.heads, p*s/total, rtol=1e-12, atol=1e-6):
        raise ValueError('Estimated species heads disagree with the independent regional share')
    if not np.isclose(row.heads + values['residual_heads'], p, rtol=1e-12, atol=1e-6):
        raise ValueError('Estimated species plus residual must conserve the national parent')


def extend_inventory_activity_template(template, production, official_source, model_countries):
    """Audit every positive livestock activity, including absent feed-template keys.

    The key union does not create stock, output, or feed values. Missing source
    populations remain missing in the downstream inventory ledger. Include all
    mapped siblings of a species so adding milk or meat cannot drop the rest of
    its physical herd. Source-only positive stocks also need background feed.
    """
    from dmi_preparation_20261021.dmi_inventory import RAW_PRODUCT_ITEMS, DIRECT_ALIASES, SPECIAL, _m49
    if not set(KEY) <= set(template):
        raise ValueError('Activity template requires livestock keys')
    required = {'M49_Country_Code', 'commodity', 'year', 'production_t'}
    if not required <= set(production):
        raise ValueError('Activity template requires dated production')
    keys = template[KEY].copy()
    keys.M49_Country_Code = keys.M49_Country_Code.map(_m49)
    if keys.isna().any().any() or keys.duplicated(KEY).any():
        raise ValueError('Invalid or duplicate original activity-template keys')
    allowed = {_m49(c) for c in model_countries}
    if not set(keys.M49_Country_Code) <= allowed:
        raise ValueError('Activity template contains a country outside the model')
    children = {}
    for commodity in RAW_PRODUCT_ITEMS:
        children.setdefault(commodity.split(', ')[0], []).append(commodity)
    aliases = {}
    for species in children:
        names = SPECIAL[species][0] if species in SPECIAL else DIRECT_ALIASES.get(species, (species,))
        for name in names:
            if name in aliases and aliases[name] != species:
                raise ValueError('Ambiguous physical species alias')
            aliases[name] = species
    p = production.copy()
    p.M49_Country_Code = p.M49_Country_Code.map(_m49)
    p = p[p.M49_Country_Code.isin(allowed) & p.commodity.isin(RAW_PRODUCT_ITEMS) & p.year.isin([2015, 2020])]
    values = pd.to_numeric(p.production_t, errors='raise')
    if np.isinf(values).any() or values.dropna().lt(0).any():
        raise ValueError('Invalid livestock production in activity scope')
    active = {(r.M49_Country_Code, r.commodity.split(', ')[0])
              for r in p.loc[values.gt(0)].itertuples(index=False)}
    if official_source is not None:
        needed = {'M49_Country_Code', 'Item', 'Element', 'Year', 'Value'}
        if not needed <= set(official_source):
            raise ValueError('Activity scope requires normalized official stock records')
        s = official_source.copy()
        s.M49_Country_Code = s.M49_Country_Code.map(_m49)
        s = s[s.M49_Country_Code.isin(allowed) & s.Item.isin(aliases) &
              s.Element.eq('Stocks') & s.Year.isin([2015, 2020])]
        values = pd.to_numeric(s.Value, errors='raise')
        if np.isinf(values).any() or values.dropna().lt(0).any():
            raise ValueError('Invalid physical stock in activity scope')
        active.update((r.M49_Country_Code, aliases[r.Item])
                      for r in s.loc[values.gt(0)].itertuples(index=False))
    extra = [{'M49_Country_Code': country, 'livestock_commodity': commodity}
             for country, species in sorted(active) for commodity in children[species]]
    return pd.concat([keys, pd.DataFrame(extra, columns=KEY)], ignore_index=True).drop_duplicates(KEY).reset_index(drop=True)


def extend_inventory_template(template, observations, model_countries):
    """Include mapped physical cohorts omitted by the old feed-only template.

    This adds inventory keys, never product quantities or population values.
    Evidence must refer to an existing model country and dictionary species.
    """
    from dmi_preparation_20261021.dmi_inventory import RAW_PRODUCT_ITEMS
    keys = template[KEY].copy()
    children = {}
    for commodity in RAW_PRODUCT_ITEMS:
        children.setdefault(commodity.split(', ')[0], []).append(commodity)
    extra = []
    for country, species in observations[['M49_Country_Code', 'species']].drop_duplicates().itertuples(index=False, name=None):
        if country not in model_countries or species not in children:
            raise ValueError('Physical evidence requires an existing model country and mapped species')
        extra.extend({'M49_Country_Code': country, 'livestock_commodity': commodity}
                     for commodity in children[species])
    return pd.concat([keys, pd.DataFrame(extra, columns=KEY)], ignore_index=True).drop_duplicates(KEY)


def apply_physical_stock_evidence(inventory, observations):
    """Overlay reviewed physical population evidence with explicit year status.

    A carry-forward must be declared, with its true source year. This function
    never estimates populations from slaughter numbers or feed allocation.
    Subgroup shares are re-estimated separately after this parent-stock update.
    """
    a, o = inventory.copy(), observations.copy()
    fields = ['M49_Country_Code', 'species', 'year', 'heads', 'source_year',
              'method', 'source_id', 'source_locator']
    if not set(fields) <= set(o) or o.duplicated(['M49_Country_Code', 'species', 'year']).any():
        raise ValueError('Invalid physical-stock evidence keys or provenance')
    methods = {'national_physical_population', 'source_dated_physical_population_estimate',
               'dated_physical_population_carry_forward', 'dated_physical_population_backcast',
               'national_population_reporting_window', 'national_parent_regional_species_share_estimate',
               'national_inventory_not_occurring'}
    for row in o.itertuples(index=False):
        if row.method not in methods or row.year not in (2015, 2020):
            raise ValueError('Unrecognized physical population method or target year')
        if not np.isfinite(row.heads) or row.heads < 0 or not np.isfinite(row.source_year):
            raise ValueError('Missing or negative physical population evidence')
        if row.method in {'national_physical_population', 'source_dated_physical_population_estimate'} and row.year != row.source_year:
            raise ValueError('A different source year must be marked as an estimate')
        if row.method == 'dated_physical_population_carry_forward' and row.source_year > row.year:
            raise ValueError('Carry-forward cannot disguise a later census as earlier evidence')
        if row.method == 'dated_physical_population_backcast' and row.source_year <= row.year:
            raise ValueError('Backcast requires a later source year and explicit estimated transfer')
        if row.method == 'national_inventory_not_occurring' and (row.heads != 0 or row.year != row.source_year):
            raise ValueError('Not-occurring evidence must state that target year and zero')
        if not str(row.source_id).strip() or not str(row.source_locator).strip() or pd.isna(row.source_id) or pd.isna(row.source_locator):
            raise ValueError('Physical population evidence requires source and locator')
        validate_dated_population_partition(row)
        selected = a.M49_Country_Code.eq(row.M49_Country_Code) & a.parent_species.eq(row.species)
        if not selected.any():
            raise ValueError('Physical evidence has no mapped inventory account')
        y = int(row.year)
        provenance = f'{row.source_id};{row.source_locator};source_year={int(row.source_year)};target_year={y};method={row.method}'
        for idx in a.index[selected]:
            a.at[idx, f'parent_stock{y}_before_source_completion'] = a.at[idx, f'parent_stock{y}']
            a.at[idx, f'parent_stock{y}'] = float(row.heads)
            a.at[idx, f'parent_stock_method{y}'] = row.method
            a.at[idx, f'stock_source{y}'] = provenance
            for field in ['source_reference_date', 'source_parent_heads', 'source_parent_species',
                          'share_species_heads', 'share_parent_heads', 'share_source_country',
                          'share_source_year', 'share_source_id', 'residual_species', 'residual_heads']:
                value = getattr(row, field, None)
                if value is not None and pd.notna(value):
                    a.at[idx, f'physical_evidence_{field}{y}'] = value
            # Do not retain a subgroup partition based on a different parent.
            a.at[idx, f'stock{y}'] = (float(row.heads) if selected.sum() == 1 else np.nan)
            a.at[idx, 'reference_note'] = str(a.at[idx, 'reference_note']) + '; ' + provenance
            if row.heads == 0:
                a.at[idx, f'stock{y}'] = 0.
            if row.heads == 0 or selected.sum() == 1:
                a.at[idx, f'stock_method{y}'] = row.method
                a.at[idx, f'stock_share_source_year{y}'] = row.source_year
    return a


def complete_herds(accounts, targets):
    """Apply one whole-herd target while preserving its accounting partition.

    ``allocation_weight`` is supplied for every physical subgroup of a target
    herd. These are accounting fractions, not physiological intake estimates.
    Every target row must repeat the independently calculated whole-herd total
    and physical parent stock. Partial replacements are rejected, so previously
    assigned product feed cannot survive beside a second full herd estimate.
    """
    a, t = accounts.copy(), targets.copy()
    required = KEY + ['species', 'physical_parent_heads', 'target_dmi_kg',
        'allocation_weight', 'source_id', 'parameter_scope', 'source_year']
    if not set(required) <= set(t):
        raise ValueError('Incomplete independently sourced herd targets')
    if a.duplicated(KEY).any() or t.duplicated(KEY).any():
        raise ValueError('Duplicate herd or account target')
    if t.empty:
        return a, pd.DataFrame()
    for col in ['source_id', 'parameter_scope']:
        if t[col].isna().any() or t[col].astype(str).str.strip().eq('').any():
            raise ValueError('Herd targets require source and parameter provenance')
    for col in ['physical_parent_heads', 'target_dmi_kg', 'allocation_weight', 'source_year']:
        values = pd.to_numeric(t[col], errors='coerce')
        if not np.isfinite(values).all() or values.lt(0).any():
            raise ValueError('Invalid physical herd target values')
    if t.physical_parent_heads.le(0).any() or t.target_dmi_kg.le(0).any():
        raise ValueError('Whole-herd targets need positive physical stock and feed')
    if not set(map(tuple, t[KEY].to_numpy())) <= set(map(tuple, a[KEY].to_numpy())):
        raise ValueError('Herd completion cannot invent an account')
    a['annual_total_dmi_kg_before_herd_completion'] = a.annual_total_dmi_kg
    a['resident_feed_scope_policy'] = ''
    a['herd_completion_source'] = ''
    a['herd_completion_parameter_scope'] = ''
    a['herd_completion_allocation_weight'] = np.nan
    records = []
    for (country, species), target in t.groupby(HERD, sort=True):
        mask = a.M49_Country_Code.eq(country) & a.species.eq(species)
        herd = a.loc[mask]
        if set(herd.livestock_commodity) != set(target.livestock_commodity):
            raise ValueError('Whole-herd replacement must cover every account exactly once')
        if target.target_dmi_kg.nunique() != 1 or target.physical_parent_heads.nunique() != 1:
            raise ValueError('Inconsistent whole-herd total')
        parent = float(target.physical_parent_heads.iloc[0])
        known_parent = herd.parent_stock2020.dropna()
        if known_parent.empty or not np.allclose(known_parent, parent, rtol=1e-10, atol=1e-6):
            raise ValueError('Independent target changes the physical parent stock')
        if herd.stock2020.isna().any() or not np.isclose(herd.stock2020.sum(), parent, rtol=1e-10, atol=1e-6):
            raise ValueError('Physical subgroup inventory must close before herd completion')
        if not np.isclose(target.allocation_weight.sum(), 1., rtol=0, atol=1e-10):
            raise ValueError('Feed allocation weights must sum to one')
        total = float(target.target_dmi_kg.iloc[0])
        previous = float(herd.annual_total_dmi_kg.sum(min_count=1))
        for row in target.itertuples(index=False):
            idx = herd.index[herd.livestock_commodity.eq(row.livestock_commodity)][0]
            dm = total * float(row.allocation_weight)
            if dm > 0 and not a.at[idx, 'stock2020'] > 0:
                raise ValueError('Positive allocated feed requires a physical subgroup')
            if a.at[idx, 'output_t_2020'] > 0 and dm <= 0:
                raise ValueError('Positive product output cannot lose its feed account')
            a.at[idx, 'annual_total_dmi_kg'] = dm
            a.at[idx, 'annual_dmi_kg_per_head'] = dm / a.at[idx, 'stock2020'] if dm > 0 else np.nan
            old_source_dm = a.at[idx, 'dm_kg_2015']
            # Source recipe/category views must reconstruct the same new DM.
            a.at[idx, 'year_multiplier'] = dm / old_source_dm if old_source_dm > 0 else np.nan
            a.at[idx, 'estimation_method'] = 'independent_whole_herd_reference_allocation' if dm > 0 else 'inactive_reference_account'
            a.at[idx, 'source_id'] = str(row.source_id)
            a.at[idx, 'source_year'] = row.source_year
            a.at[idx, 'herd_completion_source'] = str(row.source_id)
            a.at[idx, 'herd_completion_parameter_scope'] = str(row.parameter_scope)
            a.at[idx, 'herd_completion_allocation_weight'] = row.allocation_weight
            a.at[idx, 'proxy_review_required'] = True
            if not a.at[idx, 'output_t_2020'] > 0:
                a.at[idx, 'activity_type'] = 'background'
                a.at[idx, 'resident_feed_scope_policy'] = POLICY
            a.at[idx, 'source_proxy_notes'] = (str(a.at[idx, 'source_proxy_notes']) +
                '; Independent whole-herd completion; missing product mass retained; ' + str(row.parameter_scope))
        actual = float(a.loc[mask, 'annual_total_dmi_kg'].sum())
        if not np.isclose(actual, total, rtol=1e-12, atol=1e-4):
            raise ValueError('Whole-herd feed allocation failed closure')
        records.append(dict(M49_Country_Code=country, species=species,
            physical_parent_heads=parent, before_dmi_kg=previous, after_dmi_kg=actual,
            target_dmi_kg=total, closure_residual_kg=actual-total,
            source_id=';'.join(sorted(set(target.source_id))),
            missing_output_accounts=int(herd.output_t_2020.isna().sum()),
            policy=POLICY))
    return a, pd.DataFrame(records)


def resident_scope_mask(accounts):
    """Require the explicit policy and independent target evidence together."""
    a = accounts
    if not {'resident_feed_scope_policy', 'herd_completion_source',
            'herd_completion_parameter_scope', 'herd_completion_allocation_weight'} <= set(a):
        return pd.Series(False, index=a.index)
    return (a.resident_feed_scope_policy.eq(POLICY) &
        a.estimation_method.eq('independent_whole_herd_reference_allocation') &
        a.herd_completion_source.fillna('').str.strip().ne('') &
        a.herd_completion_parameter_scope.fillna('').str.strip().ne('') &
        a.herd_completion_allocation_weight.gt(0) & a.stock2020.gt(0) &
        a.parent_stock2020.gt(0) & a.annual_total_dmi_kg.gt(0) &
        ~a.output_t_2020.gt(0))
