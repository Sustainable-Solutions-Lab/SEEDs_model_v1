"""Auditable USDA PSD feed references with explicit marketing-year boundaries.

PSD feed-and-waste is a reference upper bound, never a measurement of animal
intake. Complete same-vintage balances are checked before a quantity can be
used. This adapter neither creates unknown flows nor replaces an existing
country/material reference with a larger value.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


COMMODITIES = {
    'Wheat': (15, 'Wheat', 'grain'),
    'Barley': (44, 'Barley', 'grain'),
    'Corn': (56, 'Maize (corn)', 'grain'),
    'Rye': (71, 'Rye', 'grain'),
    'Oats': (75, 'Oats', 'grain'),
    'Millet': (79, 'Millet', 'grain'),
    'Sorghum': (83, 'Sorghum', 'grain'),
    'Meal, Soybean': (238, 'Cake of soya beans', 'meal'),
    'Meal, Peanut': (245, 'Cake of groundnuts', 'meal'),
    'Meal, Copra': (253, 'Cake of copra', 'meal'),
    'Meal, Palm Kernel': (259, 'Cake of palm kernels', 'meal'),
    'Meal, Sunflowerseed': (269, 'Cake of sunflower seed', 'meal'),
    'Meal, Rapeseed': (272, 'Cake of rape or colza seed', 'meal'),
    'Meal, Cottonseed': (332, 'Cake of cottonseed', 'meal'),
    'Meal, Linseed': (335, 'Cake of linseed', 'meal'),
}


def build_psd_references(source, *, country_map, market_year, model_year=2020):
    """Return closed material references and a rejection audit for one MY.

    ``Calendar_Year`` and ``Month`` are retained as source metadata and are not
    used to select the consumption period. ``market_year`` is never silently
    represented as a calendar-year observation. All mass rows must use the
    source's explicit 1000 MT unit. Trade-year imports/exports, soymeal-equivalent
    aggregates, crush and extraction rates are not additional physical supplies.
    """
    required = {'Country_Name', 'Country_Code', 'Commodity_Description',
                'Commodity_Code', 'Market_Year', 'Calendar_Year', 'Month',
                'Attribute_Description', 'Unit_Description', 'Value',
                'source_table', 'source_row'}
    if not required.issubset(source):
        raise ValueError('Incomplete PSD source columns')
    if not isinstance(market_year, int) or not isinstance(model_year, int):
        raise ValueError('Explicit integer marketing and model years required')
    if len(set(country_map.values())) != len(country_map):
        raise ValueError('Country mapping must be one-to-one')
    if any(not isinstance(c, str) or len(c) != 4 or not c.startswith("'") or not c[1:].isdigit() for c in country_map.values()):
        raise ValueError('Country mapping must use canonical M49 identifiers')
    d = source[source.Country_Name.isin(country_map) & source.Market_Year.eq(market_year)].copy()
    rows, audit = [], []
    base = ['Beginning Stocks', 'Production', 'Imports', 'Exports',
            'Ending Stocks', 'Domestic Consumption', 'Total Supply', 'Total Distribution']
    for (country, commodity), g in d.groupby(['Country_Name', 'Commodity_Description'], sort=True):
        context = dict(M49_Country_Code=country_map[country], country=country,
                       commodity=commodity, market_year=market_year)
        if commodity not in COMMODITIES:
            audit.append(dict(**context, status='excluded_unmapped_material_or_aggregate'))
            continue
        code, item, kind = COMMODITIES[commodity]
        feed_name = 'Feed Dom. Consumption' if kind == 'grain' else 'Feed Waste Dom. Cons.'
        other_names = ['FSI Consumption'] if kind == 'grain' else ['Food Use Dom. Cons.', 'Industrial Dom. Cons.']
        names = base+[feed_name]+other_names
        v = g[g.Attribute_Description.isin(names)]
        if v.Attribute_Description.duplicated().any():
            raise ValueError('Duplicate PSD country/material/marketing-year attribute')
        missing = set(names)-set(v.Attribute_Description)
        numeric = pd.to_numeric(v.Value, errors='coerce')
        if missing or not np.isfinite(numeric).all() or numeric.lt(0).any() or not v.Unit_Description.eq('(1000 MT)').all():
            audit.append(dict(**context, status='rejected_incomplete_or_invalid_balance',
                              missing_attributes=';'.join(sorted(missing))))
            continue
        if any(g[c].nunique(dropna=False) != 1 for c in ['Country_Code', 'Commodity_Code', 'Calendar_Year', 'Month', 'source_table']):
            audit.append(dict(**context, status='rejected_mixed_source_identity_or_revision'))
            continue
        values = dict(zip(v.Attribute_Description, numeric*1000.))
        supply = values['Beginning Stocks']+values['Production']+values['Imports']
        distribution = values['Exports']+values['Ending Stocks']+values['Domestic Consumption']
        other = sum(values[n] for n in other_names)
        feed = values[feed_name]
        residuals = [supply-distribution, supply-values['Total Supply'],
                     distribution-values['Total Distribution'],
                     values['Domestic Consumption']-feed-other]
        # Arithmetic closure only; no inventory/supply relaxation to get a fit.
        tolerance = max(1e-5, 1e-10*max(supply, distribution))
        if any(abs(x) > tolerance for x in residuals):
            audit.append(dict(**context, status='rejected_balance_not_closed',
                              maximum_balance_residual_t=max(map(abs, residuals))))
            continue
        reference_id = (f'USDA_PSD_MY{market_year};commodity={int(g.Commodity_Code.iloc[0])};'
                        f'country={g.Country_Code.iloc[0]};model_year={model_year};'
                        'explicit_MY_to_CY_reference_proxy;feed_residual_or_waste_upper_bound')
        row = dict(M49_Country_Code=country_map[country], **{'Item Code': code, 'Item': item},
                   Feed=feed, available_for_feed_t=feed, capacity_valid=True,
                   balance_valid=True, feed_observed=False,
                   recorded_competing_uses_t=other,
                   reference_year=market_year, model_year=model_year,
                   reference_year_basis='local_marketing_year_not_calendar_year',
                   source_id=reference_id, source_feed_attribute=feed_name,
                   capacity_basis='independent_PSD_feed_residual_or_waste_reference_upper_bound',
                   source_rows=';'.join(str(int(x)) for x in v.source_row),
                   source_table=g.source_table.iloc[0], source_country_code=g.Country_Code.iloc[0],
                   source_commodity_code=int(g.Commodity_Code.iloc[0]),
                   source_revision_calendar_year=int(g.Calendar_Year.iloc[0]),
                   source_revision_month=int(g.Month.iloc[0]),
                   balance_residual_t=residuals[0],
                   maximum_balance_residual_t=max(map(abs, residuals)),
                   missing_flows_imputed_to_zero=0)
        # Original source attributes retain their own names: FSI is not
        # mislabeled as human food, seed or industrial use alone.
        row.update({'psd_'+n: value for n, value in values.items()})
        rows.append(row)
        audit.append(dict(**context, status='closed_reference',
                          source_feed_reference_t=feed,
                          maximum_balance_residual_t=max(map(abs, residuals))))
    return pd.DataFrame(rows), pd.DataFrame(audit)


def add_missing_references(current, candidates):
    """Keep all existing national material quantities and select no maxima."""
    keys = ['M49_Country_Code', 'Item Code']
    if current.duplicated(keys).any() or candidates.duplicated(keys).any():
        raise ValueError('Duplicate country/material reference')
    tagged = candidates.merge(current[keys].assign(_existing=True), on=keys, how='left')
    additions = tagged[tagged._existing.isna()].drop(columns='_existing')
    rejected_overlap = tagged[tagged._existing.notna()].drop(columns='_existing')
    result = pd.concat([current, additions], ignore_index=True)
    pd.testing.assert_frame_equal(result.iloc[:len(current)][current.columns].reset_index(drop=True),
                                  current.reset_index(drop=True), check_dtype=False)
    return result, additions, rejected_overlap
