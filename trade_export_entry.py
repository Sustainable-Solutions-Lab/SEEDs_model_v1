"""Explicit future export-origin priors, separate from the historical ledger."""
from __future__ import annotations

import numpy as np
import pandas as pd


def historical_export_entry_reference(observed: pd.DataFrame, exports: dict,
                                      production: dict, *, first_year: int,
                                      base_year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain the latest observed domestic-supported historical shipment.

    This supplies a future-origin prior, never a replacement for the base-year
    ledger. A missing/zero final year does not erase earlier observed exports.
    Shipments must fit both same-year and base-year domestic production; no
    regional estimate, epsilon flow or future observation is introduced.
    """
    result = observed.copy(deep=True)
    result['historical_export_reference_t'] = 0.
    result['historical_export_production_t'] = 0.
    result['historical_export_reference_year'] = ''
    eligible = {(row.region, row.commodity): (i, float(row.original_production))
                for i, row in observed.iterrows() if row.original_exports == 0.}
    selected = {}
    audit = []
    for (region, commodity, year), amount in sorted(exports.items()):
        key = (region, commodity)
        if key not in eligible or not first_year <= year < base_year:
            continue
        amount = float(amount)
        if not np.isfinite(amount) or amount < 0.:
            raise ValueError(f'Invalid historical export quantity: {(region, commodity, year)}')
        if amount == 0.:
            continue
        _, base_production = eligible[key]
        historical_production = production.get((region, commodity, year))
        if historical_production is None:
            status = 'missing_same_year_production'
        else:
            historical_production = float(historical_production)
            if not np.isfinite(historical_production) or historical_production < 0.:
                raise ValueError(f'Invalid historical production: {(region, commodity, year)}')
            status = ('domestic_supported_historical_export'
                      if amount <= min(historical_production, base_production)
                      else 'unresolved_export_exceeds_domestic_production')
        audit.append(dict(region=region, commodity=commodity, year=year,
            observed_exports_t=amount, observed_production_t=historical_production,
            base_production_t=base_production, status=status, selected=False))
        if status == 'domestic_supported_historical_export':
            selected[key] = len(audit)-1  # Sorted years: keep the latest supported observation.
    for key, index in selected.items():
        row = audit[index]; row['selected'] = True
        i, _ = eligible[key]
        result.loc[i, 'historical_export_reference_t'] = row['observed_exports_t']
        result.loc[i, 'historical_export_production_t'] = row['observed_production_t']
        result.loc[i, 'historical_export_reference_year'] = str(row['year'])
    columns = ['region', 'commodity', 'year', 'observed_exports_t',
               'observed_production_t', 'base_production_t', 'status', 'selected']
    return result, pd.DataFrame(audit, columns=columns)


def complete_observed_market_reference(observed: pd.DataFrame, market_pairs, *,
                                      production, imports, exports, base_year=2020):
    """Retain source coverage for markets introduced by a future food profile.

    These are source lookups, not calibrated or scenario quantities. Absent
    records remain explicitly unsupported zero export priors; they must never
    acquire the future profile's demand as an observed historical quantity.
    """
    present = set(zip(observed.region, observed.commodity))
    additions = []
    audit = []
    for country, commodity in sorted(set(market_pairs) - present):
        key = (country, commodity, base_year)
        row = dict(region=country, commodity=commodity)
        entry = dict(region=country, commodity=commodity, reference_year=base_year,
                     reason='late_market_entry_original_source_lookup')
        for name, source in [('original_production', production),
                             ('original_imports', imports), ('original_exports', exports)]:
            value = float(source.get(key, 0.))
            if not np.isfinite(value) or value < 0.:
                raise ValueError(f'Invalid original source for late market {key}/{name}: {value}')
            row[name] = value
            entry[name] = value
            entry[name + '_recorded'] = key in source
        additions.append(row)
        audit.append(entry)
    result = pd.concat([observed, pd.DataFrame(additions)], ignore_index=True) if additions else observed.copy()
    return result, pd.DataFrame(audit)


def future_export_source_reference(ledger: pd.DataFrame, observed: pd.DataFrame | None,
                                   *, mode: str = 'calibrated_only',
                                   excluded: set[tuple[str, str]] | None = None
                                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Restore eligible observed exporters only in a balanced future prior.

    A positive observed shipment is used as a domestic-origin proxy only when
    both observed and calibrated production can cover it. Possible reexports
    remain unresolved. Adding the same reference import and export preserves
    net trade, production and use; the added import is a calibration counterpart,
    not observed trade or new capacity. Existing positive export priors stay as
    calibrated. No epsilon flow is inserted.
    """
    if mode not in {'calibrated_only', 'observed_domestic_entry', 'observed_historical_domestic_entry'}:
        raise ValueError(f'Unknown export source reference mode: {mode!r}')
    future = ledger.copy(deep=True)
    columns = ['region', 'commodity', 'status', 'observed_exports_t',
               'observed_production_t', 'calibrated_production_t',
               'before_exports_t', 'after_exports_t', 'before_imports_t',
               'after_imports_t', 'before_domestic_t', 'after_domestic_t',
               'added_reference_gross_trade_t', 'entry_reference_exports_t',
               'entry_reference_year', 'entry_reference_source']
    if mode == 'calibrated_only':
        return future, pd.DataFrame(columns=columns)
    fields = ['original_production', 'original_imports', 'original_exports']
    historical_mode = mode == 'observed_historical_domestic_entry'
    if historical_mode:
        fields += ['historical_export_reference_t', 'historical_export_production_t']
    required = {'region', 'commodity', *fields}
    if observed is None or not required.issubset(observed.columns):
        raise ValueError('Observed export entry requires the preserved observed trade reference')
    if observed.duplicated(['region', 'commodity']).any():
        raise ValueError('Duplicate observed country/commodity export sources')
    values = observed[fields].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0.).any():
        raise ValueError('Observed trade sources must be finite and nonnegative')
    if historical_mode and 'historical_export_reference_year' not in observed:
        raise ValueError('Historical export reference requires its observation year')
    source_fields = fields + (['historical_export_reference_year'] if historical_mode else [])
    sources = observed.set_index(['region', 'commodity'])[source_fields].to_dict('index')
    missing = set(zip(ledger.region, ledger.commodity)) - set(sources)
    if missing:
        raise ValueError(f'Observed export reference missing market accounts: {sorted(missing)[:10]}')
    excluded = excluded or set()
    audit = []
    for i, row in future.iterrows():
        key = (row.region, row.commodity)
        source = sources[key]
        amount = source['original_exports']
        entry_year = ''
        entry_source = 'base_year_observed_exports'
        supported_production = source['original_production']
        if historical_mode and amount == 0. and source['historical_export_reference_t'] > 0.:
            amount = source['historical_export_reference_t']
            supported_production = min(supported_production, source['historical_export_production_t'])
            entry_year = source['historical_export_reference_year']
            if pd.isna(entry_year) or not str(entry_year).strip():
                raise ValueError(f'Missing historical export observation year: {key}')
            entry_source = 'latest_domestic_supported_historical_exports'
        added = 0.
        if row.exports > 0.:
            status = 'existing_calibrated_export_origin'
        elif amount == 0.:
            status = 'no_observed_export_entry'
        elif key in excluded:
            status = 'future_resident_production_scope_excluded'
        elif amount > min(supported_production, row.production):
            status = 'unresolved_export_exceeds_domestic_production'
        else:
            status = ('historical_domestic_export_entry_proxy'
                      if entry_source == 'latest_domestic_supported_historical_exports'
                      else 'observed_domestic_export_entry_proxy')
            added = float(amount)
            future.loc[i, 'exports'] = row.exports + added
            future.loc[i, 'imports'] = row.imports + added
            future.loc[i, 'domestic_sales'] = row.domestic_sales - added
        audit.append(dict(zip(columns, [*key, status, source['original_exports'],
            source['original_production'], row.production,
            row.exports, row.exports + added, row.imports, row.imports + added,
            row.domestic_sales, row.domestic_sales - added, added, amount, entry_year, entry_source])))
    return future, pd.DataFrame(audit, columns=columns)
