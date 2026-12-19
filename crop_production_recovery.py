"""Recover missing crop observations from pinned original FAOSTAT records.

This optional bundle input fills a missing physical production observation only.
It never replaces an existing value, estimates output from feed demand, or uses
the solver's positive entry floor as a production denominator.
"""
from pathlib import Path, PureWindowsPath
import hashlib
import math
import zipfile

import numpy as np
import pandas as pd

from pasture_luc_accounts import normalize_m49
from provenance_paths import resolve_project_source

FILENAME = 'crop_production_recovery.csv'
POLICY = 'missing_crop_production_from_pinned_FAOSTAT_observation'
FIELDS = ['M49_Country_Code', 'commodity', 'year', 'production_t', 'source_item',
          'source_item_code', 'source_archive', 'source_sha256', 'source_member',
          'source_row', 'source_id', 'policy']


def _archive_path(directory, value):
    path = Path(str(value))
    if not path.is_absolute() and not PureWindowsPath(path).is_absolute():
        path = (Path(directory) / path).resolve()
    return resolve_project_source(path).resolve()


def recovery_source_files(directory):
    """Dependencies for the actual S2 input-pin set, including original bytes."""
    path = Path(directory) / FILENAME
    if not path.is_file():
        return []
    table = pd.read_csv(path)
    if not set(FIELDS) <= set(table):
        raise ValueError('Incomplete crop production recovery schema')
    return [path.resolve()] + sorted({_archive_path(directory, value)
                                     for value in table.source_archive})


def load_crop_production_recovery(directory):
    path = Path(directory) / FILENAME
    if not path.is_file():
        return pd.DataFrame(columns=FIELDS)
    table = pd.read_csv(path, dtype={'M49_Country_Code': str})
    if not set(FIELDS) <= set(table):
        raise ValueError('Incomplete crop production recovery schema')
    table['M49_Country_Code'] = table.M49_Country_Code.map(normalize_m49)
    if table.duplicated(['M49_Country_Code', 'commodity', 'year']).any():
        raise ValueError('Duplicate crop production recovery observation')
    for field in ['commodity', 'source_item', 'source_archive', 'source_sha256',
                  'source_member', 'source_id']:
        if table[field].isna().any() or table[field].astype(str).str.strip().eq('').any():
            raise ValueError('Missing crop recovery identity: ' + field)
    if not table.policy.eq(POLICY).all():
        raise ValueError('Unsupported crop production recovery policy')
    for field in ['year', 'source_item_code', 'source_row', 'production_t']:
        table[field] = pd.to_numeric(table[field], errors='coerce')
        if not np.isfinite(table[field].to_numpy(float)).all():
            raise ValueError('Nonfinite crop recovery observation: ' + field)
    if (not table.year.eq(2020).all() or table.production_t.lt(0).any()
            or table.source_row.lt(2).any()
            or not table.source_row.mod(1).eq(0).all()
            or not table.source_item_code.mod(1).eq(0).all()):
        raise ValueError('Invalid crop recovery year, row, item, or quantity')
    table['_archive'] = table.source_archive.map(lambda value: str(_archive_path(directory, value)))
    for archive, group in table.groupby('_archive', sort=False):
        original = Path(archive)
        if (group.source_sha256.nunique() != 1 or not original.is_file()
                or hashlib.sha256(original.read_bytes()).hexdigest() != group.source_sha256.iloc[0]):
            raise ValueError('Crop recovery original source hash mismatch')
        with zipfile.ZipFile(original) as source:
            for member, rows in group.groupby('source_member', sort=False):
                if member not in source.namelist() or not member.endswith('.csv'):
                    raise ValueError('Crop recovery source member missing')
                raw = pd.read_csv(source.open(member), nrows=int(rows.source_row.max()) - 1,
                                  low_memory=False)
                required = {'Area Code (M49)', 'Item Code', 'Item', 'Element', 'Year', 'Unit', 'Value'}
                if not required <= set(raw):
                    raise ValueError('Crop recovery requires original FAOSTAT normalized schema')
                for row in rows.itertuples(index=False):
                    position = int(row.source_row) - 2
                    if position >= len(raw):
                        raise ValueError('Crop recovery source row missing')
                    actual = raw.iloc[position]
                    matches = (normalize_m49(actual['Area Code (M49)']) == row.M49_Country_Code
                               and str(actual['Item']).strip() == row.source_item
                               and float(actual['Item Code']) == row.source_item_code
                               and float(actual['Year']) == row.year
                               and str(actual['Element']).strip() == 'Production'
                               and str(actual['Unit']).strip() == 't'
                               and math.isfinite(float(actual['Value']))
                               and float(actual['Value']) == row.production_t)
                    if not matches:
                        raise ValueError('Crop recovery differs from original country/item/year/element/unit/value')
    return table.drop(columns='_archive')


def apply_crop_production_recovery(stats, directory, universe, maps):
    """Fill absent observations before S2 future extension and node creation."""
    records = load_crop_production_recovery(directory)
    if records.empty:
        return stats
    production = stats['production'].copy()
    audit = []
    for row in records.itertuples(index=False):
        country = row.M49_Country_Code
        if country not in universe.countries:
            continue
        if (maps.production_by_item.get(row.source_item) != row.commodity
                or maps.area_item_to_comm.get(row.source_item) != row.commodity
                or row.commodity not in universe.commodities):
            raise ValueError('Crop recovery does not match the modeled crop dictionary')
        mask = (production.country.eq(country) & production.commodity.eq(row.commodity)
                & production.year.eq(row.year))
        existing = pd.to_numeric(production.loc[mask, 'production_t'], errors='coerce')
        if len(existing) > 1:
            raise ValueError('Duplicate existing crop production observation')
        if len(existing) and np.isinf(existing.iloc[0]):
            raise ValueError('Invalid existing crop production observation')
        if len(existing) and np.isfinite(existing.iloc[0]):
            if float(existing.iloc[0]) != row.production_t:
                raise ValueError('Crop recovery cannot replace an existing production observation')
            status = 'existing_identical_observation_retained'
        else:
            if len(existing):
                production = production.loc[~mask].copy()
            added = dict(M49_Country_Code=country, country=country,
                         iso3=universe.iso3_by_country[country], year=int(row.year),
                         commodity=row.commodity, production_t=float(row.production_t),
                         production_reference_method=POLICY,
                         crop_recovery_source_id=row.source_id,
                         crop_recovery_source_sha256=row.source_sha256,
                         crop_recovery_source_row=int(row.source_row))
            production = pd.concat([production, pd.DataFrame([added])], ignore_index=True)
            status = 'missing_production_recovered_from_original_source'
        audit.append(dict(country=country, commodity=row.commodity, year=int(row.year),
                          production_t=row.production_t, status=status,
                          source_id=row.source_id, source_sha256=row.source_sha256,
                          source_row=int(row.source_row)))
    result = dict(stats)
    result['production'] = production
    result['crop_production_recovery_audit'] = pd.DataFrame(audit)
    result['crop_production_recovery_sources'] = recovery_source_files(directory)
    return result
