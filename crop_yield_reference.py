"""Optional source-pinned material-yield estimates for missing crop references.

The regional mean is a land-requirement proxy, never an observed target-country
yield or permission to produce without land. Production observations are kept.
Raw FAOSTAT row locators are one-based data rows (the header is not counted).
"""
from pathlib import Path
import hashlib
import json
import math
import zipfile

import numpy as np
import pandas as pd

from pasture_luc_accounts import normalize_m49

METHOD = 'source_pinned_regional_mean_material_yield'
FILENAME = 'crop_yield_reference.csv'
DONORS_FILENAME = 'crop_yield_reference_donors.csv'
PROVENANCE_FILENAME = 'crop_yield_reference_provenance.json'
REFERENCE_FIELDS = {'M49_Country_Code', 'commodity', 'year', 'reference_id', 'method',
    'source_material_item_code', 'area_material_item_code', 'region_field', 'region_value',
    'aggregation', 'yield_t_per_ha', 'source_id', 'source_locator', 'region_source_file',
    'region_source_sha256', 'region_source_sheet', 'target_sua_leaf_t',
    'target_quantity_source_original_t'} | {f'target_material_source_{field}'
    for field in ['archive', 'member', 'row', 'sha256']}
DONOR_FIELDS = {'reference_id', 'donor_M49_Country_Code', 'year', 'production_t', 'area_ha'} | {
    f'{prefix}_source_{field}' for prefix in ['production', 'area']
    for field in ['archive', 'member', 'row', 'sha256']}


def _path(directory, value):
    from provenance_paths import resolve_project_source
    p = resolve_project_source(str(value))
    return (p if p.is_absolute() else Path(directory) / p).resolve()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _tables(directory):
    root = Path(directory)
    if not (root / FILENAME).is_file():
        return pd.DataFrame(), pd.DataFrame()
    refs = pd.read_csv(root / FILENAME, dtype={'M49_Country_Code': str})
    donors = pd.read_csv(root / DONORS_FILENAME, dtype={'donor_M49_Country_Code': str})
    if not REFERENCE_FIELDS <= set(refs) or not DONOR_FIELDS <= set(donors):
        raise ValueError('Incomplete crop yield reference/donor schema')
    return refs, donors


def yield_reference_source_files(directory):
    """Actual files for release and preprocessing cache identity."""
    refs, donors = _tables(directory)
    if refs.empty:
        return []
    paths = {_path(directory, name) for name in [FILENAME, DONORS_FILENAME, PROVENANCE_FILENAME]}
    paths.update(_path(directory, value) for value in refs.region_source_file)
    for prefix in ['production', 'area']:
        paths.update(_path(directory, value) for value in donors[f'{prefix}_source_archive'])
    if 'target_material_source_archive' in refs:
        paths.update(_path(directory, value) for value in refs.target_material_source_archive.dropna())
    return sorted(paths)


def _finite(values, name, *, positive=True, integer=False):
    out = pd.to_numeric(values, errors='coerce')
    if (not np.isfinite(out.to_numpy(float)).all() or
            (out <= 0 if positive else out < 0).any() or
            (integer and not out.mod(1).eq(0).all())):
        raise ValueError('Invalid crop yield reference ' + name)
    return out


def _check_source_rows(checks, directory):
    """One streaming scan per original archive/member, never a scan per donor."""
    grouped = {}
    for record in checks:
        if not math.isfinite(float(record['row'])) or float(record['row']) < 1 or float(record['row']) % 1:
            raise ValueError('Invalid crop yield source row')
        archive = _path(directory, record['archive'])
        grouped.setdefault((archive, record['member']), []).append(record)
    hashes = {}
    columns = ['Area Code (M49)', 'Item Code', 'Element', 'Year', 'Unit', 'Value']
    for (archive, member), records in grouped.items():
        if archive not in hashes:
            hashes[archive] = _sha(archive)
        if any(hashes[archive] != r['sha256'] for r in records):
            raise ValueError('Crop yield original source hash mismatch')
        by_row = {}
        for r in records:
            by_row.setdefault(int(r['row']), []).append(r)
        wanted = set(by_row)
        if not wanted or min(wanted) < 1:
            raise ValueError('Invalid crop yield source row')
        with zipfile.ZipFile(archive) as source:
            if member not in source.namelist():
                raise ValueError('Crop yield source member missing')
            offset = 0
            for chunk in pd.read_csv(source.open(member), usecols=columns, chunksize=250000,
                                     low_memory=False):
                selected = sorted(k for k in wanted if offset < k <= offset + len(chunk))
                for k in selected:
                    actual = chunk.iloc[k - offset - 1]
                    for r in by_row[k]:
                        matches = (normalize_m49(actual['Area Code (M49)']) == r['country'] and
                            float(actual['Item Code']) == r['item_code'] and
                            float(actual['Year']) == r['year'] and
                            str(actual['Element']).strip() == r['element'] and
                            str(actual['Unit']).strip() == r['unit'] and
                            math.isfinite(float(actual['Value'])) and
                            math.isclose(float(actual['Value']), r['value'], rel_tol=1e-12, abs_tol=1e-9))
                        if not matches:
                            raise ValueError('Crop yield donor differs from original country/item/year/unit/value/row')
                    wanted.remove(k)
                offset += len(chunk)
                if not wanted:
                    break
        if wanted:
            raise ValueError('Crop yield source row missing')


def load_crop_yield_reference(directory):
    refs, donors = _tables(directory)
    if refs.empty:
        return refs
    receipt = json.loads(_path(directory, PROVENANCE_FILENAME).read_text())
    if (receipt.get('method') != METHOD or receipt.get('reference_sha256') != _sha(_path(directory, FILENAME)) or
            receipt.get('donors_sha256') != _sha(_path(directory, DONORS_FILENAME))):
        raise ValueError('Crop yield reference provenance hash mismatch')
    refs['M49_Country_Code'] = refs.M49_Country_Code.map(normalize_m49)
    donors['donor_M49_Country_Code'] = donors.donor_M49_Country_Code.map(normalize_m49)
    if refs.duplicated(['M49_Country_Code', 'commodity', 'year']).any() or refs.reference_id.duplicated().any():
        raise ValueError('Duplicate crop yield reference target')
    if donors.duplicated(['reference_id', 'donor_M49_Country_Code', 'year']).any():
        raise ValueError('Duplicate crop yield donor')
    if set(donors.reference_id) != set(refs.reference_id):
        raise ValueError('Crop yield donor reference mismatch')
    for frame, fields in [(refs, ['year', 'yield_t_per_ha', 'source_material_item_code', 'area_material_item_code',
                                 'target_sua_leaf_t', 'target_quantity_source_original_t', 'target_material_source_row']),
                          (donors, ['year', 'production_t', 'area_ha', 'production_source_row', 'area_source_row'])]:
        for name in fields:
            frame[name] = _finite(frame[name], name, integer=name.endswith('row') or name.endswith('code') or name == 'year')
    if not refs.year.eq(2020).all() or not donors.year.eq(2020).all():
        raise ValueError('Crop yield estimate requires the 2020 reference year')
    if not refs.method.eq(METHOD).all() or not refs.aggregation.eq('arithmetic_mean_positive_donor_yields').all():
        raise ValueError('Unsupported crop yield regional method')
    for field in ['source_id', 'source_locator', 'reference_id']:
        if refs[field].isna().any() or refs[field].astype(str).str.strip().eq('').any():
            raise ValueError('Missing crop yield ' + field)
    checks = []
    for i, row in refs.iterrows():
        # An explicit material relation is essential: these are cottonseed
        # tonnes per seed-cotton hectare, not oil-palm fruit tonnes per hectare.
        if (row.commodity, row.source_material_item_code, row.area_material_item_code) != ('Oilpalm', 329, 328):
            raise ValueError('Unsupported crop yield material/land relation')
        region_path = _path(directory, row.region_source_file)
        if _sha(region_path) != row.region_source_sha256:
            raise ValueError('Crop yield region source hash mismatch')
        regions = pd.read_excel(region_path, sheet_name=row.region_source_sheet)
        if not {'M49_Country_Code', row.region_field} <= set(regions):
            raise ValueError('Crop yield regional classification missing')
        regions['M49_Country_Code'] = regions.M49_Country_Code.map(normalize_m49)
        if regions.M49_Country_Code.duplicated().any():
            raise ValueError('Duplicate crop yield regional classification')
        mapping = regions.set_index('M49_Country_Code')[row.region_field].to_dict()
        group = donors[donors.reference_id.eq(row.reference_id)]
        if mapping.get(row.M49_Country_Code) != row.region_value or any(
                mapping.get(c) != row.region_value for c in group.donor_M49_Country_Code):
            raise ValueError('Crop yield target/donor regional membership mismatch')
        calculated = float((group.production_t / group.area_ha).mean())
        if not math.isclose(calculated, row.yield_t_per_ha, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('Crop yield differs from source-pinned donor mean')
        refs.at[i, 'computed_yield_t_per_ha'] = calculated
        refs.at[i, 'donor_count'] = len(group)
        for _, donor in group.iterrows():
            for prefix, element, unit, value, code in [
                    ('production', 'Production', 't', donor.production_t, row.source_material_item_code),
                    ('area', 'Area harvested', 'ha', donor.area_ha, row.area_material_item_code)]:
                checks.append(dict(archive=donor[f'{prefix}_source_archive'], member=donor[f'{prefix}_source_member'],
                    row=donor[f'{prefix}_source_row'], sha256=donor[f'{prefix}_source_sha256'],
                    country=donor.donor_M49_Country_Code, year=donor.year, item_code=code,
                    element=element, unit=unit, value=float(value)))
        target_prefix = 'target_material_source_'
        if target_prefix + 'archive' in refs and pd.notna(row.get(target_prefix + 'archive')):
            checks.append(dict(archive=row[target_prefix + 'archive'], member=row[target_prefix + 'member'],
                row=float(row[target_prefix + 'row']), sha256=row[target_prefix + 'sha256'],
                country=row.M49_Country_Code, year=row.year, item_code=row.source_material_item_code,
                element='Production', unit='t', value=float(row['target_sua_leaf_t'])))
    _check_source_rows(checks, directory)
    return refs


def apply_crop_yield_reference(stats, directory, universe, maps):
    records = load_crop_yield_reference(directory)
    if records.empty:
        return stats
    yields = stats['yield'].copy()
    production = stats['production']
    audit = []
    for row in records.to_dict('records'):
        country, commodity, year = row['M49_Country_Code'], row['commodity'], int(row['year'])
        if country not in universe.countries:
            continue
        if commodity not in universe.commodities or commodity not in set(maps.area_item_to_comm.values()):
            raise ValueError('Crop yield reference is outside the modeled crop dictionary')
        key = (country, commodity, year)
        def mask(frame):
            return frame.country.eq(country) & frame.commodity.eq(commodity) & frame.year.eq(year)
        quantities = pd.to_numeric(production.loc[mask(production), 'production_t'], errors='coerce')
        if len(quantities) != 1 or not np.isfinite(quantities.iloc[0]) or quantities.iloc[0] <= 0:
            raise ValueError('Crop yield reference requires one positive physical production observation')
        if not math.isclose(float(quantities.iloc[0]), row['target_quantity_source_original_t'], rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError('Crop yield target production differs from reviewed original quantity')
        existing = pd.to_numeric(yields.loc[mask(yields), 'yield_t_per_ha'], errors='coerce')
        if len(existing) > 1 or (len(existing) and (np.isinf(existing.iloc[0]) or existing.iloc[0] < 0)):
            raise ValueError('Invalid or duplicate existing crop yield')
        previous = float(existing.iloc[0]) if len(existing) else np.nan
        if math.isfinite(previous) and previous > 0:
            status = 'valid_existing_yield_retained'
        else:
            status = 'missing_yield_filled_from_source_pinned_regional_material_mean'
            yields = yields.loc[~mask(yields)].copy()
            added = dict(M49_Country_Code=country, country=country, iso3=universe.iso3_by_country[country],
                commodity=commodity, year=year, yield_t_per_ha=row['computed_yield_t_per_ha'],
                crop_yield_reference_method=METHOD, crop_yield_reference_id=row['reference_id'],
                crop_yield_reference_source_id=row['source_id'])
            yields = pd.concat([yields, pd.DataFrame([added])], ignore_index=True)
        audit.append(dict(**row, status=status, original_yield_t_per_ha=previous,
            production_t_unchanged=float(quantities.iloc[0]),
            estimated_land_ha=float(quantities.iloc[0]) / (previous if status == 'valid_existing_yield_retained' else row['computed_yield_t_per_ha']),
            estimate_boundary='regional material land-requirement proxy; not target-country observed yield or area'))
    result = dict(stats)
    result['yield'] = yields
    result['crop_yield_reference_audit'] = pd.DataFrame(audit)
    result['crop_yield_reference_sources'] = yield_reference_source_files(directory)
    return result
