"""Frozen 2020 product-DM accounts and physical livestock reference interfaces.

Model output is tonnes; feed coefficients are kg DM/t output. Inventory-
equivalent DMI is an accounting diagnostic, never a Tier 2 intake parameter.
"""
from config_paths import get_data_path
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
import hashlib
import json
import math
import numpy as np
import pandas as pd
from pasture_luc_accounts import normalize_m49
from feed_product_accounts import parameter_value, intensity_multiplier

VERSION = 'dmi_reference_20261021_v1'
KEYS = ['M49_Country_Code', 'livestock_commodity']
FILES = ('intake_accounts_2020.csv', 'product_feed_coefficients_2020.csv',
         'stock_reference_2015_2020.csv', 'production_reference_2015_2020.csv',
         'production_reference_adjustments.csv', 'gleam_source_closure.csv',
         'gleam_allocation_2015.csv', 'feed_category_accounts_2020.csv',
         'validation.json')


@lru_cache(maxsize=256)
def _hash(path, size, mtime_ns):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def file_hash(path):
    p = Path(path)
    if not p.is_file():
        return 'missing'
    st = p.stat()
    return _hash(str(p), st.st_size, st.st_mtime_ns)


def reference_fingerprint(directory):
    root = Path(directory) / 'dmi_2020'
    files = {name: file_hash(root / name) for name in FILES}
    validation = root / 'validation.json'
    sources = {}
    if validation.is_file():
        metadata = json.loads(validation.read_text(encoding='utf-8-sig'))
        from provenance_paths import source_sha256
        from config_paths import get_src_base
        for name, expected in metadata.get('source_hashes', {}).items():
            sources[name] = source_sha256(name, frozen_sha256=expected)
        # Mapping and bridge code changes must invalidate prepared caches.
        # Locate the same configured dictionary used by S2, not a duplicate.
        dictionary = Path(get_data_path('dict_v3_path'))
        sources[str(dictionary)] = file_hash(dictionary)
    code = Path(__file__).parent
    modules = ['dmi_reference.py', 'pasture_feed_contract.py', 'feed_product_accounts.py',
               'S2_0_load_data.py', 'S3_2_feed_demand.py', 'livestock_reference.py',
               'S0_61_prepare_dmi_2020.py', 'S4_0_main.py', 'gle_emissions_complete.py',
               'pasture_luc_accounts.py','feed_origin_land.py','feed_reference_calibration.py','dmi_herd_completion.py','nonresident_livestock.py',
               'product_source_scope.py','product_scope_adapter.py','production_scope.py',
               'resident_parent_activity.py','processing_output_reference.py','model_scaffold_scope.py']
    modules += [str(p.relative_to(code)) for p in (code / 'dmi_preparation_20261021').glob('*.py')]
    return dict(version=VERSION, files=files, sources=sources,
                adapter_code={name: file_hash(code / name) for name in modules})


def _read(root, name, keys):
    df = pd.read_csv(root / name, dtype={'M49_Country_Code': str})
    if 'M49_Country_Code' in df:
        df['M49_Country_Code'] = df.M49_Country_Code.map(normalize_m49)
    if not set(keys) <= set(df) or df.duplicated(keys).any():
        raise ValueError(f'DMI reference: invalid/duplicate keys in {name}')
    return df


def validate_excluded_account_scope(accounts, stock, production):
    """Keep source-less scaffold exclusions distinct from verified zero herds.

    Production decisions recheck their pinned source proof. An unknown
    inventory stays unknown in both ledgers; a policy label cannot create a
    zero stock, suppress a positive herd, or exempt positive feed demand.
    """
    from product_source_scope import validated_excluded_product_keys, POLICY as ZERO_HERD_POLICY
    from model_scaffold_scope import POLICY as SCAFFOLD_POLICY,RESIDENT_STATUS
    excluded=validated_excluded_product_keys(production)
    kinds={'excluded_unverified_product':ZERO_HERD_POLICY,'excluded_model_scaffold':SCAFFOLD_POLICY}
    indexed=stock.set_index(KEYS)
    for row in accounts[accounts.activity_type.isin(kinds)].to_dict('records'):
        key=(row['M49_Country_Code'],row['livestock_commodity']);meta=excluded.get(key,{})
        if (meta.get('product_scope_policy')!=kinds[row['activity_type']] or
                not pd.isna(row['output_t_2020']) or row['annual_total_dmi_kg']!=0):
            raise ValueError('Product exclusion lacks matching validated unknown mass and zero feed scope')
        if row['activity_type']=='excluded_unverified_product':
            if row['stock2020']!=0:
                raise ValueError('Product withdrawal lacks validated zero resident scope')
            continue
        if meta.get('product_scope_status')==RESIDENT_STATUS:
            raise ValueError('Resident scaffold herd must keep positive background feed')
        if key not in indexed.index:raise ValueError('Scaffold exclusion has no independent stock ledger row')
        inventory=indexed.loc[key]
        for field in ['stock2015','stock2020','parent_stock2015','parent_stock2020']:
            for value in [row.get(field,np.nan),inventory.get(field,np.nan)]:
                if not pd.isna(value) and (not np.isfinite(float(value)) or float(value)!=0):
                    raise ValueError('Positive or invalid physical stock prevents scaffold exclusion')
            if field in row and field in inventory:
                if pd.isna(row[field])!=pd.isna(inventory[field]):
                    raise ValueError('Scaffold exclusion must preserve unknown stock, never manufacture zero')
        for field in ['nonresident_policy','resident_parent_policy']:
            if any(pd.notna(value) and str(value).strip() for value in [row.get(field),inventory.get(field)]):
                raise ValueError('Scaffold exclusion conflicts with sourced resident/nonresident activity')
    # Every independently reviewed exclusion must have the matching activity
    # marker. Otherwise it could remain an unresolved or positive-feed account.
    for key,meta in excluded.items():
        rows=accounts[accounts.M49_Country_Code.eq(key[0])&accounts.livestock_commodity.eq(key[1])]
        if meta.get('product_scope_status')==RESIDENT_STATUS:
            if len(rows)!=1 or key not in indexed.index:raise ValueError('Resident scaffold scope lacks complete herd ledgers')
            r=rows.iloc[0];inventory=indexed.loc[key]
            if (r.activity_type!='background' or not pd.isna(r.output_t_2020) or
                    not np.isfinite(r.annual_total_dmi_kg) or r.annual_total_dmi_kg<=0):
                raise ValueError('Resident scaffold requires unknown product and positive background feed')
            for year in (2015,2020):
                expected=meta[f'product_scope_resident_stock{year}']
                for ledger in (r,inventory):
                    for field in (f'stock{year}',f'parent_stock{year}'):
                        if field not in ledger or not np.isclose(ledger[field],expected,rtol=1e-12,atol=1e-6):
                            raise ValueError('Resident scaffold source stock differs from physical ledger')
                    source_years=[ledger[field] for field in [f'stock_source_year{year}',f'stock_share_source_year{year}']
                                  if field in ledger and pd.notna(ledger[field])]
                    if (ledger.get(f'stock_method{year}')!=meta[f'product_scope_resident_stock_method{year}'] or
                            not source_years or any(value!=meta[f'product_scope_resident_source_year{year}'] for value in source_years)):
                        raise ValueError('Resident scaffold source date/method was lost')
                    if meta[f'product_scope_resident_source_id{year}'] not in str(ledger.get(f'stock_source{year}','')):
                        raise ValueError('Resident scaffold stock lost source identity')
            coefficient=r.get('annual_dmi_kg_per_head',np.nan)
            if (not np.isfinite(coefficient) or coefficient<=0 or
                    not np.isclose(coefficient*r.stock2020,r.annual_total_dmi_kg,rtol=1e-9,atol=1e-4)):
                raise ValueError('Resident scaffold feed does not close to independently sourced herd')
            for field in ('feed_dm_kg_per_t_output','feed_dm_kg_per_kg_output'):
                if pd.notna(r.get(field)) and r[field]!=0:
                    raise ValueError('Unknown scaffold product cannot drive background feed')
            continue
        if len(rows)!=1 or kinds.get(rows.iloc[0].activity_type)!=meta['product_scope_policy']:
            raise ValueError('Validated production exclusion lacks matching DMI account activity')
    return excluded


def load_reference(directory, *, require_complete=False, verify_hashes=True):
    root = Path(directory) / 'dmi_2020'
    meta = json.loads((root / 'validation.json').read_text(encoding='utf-8-sig'))
    if meta.get('reference_year') != 2020:
        raise ValueError('DMI reference must describe 2020')
    if verify_hashes:
        for name in FILES:
            expected = meta.get('output_hashes', {}).get(name)
            if expected and file_hash(root / name) != expected:
                raise ValueError(f'DMI frozen output changed: {name}; rerun its preprocessing')
        if require_complete:
            current_sources=reference_fingerprint(directory)['sources']
            changed=[name for name, expected in meta.get('source_hashes',{}).items()
                     if current_sources.get(name) != expected]
            if changed:
                raise ValueError('DMI source changed after preparation; rebuild the reference: '+str(changed))
    accounts = _read(root, 'intake_accounts_2020.csv', KEYS)
    stock = _read(root, 'stock_reference_2015_2020.csv', KEYS)
    production = _read(root, 'production_reference_2015_2020.csv',
                       ['M49_Country_Code', 'commodity', 'year'])
    if not accounts.reference_year.eq(2020).all():
        raise ValueError('Mixed reference years in DMI accounts')
    if accounts.duplicated(['M49_Country_Code', 'herd_account_id']).any():
        raise ValueError('Overlapping DMI herd accounts')
    numeric = ['annual_total_dmi_kg', 'annual_dmi_kg_per_head',
               'feed_dm_kg_per_t_output', 'feed_dm_kg_per_kg_output',
               'output_t_2020', 'stock2020']
    for c in numeric:
        accounts[c] = pd.to_numeric(accounts[c], errors='coerce')
        if (accounts[c].notna() & (~np.isfinite(accounts[c]) | accounts[c].lt(0))).any():
            raise ValueError(f'Invalid nonnegative DMI reference value: {c}')
    prod = accounts.activity_type.eq('product') & accounts.output_t_2020.gt(0)
    ready = accounts.annual_total_dmi_kg.gt(0)
    derived = prod & ready & accounts.feed_dm_kg_per_t_output.isna()
    accounts.loc[derived,'feed_dm_kg_per_t_output'] = (
        accounts.loc[derived,'annual_total_dmi_kg'] / accounts.loc[derived,'output_t_2020'])
    unit_missing = accounts.feed_dm_kg_per_kg_output.isna() & accounts.feed_dm_kg_per_t_output.notna()
    accounts.loc[unit_missing,'feed_dm_kg_per_kg_output'] = accounts.loc[unit_missing,'feed_dm_kg_per_t_output']/1000.
    good = prod & ready & accounts.feed_dm_kg_per_t_output.gt(0)
    if not np.allclose(accounts.loc[good, 'feed_dm_kg_per_t_output'],
                       1000 * accounts.loc[good, 'feed_dm_kg_per_kg_output'], rtol=1e-10, atol=1e-6):
        raise ValueError('DMI kg/kg versus kg/t conversion is inconsistent')
    if not np.allclose(accounts.loc[good, 'annual_total_dmi_kg'],
                       accounts.loc[good, 'output_t_2020'] * accounts.loc[good, 'feed_dm_kg_per_t_output'],
                       rtol=1e-9, atol=1e-4):
        raise ValueError('DMI product coefficient does not close to reference total')
    heads = ready & accounts.stock2020.gt(0) & accounts.annual_dmi_kg_per_head.notna()
    if not np.allclose(accounts.loc[heads, 'annual_total_dmi_kg'],
                       accounts.loc[heads, 'stock2020'] * accounts.loc[heads, 'annual_dmi_kg_per_head'],
                       rtol=1e-9, atol=1e-4):
        raise ValueError('Inventory-equivalent DMI is not bound to the prepared stock')
    stock_join = accounts.merge(stock[KEYS + ['stock2020']], on=KEYS, how='left',
                                suffixes=('', '_reference'))
    has_both = stock_join.stock2020.notna() & stock_join.stock2020_reference.notna()
    if not np.allclose(stock_join.loc[has_both, 'stock2020'],
                       stock_join.loc[has_both, 'stock2020_reference'], rtol=1e-10, atol=1e-6):
        raise ValueError('DMI and physical-stock ledgers differ')
    background = accounts.activity_type.eq('background') & ready
    if (background & accounts.output_t_2020.gt(0)).any():
        raise ValueError('Background activity overlaps product output')
    selected = accounts.loc[good | background].copy()
    selected['dmi_route'] = np.where(selected.activity_type.eq('product'), 'per_output', 'annual_total')
    selected.loc[selected.index.intersection(accounts.index[derived]),'dmi_route']='annual_total_to_output'
    selected['stock_basis'] = accounts.loc[selected.index, 'stock_basis']
    selected['bound_stock_head'] = selected.stock2020
    selected['reference_output_t'] = selected.output_t_2020
    selected['reference_total_dm_kg'] = selected.annual_total_dmi_kg
    from nonresident_livestock import nonresident_scope_mask
    nonresident = nonresident_scope_mask(accounts)
    if (accounts.activity_type.eq('nonresident_slaughter') & ~nonresident).any():
        raise ValueError('Nonresident livestock scope lacks zero resident stock and source evidence')
    from resident_parent_activity import resident_parent_scope_mask
    resident_parent_scope_mask(accounts)
    validate_excluded_account_scope(accounts,stock,production)
    blocked = accounts.loc[(prod & ~good) | accounts.activity_type.eq('output_unresolved') |
                           accounts.readiness.eq('unresolved')].copy()
    blocked['integration_issue'] = np.where(blocked.activity_type.eq('output_unresolved'),
        'product_scope_unresolved_not_background', 'active_account_missing_dmi_or_reference')
    egg_gap = production.production_reconciliation_gate.eq('needs_hen_egg_production_reconciliation')
    result = SimpleNamespace(root=root, accounts=accounts, intake=selected.reset_index(drop=True),
        stock=stock, production=production, gaps=blocked, egg_gaps=production.loc[egg_gap].copy(),
        metadata=meta, version=VERSION)
    if require_complete and (not blocked.empty or egg_gap.any()):
        raise ValueError(f'DMI reference incomplete: {len(blocked)} active/scope gaps and '
                         f'{int(egg_gap.sum())} egg-production gaps; see dmi_2020/remaining_dmi_gaps.csv')
    return result


def apply_production_reference(frame, reference):
    """Synchronize product quantities without editing the original FAOSTAT file."""
    out = frame.copy(); out.attrs = {}
    if 'M49_Country_Code' not in out:
        out['M49_Country_Code'] = out.country.map(normalize_m49)
    out['M49_Country_Code'] = out.M49_Country_Code.map(normalize_m49)
    keys = ['M49_Country_Code', 'commodity', 'year']
    if out.duplicated(keys).any():
        raise ValueError('Duplicate production accounts before DMI synchronization')
    out = out.set_index(keys).sort_index()
    # A CSV column with only missing values is inferred as float. Scope
    # provenance mixes text, years and amounts, so reserve object columns
    # before assigning the first withdrawn product (pandas 3 rejects upcasts).
    from product_source_scope import FIELDS
    for field in FIELDS:
        if field in reference.production:
            out[field] = (out[field].astype(object) if field in out else
                          pd.Series(index=out.index, dtype=object))
    for row in reference.production.itertuples(index=False):
        key = (row.M49_Country_Code, row.commodity, int(row.year))
        if key not in out.index:
            if (np.isfinite(row.model_original_production_t) or
                not np.isfinite(row.production_t) or row.production_t <= 0 or
                row.production_reconciliation_method not in {'same_year_exact_SCL_product_mass_with_source_flag',
                    'same_year_exact_QCL_leaf_mass_with_source_flag','GLEAM_product_mass_physical_inventory_bridge_estimate'}):
                continue
            # A source-backed missing product row must enter the same base
            # account as its DMI. Never manufacture a physical stock here.
            peers = out.loc[out.index.get_level_values('M49_Country_Code') == row.M49_Country_Code]
            out.loc[key, :] = np.nan
            out = out.sort_index()
            for col in ('country', 'iso3'):
                if col in out and not peers.empty:
                    vals = peers[col].dropna().unique()
                    if len(vals) == 1:
                        out.at[key, col] = vals[0]
        original = float(row.model_original_production_t)
        current = float(out.at[key, 'production_t'])
        prepared = float(row.production_t)
        if np.isfinite(original) and not (np.isclose(current, original, rtol=1e-9, atol=1e-6) or
                                         np.isclose(current, prepared, rtol=1e-9, atol=1e-6, equal_nan=True)):
            raise ValueError(f'Production changed since DMI preparation: {key}; rebuild DMI reference')
        out.at[key, 'production_t'] = prepared
        out.at[key, 'production_reference_method'] = row.production_reconciliation_method
        if row.production_reconciliation_method in {'withdraw_unverified_product_estimate','withdraw_unverified_model_scaffold'}:
            for field in FIELDS:
                out.at[key, field] = getattr(row, field, np.nan)
        out.at[key, 'production_scope'] = ('hen_eggs_item_1062' if row.commodity == 'Chickens, layers'
                                         else 'model_commodity')
    return out.reset_index()


def apply_stock_reference(frame, reference, *, years=(2015, 2020)):
    """Retain unknown stocks as NaN; one-head placeholders do not survive."""
    out = frame.copy(); out.attrs = {}
    if 'M49_Country_Code' not in out:
        out['M49_Country_Code'] = out.country.map(normalize_m49)
    out['M49_Country_Code'] = out.M49_Country_Code.map(normalize_m49)
    keys = ['M49_Country_Code', 'commodity', 'year']
    if out.duplicated(keys).any():
        raise ValueError('Duplicate stock accounts before DMI synchronization')
    present_years = set(out.year)
    out = out.set_index(keys).sort_index()
    from nonresident_livestock import META, OPTIONAL_META, nonresident_scope_mask
    nonresident_accounts=reference.accounts.loc[nonresident_scope_mask(reference.accounts)]
    sourced_zero_keys=(set(nonresident_accounts[KEYS].itertuples(index=False,name=None))
                      if not nonresident_accounts.empty else set())
    for row in reference.stock.to_dict('records'):
        for year in years:
            key = (row['M49_Country_Code'], row['livestock_commodity'], year)
            explicit_nonresident_zero=(year==2020 and key[:2] in sourced_zero_keys and row[f'stock{year}']==0)
            if key not in out.index and year in present_years and (row[f'stock{year}'] > 0 or explicit_nonresident_zero):
                # The older feed-only template omitted some real cohorts.
                # Retain independently sourced inventory even when no raw
                # stock row existed. A verified nonresident zero also needs
                # an explicit physical row so its source contract survives S2.
                # Unknown stock is never eligible for either insertion route.
                source = row[f'stock_source{year}']
                method = row[f'stock_method{year}']
                if pd.isna(source) or not str(source).strip() or pd.isna(method) or not str(method).strip():
                    raise ValueError('New physical-stock account lacks source provenance')
                peers = out.loc[out.index.get_level_values('M49_Country_Code') == key[0]]
                if peers.empty:
                    raise ValueError('New physical-stock account has no mapped model country')
                out.loc[key, :] = np.nan
                out = out.sort_index()
                for col in ('country', 'iso3'):
                    if col in out:
                        values = peers[col].dropna().unique()
                        if len(values) == 1:
                            out.at[key, col] = values[0]
            if key in out.index:
                out.at[key, 'stock_head'] = row[f'stock{year}']
                out.at[key, 'stock_reference_method'] = row[f'stock_method{year}']
                out.at[key, 'stock_reference_source'] = row[f'stock_source{year}']
                out.at[key, 'stock_basis'] = 'reported_inventory'
    # Preserve evidence through the real S2 stock path, not only the DMI ledger.
    scoped = nonresident_accounts
    for row in scoped.to_dict('records'):
        key = (row['M49_Country_Code'], row['livestock_commodity'], 2020)
        if key not in out.index:
            raise ValueError('Sourced nonresident livestock is missing its physical-stock row')
        for name in META + [name for name in OPTIONAL_META if name in row]:
            out.at[key, name] = row[name]
    from resident_parent_activity import META as PARENT_META, resident_parent_scope_mask
    scoped = reference.accounts.loc[resident_parent_scope_mask(reference.accounts)]
    for row in scoped.to_dict('records'):
        key = (row['M49_Country_Code'], row['livestock_commodity'], 2020)
        if key not in out.index:
            raise ValueError('Resident secondary product is missing its physical-stock row')
        for name in PARENT_META:
            out.at[key, name] = row[name]
    return out.reset_index()


def restrict_reference_countries(reference, countries):
    """Scope a validated global ledger to the explicit model universe.

    Do not infer scope from currently present rows: a genuinely selected
    country's missing stock row must still be inserted or fail its mapping
    check. The global source bundle and its provenance remain unchanged.
    """
    selected = frozenset(normalize_m49(c) for c in countries)
    if not selected:
        raise ValueError('DMI reference requires an explicit nonempty country universe')
    values = vars(reference).copy()
    for name, value in values.items():
        if isinstance(value, pd.DataFrame) and 'M49_Country_Code' in value:
            values[name] = value.loc[value.M49_Country_Code.map(normalize_m49).isin(selected)].copy()
    values['selected_countries'] = tuple(sorted(selected))
    return SimpleNamespace(**values)


def sync_statistics(stats, reference):
    stats['production'] = apply_production_reference(stats['production'], reference)
    stats['stock'] = apply_stock_reference(stats['stock'], reference)
    stats['stock_env_raw'] = stats['stock'].copy()
    # Egg yield uses the same corrected hen-egg mass and laying-hen inventory.
    q = stats['production'].set_index(['M49_Country_Code', 'commodity', 'year']).production_t
    n = stats['stock'].set_index(['M49_Country_Code', 'commodity', 'year']).stock_head
    ly = stats['livestock_yield'].copy()
    for idx, row in ly[ly.commodity.eq('Chickens, layers') & ly.year.isin([2015, 2020])].iterrows():
        code = normalize_m49(row.get('M49_Country_Code', row.country))
        key = (code, row.commodity, int(row.year))
        if key in q.index:
            heads = n.get(key, np.nan)
            ly.at[idx, 'yield_t_per_head'] = q[key] / heads if np.isfinite(heads) and heads > 0 else np.nan
    stats['livestock_yield'] = ly
    stats['dmi_reference_accounts'] = reference.accounts.copy()
    stats['dmi_reference_gaps'] = reference.gaps.copy()
    stats['dmi_stock_reference'] = reference.stock.copy()
    stats['dmi_production_reference'] = reference.production.copy()
    # Product allocated DMI is deliberately not an animal-emissions parameter.
    stats['feed_requirement'] = pd.DataFrame(columns=['M49_Country_Code', 'country', 'iso3',
        'year', 'commodity', 'feed_requirement_kg_per_head'])
    return stats


def _activity_quantities(frame, value_column, label):
    """Read the explicit M49 identity before the optional display-country label."""
    data = frame.copy()
    identity = (data['M49_Country_Code'].combine_first(data.country)
                if 'M49_Country_Code' in data else data.country)
    data['country'] = identity.map(normalize_m49)
    if data.duplicated(['country', 'commodity', 'year']).any():
        raise ValueError(f'Duplicate {label} in DMI evaluation')
    return data.set_index(['country', 'commodity', 'year'])[value_column].to_dict()


def evaluate_total_intake(intake, production, stock, years, *, scenario=None, feed_efficiency=1.):
    """Common quantity evaluator for optimizer calibration and postprocessing."""
    scenario = scenario or {}
    if not math.isfinite(feed_efficiency) or feed_efficiency <= 0:
        raise ValueError('Feed efficiency must be positive and finite')
    q = {}
    if production is not None and not production.empty:
        q = _activity_quantities(production, 'production_t', 'production')
    n = {}
    if stock is not None and not stock.empty:
        n = _activity_quantities(stock, 'stock_head', 'stock')
    rows = []
    for ref in intake.itertuples(index=False):
        c, l = ref.M49_Country_Code, ref.livestock_commodity
        for t in sorted(set(int(y) for y in years if int(y) >= 2020)):
            key = (c, l, t)
            q0 = float(ref.reference_output_t)
            is_product = ref.activity_type == 'product'
            if is_product:
                if key not in q:
                    raise ValueError(f'Missing product quantity for DMI evaluation: {key}')
                qty = float(q[key])
                if not math.isfinite(qty) or qty < 0:
                    raise ValueError(f'Invalid product quantity for DMI: {key}')
                if t == 2020 and not np.isclose(qty, q0, rtol=1e-9, atol=1e-6):
                    raise ValueError(f'DMI reference output differs from synchronized production: {key}')
                base = float(ref.feed_dm_kg_per_t_output) * qty
            else:
                if float(q.get(key, 0.) or 0.) > 0:
                    raise ValueError(f'Background DMI overlaps product activity: {key}')
                qty = 0.; base = float(ref.reference_total_dm_kg)
            multiplier = 1.
            if t > 2020:
                dm = parameter_value(scenario.get('dm_conversion_multiplier'), c, l, t)
                basis = scenario.get('feed_multiplier_basis', 'per_head')
                multiplier = (intensity_multiplier(dm,
                    parameter_value(scenario.get('yield_multiplier'), c, l, t), basis=basis)
                    if is_product else (dm if basis == 'per_head' else 1.)) / feed_efficiency
            rows.append(dict(country=c, M49_Country_Code=c, commodity=l, livestock_commodity=l,
                year=t, production_t=qty, stock_head=n.get(key, np.nan), dm_total_kg=base * multiplier,
                feed_efficiency_multiplier=multiplier, activity_type=ref.activity_type,
                dmi_route=ref.dmi_route, stock_basis=ref.stock_basis,
                reference_total_dm_kg=ref.reference_total_dm_kg,
                reference_output_t=q0, feed_dm_kg_per_t_output=ref.feed_dm_kg_per_t_output,
                herd_account_id=ref.herd_account_id, intake_source_id=ref.source_id,
                parameter_reference_year=2020))
    return pd.DataFrame(rows)


def assert_activity_contract(detail, production, base_year=2020):
    """Missing product output must never turn an unresolved herd into background."""
    if 'activity_type' not in detail:
        return  # Legacy diagnostic/test contract, whose scope predates this ledger.
    d = detail.loc[detail.year.eq(base_year)]
    if d.duplicated(['country', 'livestock_commodity']).any():
        raise ValueError('Duplicate product/background DMI accounts')
    q = production.loc[production.year.eq(base_year)].set_index(['country', 'commodity']).production_t
    for row in d.itertuples(index=False):
        amount = q.get((row.country, row.livestock_commodity), np.nan)
        if row.activity_type == 'product':
            if not np.isfinite(amount) or amount <= 0:
                raise ValueError('Product DMI lacks positive reference production')
            if not np.isclose(row.dm_total_kg, amount * row.feed_dm_kg_per_t_output, rtol=1e-9, atol=1e-4):
                raise ValueError('Product DMI coefficient and reference production differ')
        elif row.activity_type == 'background':
            if np.isfinite(amount) and amount > 0:
                raise ValueError('Background herd overlaps production')
        else:
            raise ValueError('Unresolved DMI scope cannot enter product or background coefficients')


def crop_feed_after_residue_matching(outputs, purchases):
    """Add the applied straw replacements to the independently rebuilt crop feed in fresh tonnes."""
    if not purchases:
        return outputs.crop_feed_demand
    herds = outputs.species_dm_detail.set_index(['country', 'livestock_commodity', 'year'])
    additions = []
    for (country, livestock, year, crop), amount in purchases.items():
        herd = herds.loc[(country, livestock, year)]
        activity = 1. if herd.activity_type == 'background' else herd.production_t
        additions.append(dict(M49_Country_Code=herd.M49_Country_Code, country=country,
                              iso3=herd.iso3, year=year, commodity=crop, feed_t=amount * activity))
    combined = pd.concat([outputs.crop_feed_demand, pd.DataFrame(additions)], ignore_index=True)
    keys = ['M49_Country_Code', 'country', 'iso3', 'year', 'commodity']
    return combined.groupby(keys, as_index=False, sort=False, dropna=False).feed_t.sum(min_count=1)


def check_postprocessing(outputs, production, crop_coefficients, pasture_coefficients,
                         background, *, base_year=2020, crop_feed_demand=None):
    """Reconcile linked DMI plus separately sourced fixed feed with the solver."""
    q = _activity_quantities(production, 'production_t', 'production')
    expected = {}
    for (c,f,l,t), coef in crop_coefficients.items():
        if t > base_year:
            k=('commodity_feed_t',c,f,t)
            expected[k]=expected.get(k,0.)+float(coef)*float(q.get((c,l,t),0.))
    for (c,l,t), coef in pasture_coefficients.items():
        if t > base_year:
            k=('pasture_ha',c,'__all__',t)
            expected[k]=expected.get(k,0.)+float(coef)*float(q.get((c,l,t),0.))
    for (c,f,t), amount in background.get('crop',{}).items():
        if t > base_year:
            k=('commodity_feed_t',c,f,t);expected[k]=expected.get(k,0.)+float(amount)
    for (c,t), amount in background.get('pasture',{}).items():
        if t > base_year:
            k=('pasture_ha',c,'__all__',t);expected[k]=expected.get(k,0.)+float(amount)
    actual={}
    crop_feed = outputs.crop_feed_demand if crop_feed_demand is None else crop_feed_demand
    for row in crop_feed.itertuples(index=False):
        if row.year > base_year:actual['commodity_feed_t',row.country,row.commodity,row.year]=float(row.feed_t)
    for row in outputs.grass_requirement.itertuples(index=False):
        if row.year > base_year:actual['pasture_ha',row.country,'__all__',row.year]=float(row.grass_area_need_ha)
    fixed = {('commodity_feed_t',c,f,t): float(amount)
             for (c,f,t), amount in background.get('fixed_reference_crop',{}).items()
             if t > base_year}
    rows=[]
    for key in sorted(set(expected)|set(actual)|set(fixed)):
        linked=actual.get(key,0.);reference=fixed.get(key,0.)
        lhs=expected.get(key,0.);rhs=linked+reference;tol=1e-6+1e-8*max(abs(lhs),abs(rhs))
        rows.append(dict(quantity=key[0],country=key[1],commodity=key[2],year=key[3],
            solver_requirement=lhs,recomputed_linked_requirement=linked,
            fixed_reference_requirement=reference,recomputed_requirement=rhs,
            residual=rhs-lhs,passed=abs(rhs-lhs)<=tol))
    audit=pd.DataFrame(rows)
    if not audit.empty and not audit.passed.all():
        raise ValueError('Product DMI postprocessing differs from the solver feed/pasture coefficients: '+
                         audit.loc[~audit.passed].head(10).to_json(orient='records'))
    return audit
