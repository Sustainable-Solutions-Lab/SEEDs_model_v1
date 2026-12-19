"""One bounded import/export account for unallocated cereal straw trade.

FAOSTAT item 635 is a mixed cereal straw/husk category. Its crop composition
is unknown: a named wheat-straw DM/quality grade is an explicit proxy. Known
exports debit the existing domestic cereal residue feed envelope pro rata;
only any remaining export debit is taken from imports. No crop output or land
is created. Unknown trade remains unknown in the audit, never observed zero.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from feed_extra_leaf_resources import _Tables

POOL='imported_cereal_straw_husks'
CEREAL_RESIDUES={f'residue_{x}' for x in [15,27,44,56,71,75,79,83,89,92,94,97,101,108]}
POLICY='fixed_item635_imports_known_exports_once_domestic_cereal_proportional_debit'


def _pin(path,digest):
    path=Path(path)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('Cereal straw source missing or SHA changed')
    return path


def _source_trade(path,countries):
    cols=['Area Code (M49)','Item Code','Element','Unit','Y2020']
    raw=pd.read_csv(path,usecols=cols,low_memory=False,encoding='latin1')
    raw['source_row']=raw.index
    raw=raw[raw['Item Code'].eq(635)&raw['Area Code (M49)'].isin(countries)
            &raw.Element.isin(['Import Quantity','Export Quantity'])].copy()
    if raw.duplicated(['Area Code (M49)','Element']).any() or not raw.Unit.eq('t').all():
        raise ValueError('Unique item 635 trade rows in tonnes required')
    values=pd.to_numeric(raw.Y2020,errors='raise')
    if np.isinf(values).any() or values.dropna().lt(0).any():raise ValueError('Invalid straw trade quantity')
    raw['Y2020']=values
    return raw


def _wheat_DM(path):
    parser=_Tables();parser.feed(path.read_text())
    tables=[rows for heading,rows in parser.tables if heading=='Wheat straw']
    tables=[rows for rows in tables if any(r[0]=='Dry matter' for r in rows)]
    if len(tables)!=1:raise ValueError('Unique Wheat straw quality table required')
    row=next(r for r in tables[0] if r[0]=='Dry matter')
    if row[1]!='% as fed':raise ValueError('Straw DM source has wrong units')
    fraction=float(row[2])/100.
    if not 0<fraction<=1:raise ValueError('Invalid straw dry matter grade')
    return fraction


def apply_cereal_straw_trade(supply,countries,trade_path,trade_sha256,grade_path,grade_sha256):
    """Return modified supply and one-row-per-country physical trade audit."""
    trade_path=_pin(trade_path,trade_sha256);grade_path=_pin(grade_path,grade_sha256)
    countries=list(countries)
    if len(countries)!=len(set(countries)):raise ValueError('Unique country scope required')
    required={'M49_Country_Code','source_kind','source_item','exogenous_available_dm_kg','available_dm_kg_per_t_output','other_uses_dm_kg'}
    if not required<=set(supply) or supply.duplicated(['M49_Country_Code','source_kind','source_item']).any():
        raise ValueError('Unique source supply pools required')
    if not set(countries)<=set(supply.M49_Country_Code):raise ValueError('Country scope missing from original supply')
    if supply.source_item.eq(POOL).any() or ('cereal_trade_policy' in supply and supply.cereal_trade_policy.notna().any()):
        raise ValueError('Cereal straw trade boundary already applied')
    raw=_source_trade(trade_path,set(countries));dm=_wheat_DM(grade_path)
    out=supply.copy(deep=True);audits=[];imports=[]
    for name in ['exogenous_available_dm_kg','available_dm_kg_per_t_output','other_uses_dm_kg']:
        out['before_cereal_trade_'+name]=out[name]
    out['cereal_trade_policy']=pd.Series('',index=out.index,dtype=object)
    out['cereal_trade_retained_fraction']=1.
    out['cereal_trade_domestic_export_debit_dm_kg']=0.
    for country in countries:
        r=raw[raw['Area Code (M49)'].eq(country)].set_index('Element')
        def observed(element):return float(r.at[element,'Y2020']) if element in r.index else np.nan
        i_t,e_t=observed('Import Quantity'),observed('Export Quantity')
        # No positive capacity is created by missing imports. Missing exports
        # are explicitly a no-reported-debit upper-bound convention.
        i_kg=i_t*1000*dm if np.isfinite(i_t) else 0.
        e_kg=e_t*1000*dm if np.isfinite(e_t) else 0.
        mask=out.M49_Country_Code.eq(country)&out.source_kind.eq('crop_residue')&out.source_item.isin(CEREAL_RESIDUES)
        existing=out.loc[mask,'exogenous_available_dm_kg'].to_numpy(float)
        if not np.isfinite(existing).all() or (existing<0).any():raise ValueError('Finite domestic cereal residue envelope required')
        total=float(existing.sum());debit=min(total,e_kg);fraction=max(0.,1.-debit/total) if total>0 else 1.
        for name in ['exogenous_available_dm_kg','available_dm_kg_per_t_output','other_uses_dm_kg']:
            out.loc[mask,name]=out.loc[mask,name]*fraction
        out.loc[mask,'cereal_trade_policy']=POLICY
        out.loc[mask,'cereal_trade_retained_fraction']=fraction
        out.loc[mask,'cereal_trade_domestic_export_debit_dm_kg']=existing*(1.-fraction)
        import_debit=min(i_kg,max(0.,e_kg-debit));available_import=max(0.,i_kg-import_debit)
        if np.isfinite(i_t):
            imports.append(dict(M49_Country_Code=country,source_kind='crop_residue',source_item=POOL,
                parent_commodity='__exogenous__',available_dm_kg_per_t_output=0.,
                exogenous_available_dm_kg=available_import,other_uses_dm_kg=0.,reference_year=2020,
                source_id=f'FAOSTAT_TCL_2020_item635;sha256={trade_sha256};wheat_DM_grade={dm};quality_proxy=wheat_straw',
                capacity_basis='documented_upper_bound',capacity_valid=True,
                coefficient_basis='fixed_import_quantity_no_parent_crop_generation',
                resource_boundary='foreign_import_not_domestic_residue_or_domestic_land',
                credit_boundary='single_import_pool_after_known_export_debit',
                availability_basis_note='Mixed cereal straw and husks; wheat grade proxy, not observed crop identity; unknown exports retained in audit',
                cereal_trade_policy=POLICY,cereal_trade_retained_fraction=1.,
                imports_dm_kg=i_kg,exports_dm_kg=import_debit))
        after=float(out.loc[mask,'exogenous_available_dm_kg'].sum())+available_import
        expected=max(0.,total+i_kg-e_kg)
        if not np.isclose(after,expected,rtol=1e-12,atol=1e-5):raise ValueError('Straw trade material balance failed')
        audits.append(dict(M49_Country_Code=country,imports_asfed_t=i_t,exports_asfed_t=e_t,
            import_observed=np.isfinite(i_t),export_observed=np.isfinite(e_t),dry_matter_fraction=dm,
            imports_dm_kg=i_kg,known_exports_dm_kg=e_kg,domestic_before_dm_kg=total,
            domestic_export_debit_dm_kg=debit,domestic_retained_fraction=fraction,
            domestic_after_dm_kg=total-debit,import_export_debit_dm_kg=import_debit,
            imported_available_dm_kg=available_import,export_excess_over_modeled_envelope_dm_kg=max(0.,e_kg-total-i_kg),
            export_missing_policy='unknown_not_observed_zero;no_reported_debit_upper_bound' if not np.isfinite(e_t) else 'observed_quantity_debited_once',
            import_source_row=int(r.at['Import Quantity','source_row']) if 'Import Quantity' in r.index else np.nan,
            export_source_row=int(r.at['Export Quantity','source_row']) if 'Export Quantity' in r.index else np.nan,
            nutrient_material='wheat_straw',quality_scope='explicit_mixed_cereal_straw_husks_wheat_grade_proxy',
            policy=POLICY,land_stock_changed=False))
    return pd.concat([out,pd.DataFrame(imports)],ignore_index=True),pd.DataFrame(audits)


def load_imported_roughage_reference(manifest_path,modified_supply):
    """Recompute from pinned original sources before authorizing LP identities.

    Returns the country audit. A caller should map only the existing import
    pool to ``('wheat_straw','crop_residue')``; never append its capacity twice.
    """
    manifest=json.loads(Path(manifest_path).read_text())
    if not {'original_supply','country_reference','trade','grade'}<=set(manifest.get('inputs',{})) or not {'feed_cereal_straw_trade.py','feed_extra_leaf_resources.py'}<=set(manifest.get('code_sha256',{})):
        raise ValueError('Complete straw trade source and code pins required')
    paths={name:_pin(v['path'],v['sha256']) for name,v in manifest['inputs'].items()}
    country_reference=pd.read_csv(paths['country_reference'])
    if country_reference.M49_Country_Code.duplicated().any() or set(manifest['countries'])!=set(country_reference.M49_Country_Code):
        raise ValueError('Straw trade scope differs from pinned country reference')
    for name,digest in manifest['code_sha256'].items():_pin(Path(__file__).resolve().parent/name,digest)
    original=pd.read_csv(paths['original_supply'],low_memory=False)
    expected,audit=apply_cereal_straw_trade(original,manifest['countries'],paths['trade'],manifest['inputs']['trade']['sha256'],
        paths['grade'],manifest['inputs']['grade']['sha256'])
    keys=['M49_Country_Code','source_kind','source_item'];cols=['exogenous_available_dm_kg','available_dm_kg_per_t_output','other_uses_dm_kg',
        'before_cereal_trade_exogenous_available_dm_kg','cereal_trade_domestic_export_debit_dm_kg','cereal_trade_retained_fraction']
    if modified_supply.duplicated(keys).any():raise ValueError('Duplicate modified supply pool')
    left=expected.set_index(keys).sort_index();right=modified_supply.set_index(keys).sort_index()
    if not left.index.equals(right.index):raise ValueError('Straw trade candidate source coverage changed')
    if not set(cols)<=set(right):raise ValueError('Straw trade source export debit metadata missing')
    if not np.allclose(left[cols],right[cols],rtol=1e-12,atol=1e-5,equal_nan=True):
        raise ValueError('Straw trade candidate differs from source-recomputed resource quantities')
    return audit
