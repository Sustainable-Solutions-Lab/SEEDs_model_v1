"""Restore domestic residue generation without duplicating a fixed supply.

The input envelope is a source-based 2020 feed availability, not total plant
biomass. Its retained-use fraction is held constant as parent output changes.
Known exports remain a separately disclosed fixed competing use. Crops outside
the model retain their explicit external boundary; they are not renamed as a
modelled parent or assigned an invented output.
"""
from pathlib import Path
from io import BytesIO
import hashlib

import numpy as np
import pandas as pd

POLICY = 'domestic_residue_source_envelope_per_actual_2020_parent_output'
KEY = ['M49_Country_Code', 'source_kind', 'source_item']


def restore_residue_production_links(supply, production_path, production_sha256):
    """Return a supply copy and exact baseline reconstruction audit.

    Only supplied named-parent crop-residue rows are converted. Callers select
    the actual model country/resource scope before this operation. Missing or
    zero reference output cannot support a positive domestic residue budget.
    """
    path = Path(production_path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != production_sha256:
        raise ValueError('Actual parent production source hash changed')
    production = pd.read_csv(path, low_memory=False)
    if 'M49_Country_Code' not in production and 'country' in production:
        production = production.rename(columns={'country':'M49_Country_Code'})
    required = {'M49_Country_Code', 'commodity', 'year', 'production_t'}
    if not required <= set(production):
        raise ValueError('Actual S2 production ledger has no explicit units/year')
    production = production[production.year.eq(2020)].copy()
    if production.duplicated(['M49_Country_Code', 'commodity']).any():
        raise ValueError('Duplicate actual parent production account')
    reference = production.set_index(['M49_Country_Code', 'commodity']).production_t
    result = supply.copy(deep=True)
    if result.duplicated(KEY).any():
        raise ValueError('Duplicate physical source pool')
    mask = result.source_kind.eq('crop_residue') & ~result.parent_commodity.astype(str).str.startswith('__')
    rows = []
    for idx, row in result[mask].iterrows():
        cap = float(row.exogenous_available_dm_kg)
        coefficient = float(row.available_dm_kg_per_t_output)
        old_other = float(row.other_uses_dm_kg)
        if not np.isfinite([cap, coefficient, old_other]).all() or min(cap, coefficient, old_other) < 0:
            raise ValueError('Finite nonnegative reference source quantities required')
        if coefficient != 0:
            raise ValueError('Domestic residue source is already linked; refusing double conversion')
        debit = row.get('cereal_trade_domestic_export_debit_dm_kg', 0.)
        debit = 0. if pd.isna(debit) else float(debit)
        if not np.isfinite(debit) or debit < 0:
            raise ValueError('Invalid known residue export debit')
        before = row.get('before_cereal_trade_exogenous_available_dm_kg', np.nan)
        before = cap + debit if pd.isna(before) else float(before)
        if not np.isclose(before - debit, cap, rtol=1e-11, atol=1e-4):
            raise ValueError('Residue import/export reference does not reconstruct the original envelope')
        gross = before + old_other
        q0 = reference.get((row.M49_Country_Code, row.parent_commodity), np.nan)
        if gross > 0 and (not np.isfinite(q0) or q0 <= 0):
            raise ValueError('Positive domestic residue has no actual positive 2020 parent output: '
                             + str((row.M49_Country_Code, row.source_item, row.parent_commodity)))
        factor = gross / q0 if gross > 0 else 0.
        other = old_other + debit
        reconstructed = factor * q0 - other if np.isfinite(q0) else 0.
        if not np.isclose(reconstructed, cap, rtol=1e-11, atol=1e-4):
            raise ValueError('Production-linked residue fails baseline mass reconstruction')
        result.loc[idx, 'available_dm_kg_per_t_output'] = factor
        result.loc[idx, 'exogenous_available_dm_kg'] = 0.
        result.loc[idx, 'other_uses_dm_kg'] = other
        result.loc[idx, 'coefficient_basis'] = POLICY
        result.loc[idx, 'resource_boundary'] = 'domestic_parent_output_linked_source_use_fraction_fixed_known_exports'
        result.loc[idx, 'reference_parent_production_t'] = q0
        result.loc[idx, 'reference_net_capacity_dm_kg'] = cap
        result.loc[idx, 'production_source_sha256'] = production_sha256
        result.loc[idx, 'production_source_locator'] = str(path.resolve())
        rows.append(dict(zip(KEY, row[KEY]), parent_commodity=row.parent_commodity,
                         reference_year=2020, reference_parent_production_t=q0,
                         original_net_capacity_dm_kg=cap, source_gross_envelope_dm_kg=gross,
                         fixed_competing_uses_dm_kg=other, coefficient_dm_kg_per_t=factor,
                         exogenous_available_dm_kg=0., reconstructed_net_capacity_dm_kg=reconstructed,
                         residual_dm_kg=reconstructed-cap, zero_parent_available_dm_kg=max(0., -other),
                         policy=POLICY, source_path=str(path.resolve()), source_sha256=production_sha256,
                         passes=True))
    return result, pd.DataFrame(rows)


def restore_aggregate_residue_links(supply, production, production_by_item, dictionary_path, *, commodities, base_year=2020):
    """Resolve existing dictionary aggregates while keeping baseline leaf masses.

    A leaf already represented by an aggregate follows that aggregate's output
    at its fixed reference composition. Imported straw and crops outside every
    model aggregate keep their explicit external boundary. Raw inputs are not
    modified; the returned audit records the dictionary and exact mass identity.
    """
    path=Path(dictionary_path);raw=path.read_bytes()
    groups=pd.read_excel(BytesIO(raw),sheet_name='FAO_Item')
    if not {'Item Code','Item Group'} <= set(groups):
        raise ValueError('FAO dictionary lacks explicit aggregate membership')
    owners={}
    for group,parent in production_by_item.items():
        if parent not in commodities:continue
        codes=groups.loc[groups['Item Group'].eq(group),'Item Code'].dropna()
        if not pd.to_numeric(codes,errors='coerce').map(lambda value:np.isfinite(value) and value==int(value)).all():
            raise ValueError('Noninteger FAO aggregate member code')
        for code in codes.astype(int).unique():owners.setdefault(code,set()).add(parent)
    reference=production.loc[production.year.eq(base_year),['country','commodity','production_t']].copy()
    from pasture_luc_accounts import normalize_m49
    reference['country']=reference.country.map(normalize_m49)
    quantities=reference.groupby(['country','commodity']).production_t.sum().to_dict()
    result=supply.copy(deep=True);audit=[];digest=hashlib.sha256(raw).hexdigest()
    selected=result.source_kind.eq('crop_residue') & result.parent_commodity.eq('__exogenous__')
    for idx,row in result[selected].iterrows():
        if row.get('resource_boundary')=='foreign_import_not_domestic_residue_or_domestic_land':continue
        identity=row.get('source_leaf_codes')
        if pd.isna(identity):continue
        leaf_values=[float(code.strip()) for code in str(identity).split(';')]
        if any(not np.isfinite(code) or code!=int(code) for code in leaf_values):
            raise ValueError('Residue source needs integer leaf identities')
        codes=set(map(int,leaf_values))
        candidates=set.intersection(*(owners.get(code,set()) for code in codes))
        if not candidates:continue
        if len(candidates)!=1:
            raise ValueError('Ambiguous model aggregate for residue pool: '+str((row.source_item,sorted(candidates))))
        parent=next(iter(candidates));q0=quantities.get((row.M49_Country_Code,parent),0.)
        if not np.isfinite(q0) or q0<=0:
            raise ValueError('Mapped residue needs actual positive parent output: '+str((row.M49_Country_Code,row.source_item,parent)))
        cap=float(row.exogenous_available_dm_kg);other=float(row.other_uses_dm_kg)
        if float(row.available_dm_kg_per_t_output)!=0:
            raise ValueError('External residue already has a production coefficient')
        debit=row.get('cereal_trade_domestic_export_debit_dm_kg',0.)
        debit=0. if pd.isna(debit) else float(debit)
        coefficient=(cap+debit)/q0;competing=other+debit
        reconstructed=coefficient*q0-competing
        if not np.isclose(reconstructed,cap-other,rtol=1e-11,atol=1e-4):
            raise ValueError('Aggregate residue baseline mass does not reconstruct')
        result.loc[idx,['parent_commodity','available_dm_kg_per_t_output','exogenous_available_dm_kg','other_uses_dm_kg']]=[parent,coefficient,0.,competing]
        result.loc[idx,'coefficient_basis']='dictionary_aggregate_fixed_reference_leaf_composition'
        result.loc[idx,'resource_boundary']='domestic_aggregate_output_linked_source_use_fraction_fixed_known_exports'
        result.loc[idx,'reference_parent_production_t']=q0
        audit.append(dict(country=row.M49_Country_Code,pool=row.source_item,parent_commodity=parent,
            source_leaf_codes=';'.join(map(str,sorted(codes))),reference_year=base_year,
            reference_parent_production_t=q0,original_net_capacity_dm_kg=cap-other,
            coefficient_dm_kg_per_t=coefficient,fixed_competing_uses_dm_kg=competing,
            exogenous_available_dm_kg=0.,reconstructed_net_capacity_dm_kg=reconstructed,
            residual_dm_kg=reconstructed-(cap-other),dictionary_path=str(path),dictionary_sha256=digest,
            policy='existing_dictionary_aggregate_fixed_reference_leaf_composition',source_id=row.source_id))
    return result,pd.DataFrame(audit,columns=['country','pool','parent_commodity','source_leaf_codes','reference_year',
        'reference_parent_production_t','original_net_capacity_dm_kg','coefficient_dm_kg_per_t',
        'fixed_competing_uses_dm_kg','exogenous_available_dm_kg','reconstructed_net_capacity_dm_kg',
        'residual_dm_kg','dictionary_path','dictionary_sha256','policy','source_id'])
