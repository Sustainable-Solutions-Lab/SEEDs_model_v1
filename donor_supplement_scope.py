"""Calibrate unobserved donor-only additive proportions without new supply.

The frozen historical resource boundary remains unchanged. Only additive
amounts introduced by explicitly labelled estimated recipes, absent from that
complete frozen boundary, can move to the same account's basal recipe. Total
DM is conserved. This does not certify amino acids or mineral adequacy.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

KEY=['M49_Country_Code','livestock_commodity']
POOL=['M49_Country_Code','source_kind','source_item']
POLICY='unobserved_donor_additive_prior_to_basal_same_DM'
ADDITIVES={'complements(aminoacids,minerals)','limestone','mineral_salt'}


def calibrate_unobserved_donor_additives(recipe,accounts,historical_supply_path,historical_supply_sha256,*,expected_historical_rows=702,
                                       original_account_sources_path=None,original_account_sources_sha256=None):
    path=Path(historical_supply_path)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=historical_supply_sha256:
        raise ValueError('Complete frozen historical supply source changed or missing')
    frozen=pd.read_csv(path)
    required=set(POOL+['reference_year','capacity_basis','supply_policy','historical_reference_dm_kg','exogenous_available_dm_kg'])
    if not required<=set(frozen) or len(frozen)!=expected_historical_rows or frozen.duplicated(POOL).any():
        raise ValueError('Complete unique frozen supply boundary required')
    if (not frozen.reference_year.eq(2020).all() or not frozen.capacity_basis.eq('historical_fixed_reference').all()
            or not frozen.supply_policy.eq('fixed_2020_quantity').all()):
        raise ValueError('Unrecognized historical supply boundary')
    masses=frozen[['historical_reference_dm_kg','exogenous_available_dm_kg']].to_numpy(float)
    if not np.isfinite(masses).all() or (masses<0).any() or not np.allclose(masses[:,0],masses[:,1],rtol=1e-12,atol=1e-6):
        raise ValueError('Frozen historical quantities changed')
    if accounts.duplicated(KEY).any() or not set(KEY+['donor_region','proxy_review_required'])<=set(accounts):
        raise ValueError('Unique explicit donor account metadata required')
    required_recipe=set(KEY+['source_kind','source_item','annual_dm_kg','dm_share','source_id','reference_note'])
    if not required_recipe<=set(recipe):raise ValueError('Source-labelled recipe required')
    amounts=recipe.annual_dm_kg.to_numpy(float)
    if not np.isfinite(amounts).all() or (amounts<0).any():raise ValueError('Invalid recipe DM')
    out=recipe.copy(deep=True)
    known=set(frozen[POOL].itertuples(index=False,name=None))
    known_accounts=None
    if original_account_sources_path is not None or original_account_sources_sha256 is not None:
        if original_account_sources_path is None or original_account_sources_sha256 is None:
            raise ValueError('Both original account source path and SHA required')
        original_path=Path(original_account_sources_path)
        if not original_path.is_file() or hashlib.sha256(original_path.read_bytes()).hexdigest()!=original_account_sources_sha256:
            raise ValueError('Original account source changed or missing')
        original=pd.read_csv(original_path,low_memory=False)
        identity=KEY+['source_kind','source_item']
        if not set(identity+['annual_dm_kg','reference_year'])<=set(original) or original.duplicated(identity).any() or not original.reference_year.eq(2020).all():
            raise ValueError('Unique original account material source required')
        selected=original.merge(frozen[POOL],on=POOL,how='inner',validate='many_to_one')
        totals=selected.groupby(POOL).annual_dm_kg.sum().reindex(frozen.set_index(POOL).index)
        if not np.isfinite(totals).all() or not np.allclose(totals.to_numpy(),masses[:,0],rtol=1e-12,atol=1e-6):
            raise ValueError('Original account source does not reproduce complete frozen supply')
        known_accounts=set(original[identity].itertuples(index=False,name=None))
    metadata=accounts.set_index(KEY)
    candidate=out.source_kind.eq('external_supplement')&out.annual_dm_kg.gt(0)
    def is_known(row):
        if known_accounts is not None:return tuple(row[KEY+['source_kind','source_item']]) in known_accounts
        return tuple(row[POOL]) in known
    missing=[i for i in out.index[candidate] if not is_known(out.loc[i])]
    if not missing:return out,pd.DataFrame(columns=KEY+['source_item','original_dm_kg','reallocated_dm_kg','policy'])
    if not out.index.is_unique:raise ValueError('Unique recipe row index required')
    for i in missing:
        row=out.loc[i];key=tuple(row[KEY])
        if key not in metadata.index:raise ValueError('Unobserved additive has no donor account metadata')
        account=metadata.loc[key]
        donor=account.donor_region
        approved_proxy=account.proxy_review_required is True or isinstance(account.proxy_review_required,np.bool_) and bool(account.proxy_review_required)
        if (pd.isna(donor) or not str(donor).strip() or not approved_proxy or row.source_item not in ADDITIVES
                or 'GLEAM3_category;Sandstrom2022_ingredient_prior' not in str(row.source_id)
                or 'explicit estimates, not national observed composition' not in str(row.reference_note)):
            raise ValueError('Missing additive supply is not an explicitly labelled donor recipe estimate')
    for name in ['supplement_scope_policy','supplement_scope_source_sha256','supplement_scope_limitation']:
        if name not in out:out[name]=pd.Series('',index=out.index,dtype=object)
    out['supplement_scope_original_annual_dm_kg']=out.annual_dm_kg
    out['supplement_scope_delta_dm_kg']=0.
    audit=[]
    for key,idx in out.loc[missing].groupby(KEY).groups.items():
        selected=(out[KEY[0]].eq(key[0])&out[KEY[1]].eq(key[1]))
        basal=selected&~out.source_kind.eq('external_supplement')&out.annual_dm_kg.gt(0)
        total=float(out.loc[selected,'annual_dm_kg'].sum())
        base=float(out.loc[basal,'annual_dm_kg'].sum())
        released=float(out.loc[idx,'annual_dm_kg'].sum())
        if base<=0:raise ValueError('Donor additive cannot move into an empty basal recipe')
        for i in idx:
            row=out.loc[i]
            audit.append({**dict(zip(KEY,key)),'source_item':row.source_item,
                          'original_dm_kg':float(row.annual_dm_kg),'reallocated_dm_kg':float(row.annual_dm_kg),
                          'donor_region':metadata.loc[key,'donor_region'],'original_source_id':row.source_id,
                          'historical_supply_source':str(path.resolve()),'historical_supply_sha256':historical_supply_sha256,
                          'source_in_frozen_historical_boundary':tuple(row[POOL]) in known,
                          'source_account_material_in_original_reference':False,
                          'original_account_source_sha256':original_account_sources_sha256,
                          'policy':POLICY,
                          'supply_changed':False,'whole_DM_changed':False,
                          'nutritional_certification':'AA_and_mineral_adequacy_not_certified'})
        out.loc[basal,'annual_dm_kg']*=1.+released/base
        out.loc[idx,'annual_dm_kg']=0.
        out.loc[selected,'dm_share']=out.loc[selected,'annual_dm_kg']/total if total>0 else 0.
        out.loc[selected,'supplement_scope_policy']=POLICY
        out.loc[selected,'supplement_scope_source_sha256']=historical_supply_sha256
        out.loc[selected,'supplement_scope_limitation']='Estimated additive allocation removed as unsupported physical demand; AA/mineral adequacy remains uncertified'
        if not np.isclose(out.loc[selected,'annual_dm_kg'].sum(),total,rtol=1e-12,atol=1e-6):
            raise ValueError('Donor correction changed whole account DM')
    out['supplement_scope_delta_dm_kg']=out.annual_dm_kg-out.supplement_scope_original_annual_dm_kg
    # Known historical additive demands are protected even in a changed account.
    protected=[i for i in recipe.index[candidate] if is_known(recipe.loc[i])]
    if not np.array_equal(out.loc[protected,'annual_dm_kg'].to_numpy(),recipe.loc[protected,'annual_dm_kg'].to_numpy()):
        raise ValueError('Known historical additive demand changed')
    return out,pd.DataFrame(audit)
