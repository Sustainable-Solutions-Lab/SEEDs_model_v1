"""Traceable reference reconciliation for the existing animal-flow stock chain."""
from __future__ import annotations
from config_paths import get_data_path
import numpy as np
import pandas as pd
from pathlib import Path


def reconcile_livestock_reference(production, observed_stock, *, paths, universe, base_year=2020):
    from gle_emissions_complete import _get_cached_livestock_calculator, _normalize_m49_for_comparison
    from config_paths import get_src_base, get_input_base
    calculator = _get_cached_livestock_calculator(
        gle_params_path=get_data_path('gle_parameters_xlsx'),
        hist_production_path=paths.production_faostat_csv,
        hist_emissions_path=get_data_path('emissions_livestock_dairy_split_csv'),
        hist_manure_stock_path=paths.livestock_patterns_csv, dict_v3_path=paths.dict_v3_path)
    # Read unique product mappings explicitly; repeated process rows are not
    # additional products or additional herds.
    mapping=pd.read_excel(paths.dict_v3_path,sheet_name='Emis_item',
                          usecols=['Item_Emis','Item_Production_Map']).dropna().drop_duplicates()
    counts=mapping.groupby('Item_Emis').Item_Production_Map.nunique()
    if (counts>1).any():
        raise ValueError('Ambiguous livestock production mapping: '+str(counts[counts>1].to_dict()))
    mapping=mapping.set_index('Item_Emis').Item_Production_Map.to_dict()
    base=production.loc[production.year.eq(base_year)].copy()
    base['Commodity']=base.commodity.map(mapping).fillna(base.commodity)
    base['M49_Country_Code']=base.country.map(lambda c: _normalize_m49_for_comparison(universe.m49_by_country.get(c,c)))
    flows=pd.concat([calculator.calculate_milk_animals(base,base_year),
                     calculator.calculate_meat_animals(base,base_year)],ignore_index=True)
    if flows.empty:
        raise ValueError('No baseline animal flows for B04 reference calibration')
    flow_columns=['milk_animals','slaughtered','laying','producing_animals']
    numbers=flows.reindex(columns=flow_columns).apply(pd.to_numeric,errors='coerce').fillna(0.)
    flows['animal_flow']=numbers.where(numbers.gt(0)).bfill(axis=1).iloc[:,0].fillna(0.)
    flows['M49_Country_Code']=flows.M49_Country_Code.map(_normalize_m49_for_comparison)
    keys=['M49_Country_Code','Item_Emis']
    flow=flows.groupby(keys,as_index=False).animal_flow.sum()
    old=calculator.calculate_stock_from_animals(flows,base_year).groupby(keys,as_index=False).stock.sum().rename(columns={'stock':'stock_before'})
    obs=observed_stock.loc[observed_stock.year.eq(base_year)].copy()
    obs['M49_Country_Code']=obs.country.map(lambda c:_normalize_m49_for_comparison(universe.m49_by_country.get(c,c)))
    obs=obs.rename(columns={'commodity':'Item_Emis'})
    from nonresident_livestock import META, OPTIONAL_META, nonresident_stock_reference
    from resident_parent_activity import META as PARENT_META, resident_parent_stock_reference
    META = META + OPTIONAL_META + PARENT_META
    metadata_cols=[c for c in META if c in obs]
    scoped=obs[keys+metadata_cols].drop_duplicates() if metadata_cols else None
    if scoped is not None and scoped.duplicated(keys).any():
        raise ValueError('Conflicting nonresident livestock scope metadata')
    obs=obs.groupby(keys,as_index=False).stock_head.sum(min_count=1)
    if scoped is not None:
        obs=obs.merge(scoped,on=keys,how='left',validate='one_to_one')
    prod=base.rename(columns={'commodity':'Item_Emis'}).groupby(keys,as_index=False).production_t.sum()
    audit=obs.merge(flow,on=keys,how='outer').merge(old,on=keys,how='outer').merge(prod,on=keys,how='left')
    audit['observed_stock_head']=audit.stock_head
    # Missing observations are distinct from an observed zero. Reuse the
    # pre-existing animal/stock converter only for the former; do not invent a
    # regional feed coefficient or overwrite an observed herd/feed account.
    estimated=audit.stock_head.isna()&audit.production_t.gt(0)&audit.stock_before.gt(0)
    prepared = getattr(paths, 'dmi_reference_mode', None) == 'prepared_2020'
    if prepared:
        estimated[:] = False
        # Corrected layer inventories and hen-egg mass determine the egg yield.
        layers=audit.Item_Emis.eq('Chickens, layers') & audit.stock_head.gt(0) & audit.production_t.gt(0)
        audit.loc[layers,'animal_flow']=audit.loc[layers,'stock_head']
    audit.loc[estimated,'stock_head']=audit.loc[estimated,'stock_before']
    audit['stock_reference_source']=np.where(estimated,'existing_animal_stock_converter_missing_observation','observed_stock')
    audit['theta_before']=audit.animal_flow/audit.stock_before.replace(0,np.nan)
    audit['theta_reference']=audit.animal_flow/audit.stock_head.replace(0,np.nan)
    audit['yield_per_stock']=audit.production_t/audit.stock_head.replace(0,np.nan)
    audit['yield_per_animal_reference']=audit.production_t/audit.animal_flow.replace(0,np.nan)
    valid=audit.animal_flow.gt(0)&audit.stock_head.gt(0)&audit.production_t.gt(0)
    audit['status']=np.where(valid,'reconciled_preserve_production_stock_feed','unidentified_reference')
    audit['stock_reproduced']=audit.animal_flow/audit.theta_reference
    background=(~audit.production_t.gt(0))&audit.stock_head.gt(0)
    audit.loc[background,'status']='background_herd_preserved_without_output_ratio'
    audit.loc[background,'stock_reproduced']=audit.loc[background,'stock_head']
    audit['relative_stock_residual']=(audit.stock_reproduced-audit.stock_head)/audit.stock_head.replace(0,np.nan)
    if prepared:
        audit['stock_reference_source']='prepared_reported_inventory'
        missing=audit.production_t.gt(0) & ~valid
        audit.loc[missing,'status']='physical_stock_or_animal_flow_unresolved'
        audit['dmi_used_for_emissions']=False
    # Annual imported slaughter is retained in production and animal_flow, but
    # cannot be inverted into a resident standing herd or lifetime feed demand.
    # Only the externally sourced metadata contract can identify this case.
    nonresident=nonresident_stock_reference(audit,commodity_col='Item_Emis')
    nonresident_mask=pd.Series([(str(c),str(j)) in nonresident
        for c,j in zip(audit.M49_Country_Code,audit.Item_Emis)],index=audit.index)
    if nonresident_mask.any():
        if not audit.loc[nonresident_mask,'production_t'].gt(0).all():
            raise ValueError('Nonresident slaughter reference lacks positive meat output')
        audit.loc[nonresident_mask,'status']='nonresident_slaughter_scope_reconciled'
        audit.loc[nonresident_mask,'stock_reference_source']='sourced_nonresident_slaughter_exclusion'
        audit.loc[nonresident_mask,'stock_reproduced']=0.
        audit.loc[nonresident_mask,'relative_stock_residual']=0.
        audit.loc[nonresident_mask,['theta_reference','yield_per_stock']]=np.nan
    parent_link = resident_parent_stock_reference(audit, commodity_col='Item_Emis')
    parent_link_mask = pd.Series([(str(c), str(j)) in parent_link
        for c,j in zip(audit.M49_Country_Code, audit.Item_Emis)], index=audit.index)
    if parent_link_mask.any():
        if not audit.loc[parent_link_mask, 'production_t'].gt(0).all():
            raise ValueError('Resident secondary product lacks positive retained meat output')
        for (code, _), contract in parent_link.items():
            parent = audit.M49_Country_Code.eq(code) & audit.Item_Emis.eq(contract['parent_commodity'])
            if not (parent & valid).any():
                raise ValueError('Resident secondary product has no reconciled egg parent activity')
        audit.loc[parent_link_mask, 'status'] = 'resident_parent_activity_link_reconciled'
        audit.loc[parent_link_mask, 'stock_reference_source'] = 'sourced_whole_resident_flock_in_egg_parent'
        audit.loc[parent_link_mask, 'stock_reproduced'] = 0.
        audit.loc[parent_link_mask, 'relative_stock_residual'] = 0.
        audit.loc[parent_link_mask, ['theta_reference','yield_per_stock']] = np.nan
    ratios={(str(r.M49_Country_Code),str(r.Item_Emis)):float(r.theta_reference)
            for r in audit[valid].itertuples(index=False)}
    return ratios,audit
