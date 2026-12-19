"""Build an isolated, auditable feed/land reference calibration.

Raw observations are immutable. Only unidentified herbaceous-feed origins and
declared forage-yield proxies can adjust. Explicit scope/resource gates remain.
"""
from pathlib import Path
import argparse,json,shutil,zipfile
import numpy as np,pandas as pd
from dmi_reference import file_hash
from feed_origin_land import balance_land_reference,prepare_origin_accounts,validate_origin_accounts
from feed_reference_calibration import GRASS_ORIGINS,calibrate_grass_sources,bounded_proxy_yields,processed_material_supply,fishmeal_supply
from feed_resource_ledger import forage_supply,audit_capacity,outside_g_supply


def prepare(bundle,land_inputs,resource_inputs,evidence,forage_trade,output):
    bundle,land_inputs,resource_inputs,evidence,forage_trade,output=map(Path,(bundle,land_inputs,resource_inputs,evidence,forage_trade,output))
    if output.resolve() in {p.resolve() for p in [bundle,land_inputs,resource_inputs,evidence]}:raise ValueError('Use isolated calibration output')
    output.mkdir(parents=True,exist_ok=True)
    for p in land_inputs.glob('*'):
        if p.is_file():shutil.copy2(p,output/p.name)
    for p in resource_inputs.glob('*'):
        if p.is_file() and p.suffix in {'.csv','.json'}:shutil.copy2(p,output/p.name)
    original=pd.read_csv(bundle/'feed_sources.csv');raw=pd.read_csv(land_inputs/'feed_sources_before_resource_pooling.csv')
    key=['M49_Country_Code','livestock_commodity']
    a=original.groupby(key).annual_dm_kg.sum();b=raw.groupby(key).annual_dm_kg.sum()
    if set(a.index)!=set(b.index) or not np.allclose(a,b.reindex(a.index),rtol=1e-10,atol=.01):raise ValueError('Unpooled source does not match current DMI')
    land,land_audit=balance_land_reference(pd.read_csv(bundle/'land.csv'),pd.read_csv(bundle/'supplemental/faostat_land_reference_2015_2020.csv'))
    countries=set(land.M49_Country_Code);stock=land.set_index('M49_Country_Code')
    pasture=pd.read_csv(bundle/'pasture_yield.csv')
    supply=pd.read_csv(resource_inputs/'nonmarket_supply.csv')
    raster=pd.read_csv(evidence/'country_physical_area_and_fodder_bounds.csv')
    raster=raster[raster.M49_Country_Code.isin(countries)].copy()
    crop=pd.read_csv(evidence/'qcl_crop_mass_area_2020.csv',low_memory=False);crop=crop[crop.M49_Country_Code.isin(countries)]
    # Retain independent crop coverage: raster structural zero is not an
    # observation of zero production when QCL reports positive other pulses.
    codes=[181,187,203,205,210,211,191,195,197,201]
    pulse=crop[crop['Item Code'].isin(codes)&crop.Element.eq('Area harvested')&crop.Unit.eq('ha')].groupby('M49_Country_Code').Value.sum(min_count=1)
    raster['qcl_other_pulse_harvested_area_ha']=raster.M49_Country_Code.map(pulse)
    raster['positive_pulse_harvest_without_physical_area']=raster.qcl_other_pulse_harvested_area_ha.gt(0)&~raster.physical_area_ha.gt(0)
    pulse_input=raster.copy()
    pulse_input['area_source_id']='Matej2025_LUIcube_CL_OPUL_physical_area_2020'
    pulse_input['area_definition']='declared_territorial_area_reference'
    uncovered=pulse_input.positive_pulse_harvest_without_physical_area
    # Harvested area is an upper bound for the physical footprint when a field
    # is cropped more than once. Retain this documented reference bound,
    # without calling it a measured physical area or changing the raster zero.
    pulse_input.loc[uncovered,'physical_area_ha']=pulse_input.loc[uncovered,'qcl_other_pulse_harvested_area_ha']
    pulse_input.loc[uncovered,'area_source_id']='FAOSTAT_QCL_2020_other_pulse_leaf_harvested_area'
    pulse_input.loc[uncovered,'area_definition']='conservative_harvested_area_reference_physical_area_not_observed'
    raster['other_pulses_reference_area_before_land_scale_ha']=pulse_input.physical_area_ha
    raster['other_pulses_reference_area_basis']=pulse_input.area_definition
    raster.to_csv(output/'raster_area_coverage_audit.csv',index=False)
    origins,supply,cover_audit=prepare_origin_accounts(land,supply,pasture,pulse_input)
    validate_origin_accounts(origins,land)
    # OPUL is included in ordinary crop calibration, without a separate cap.
    physical=raster.set_index('M49_Country_Code').area_ha*stock.reference_land_scale
    budget=pd.concat([2*physical,stock.cropland_ha],axis=1).min(axis=1)
    space=pd.read_csv(land_inputs/'roughage_origin_resource_2020.csv')
    space['reported_effective_feed_dm_kg']=space.effective_feed_dm_kg
    existing_yields=pd.read_csv(land_inputs/'cultivated_forage_yields_resolved.csv')
    ceiling=raster.set_index('M49_Country_Code').fodder_proxy_scenario_ceiling_kg_DM_ha
    # Preserve an independently modelled historical yield when it exceeds the
    # unfertilized conservative NPP scenario. Do not lower an observed yield.
    old_proxy=space.set_index('M49_Country_Code').effective_yield_kg_DM_ha
    ceiling=pd.concat([ceiling,old_proxy],axis=1).max(axis=1)
    old_forages=pd.read_csv(resource_inputs/'forage_domestic_import_export_ledger.csv')
    missing_temp=[]
    for c in countries:
        if ((existing_yields.M49_Country_Code==c)&(existing_yields.source_item=='temporary_grass')).any():continue
        value=old_proxy.get(c,np.nan)
        if not np.isfinite(value) or value<=0:
            value=existing_yields.loc[existing_yields.M49_Country_Code.eq(c),'yield_kg_DM_ha'].median()
        if not np.isfinite(value) or value<=0:value=ceiling.get(c,np.nan)
        if np.isfinite(value) and value>0:
            missing_temp.append(dict(M49_Country_Code=c,source_item='temporary_grass',yield_kg_DM_ha=value,source_id='declared_same_country_fodder_proxy'))
    existing_yields=pd.concat([existing_yields,pd.DataFrame(missing_temp)],ignore_index=True)
    temp=existing_yields[existing_yields.source_item.eq('temporary_grass')].set_index('M49_Country_Code').yield_kg_DM_ha
    temp_upper=pd.concat([temp,ceiling],axis=1).max(axis=1)
    capacities=[]
    for c in sorted(countries):
        g=old_forages[old_forages.M49_Country_Code.eq(c)].copy()
        specific=g.source_id.astype(str).str.contains('Eurostat|USDA|same_year_crop_specific',case=False)
        upper=np.maximum(g.yield_kg_DM_ha,ceiling.get(c,np.nan))
        upper=np.where(specific|~np.isfinite(upper),g.yield_kg_DM_ha,upper)
        fixed=g.annual_dm_kg*g.domestic_feed_fraction
        fixed=g.exports_dm_kg+fixed.where(~g.source_item.eq('temporary_grass'),0.)
        fixed_area=float((fixed/upper).sum())
        imp=float(g.loc[g.source_item.eq('temporary_grass'),'imports_dm_kg'].sum())
        yc=float(temp_upper.get(c,0.));yc=yc if np.isfinite(yc) else 0.
        # Negative remaining capacity keeps pre-existing fixed claims visible.
        cap_c=(float(budget.loc[c])-fixed_area)*yc+imp
        fixed_g=raw.loc[raw.M49_Country_Code.eq(c)&raw.source_kind.eq('pasture')&~raw.source_item.isin(GRASS_ORIGINS),'annual_dm_kg'].sum()
        fixed_o=raw.loc[raw.M49_Country_Code.eq(c)&raw.source_kind.eq('nonpasture_grazing')&~raw.source_item.isin(GRASS_ORIGINS),'annual_dm_kg'].sum()
        garea=float(stock.at[c,'grassland_ha'])
        cap_g=float(pasture.set_index('M49_Country_Code').at[c,'effective_intake_kg_DM_ha'])*garea if garea>0 else 0.
        cap_o=float(supply.loc[supply.M49_Country_Code.eq(c)&supply.source_kind.eq('nonpasture_grazing'),'exogenous_available_dm_kg'].sum())
        capacities.append(dict(M49_Country_Code=c,G_remaining_dm_kg=cap_g-fixed_g,O_remaining_dm_kg=cap_o-fixed_o,
            C_remaining_dm_kg=cap_c,forage_area_budget_ha=budget.loc[c],known_forage_minimum_area_ha=fixed_area))
    capacities=pd.DataFrame(capacities)
    capacities.to_csv(output/'herbaceous_capacity_bounds.csv',index=False)
    calibrated,grass_audit=calibrate_grass_sources(raw,capacities)
    # Retain all existing primary-feed, residue and coproduct pooling exactly.
    kinds=['pasture','nonpasture_grazing','cultivated_forage']
    grazed=calibrated[calibrated.source_kind.isin(kinds)].copy()
    grazed,_=outside_g_supply(grazed,space)
    sources=pd.concat([original[~original.source_kind.isin(kinds)],grazed],ignore_index=True)
    first,trade=forage_supply(sources,existing_yields,pd.read_csv(forage_trade),space)
    corrected,yield_audit=bounded_proxy_yields(first,budget,ceiling)
    changed=~np.isclose(corrected.yield_kg_DM_ha,corrected.yield_before_kg_DM_ha)
    corrected.loc[changed,'source_id']=corrected.loc[changed,'source_id'].astype(str)+';bounded_proxy_yield_calibration_NPP_scenario'
    # Independent hectares times bounded yield, at the frozen reference mix.
    # The cap is not reset to future livestock demand.
    mix_audit=[]
    for c,g in corrected.groupby('M49_Country_Code'):
        exports=float(g.exports_dm_kg.sum());export_area=float((g.exports_dm_kg/g.yield_kg_DM_ha).sum())
        need=float(g.domestic_feed_dm_kg.sum())
        domestic_area=float((g.domestic_feed_dm_kg/g.yield_kg_DM_ha).sum())
        mix_yield=need/domestic_area if domestic_area>0 else float(g.yield_kg_DM_ha.min())
        if export_area>budget.loc[c] and export_area>0:
            cap=exports*float(budget.loc[c])/export_area
        else:cap=exports+max(0.,float(budget.loc[c])-export_area)*mix_yield
        space.loc[space.M49_Country_Code.eq(c),'effective_feed_dm_kg']=cap
        mix_audit.append(dict(M49_Country_Code=c,area_budget_ha=budget.loc[c],fixed_exports_dm_kg=exports,
            fixed_export_area_ha=export_area,reference_mix_yield_kg_DM_ha=mix_yield,reference_domestic_cap_dm_kg=cap))
    forage,trade=forage_supply(sources,corrected,pd.read_csv(forage_trade),space)
    forage['capacity_basis']='documented_upper_bound'
    forage['availability_basis_note']='Declared bounded reference: at most twice LUIcube FODD physical area (full source fallow allocation), capped by national C; OPUL is included in production cropland without a separate reservation. Fixed reference crop mix; adjusted proxy yields bounded by conservative NPP scenario or prior source yield. Observed crop-specific yields preserved. Imports and exports counted once.'
    observed=trade[trade.M49_Country_Code.isin(countries)].groupby(['M49_Country_Code','Element']).dm_kg.sum().unstack(fill_value=0)
    assigned=forage.groupby('M49_Country_Code')[['imports_dm_kg','exports_dm_kg']].sum()
    trade_audit=observed.join(assigned,how='outer').fillna(0)
    trade_audit['export_unassigned_dm_kg']=trade_audit.get('Export Quantity',0)-trade_audit.exports_dm_kg
    trade_audit['import_outside_current_recipe_dm_kg']=trade_audit.get('Import Quantity',0)-trade_audit.imports_dm_kg
    if (trade_audit.export_unassigned_dm_kg.abs()>.001+1e-9*trade_audit.exports_dm_kg).any():raise ValueError('Forage export mass not conserved')
    if (trade_audit.import_outside_current_recipe_dm_kg<-(.001+1e-9*trade_audit.imports_dm_kg)).any():raise ValueError('Forage imports counted twice')
    trade_audit['unassigned_import_policy']='retained_in_trade_ledger_not_assumed_consumed_by_incompatible_recipe'
    supply=pd.concat([supply[~supply.source_kind.eq('cultivated_forage')],forage],ignore_index=True)
    # Add independent processing/import evidence with unresolved uses explicit.
    nutrients=pd.read_csv(bundle/'supplemental/sandstrom/feed_nutritional_tables_avg.csv')
    balances=pd.read_csv(resource_inputs/'SUA_leaf_resource_balance_2020.csv');balances=balances[balances.M49_Country_Code.isin(countries)]
    trading=pd.read_csv(evidence/'coproduct_trade_2020.csv');trading=trading[trading.M49_Country_Code.isin(countries)]
    supplement=bundle/'supplemental/sandstrom'
    added,detail,trade_detail=processed_material_supply(balances,crop,trading,nutrients,
        pd.read_csv(supplement/'DressingPerc.csv'),pd.read_csv(supplement/'livestock_byproducts.csv'))
    z=zipfile.ZipFile(evidence/'FI_Trade_PP_2023.1.0.zip');zt=zipfile.ZipFile(evidence/'FI_Trade_2023.1.0.zip')
    prod=pd.read_csv(z.open('TRADE_PP_QUANTITY.csv'),low_memory=False)
    tr=pd.read_csv(zt.open('FI_Trade_2023.1.0/TRADE_QUANTITY.csv'),low_memory=False)
    fish,fish_detail=fishmeal_supply(prod,tr,pd.read_csv(z.open('CL_FI_COMMODITY_ISSCFC.csv')))
    added=pd.concat([added,fish],ignore_index=True);added=added[added.M49_Country_Code.isin(countries)]
    idx=['M49_Country_Code','source_kind','source_item']
    # Existing material capacities take precedence; never add two estimates.
    newkeys=pd.MultiIndex.from_frame(added[idx]);oldkeys=pd.MultiIndex.from_frame(supply[idx])
    if oldkeys.isin(newkeys).any():raise ValueError('New processing route duplicates an existing pool')
    supply=pd.concat([supply,added],ignore_index=True)
    check=sources.groupby(key).annual_dm_kg.sum()
    if not np.allclose(a,check.reindex(a.index),rtol=1e-10,atol=.01):raise ValueError('Calibration changed total animal DM')
    if not np.allclose(sources.groupby(key).dm_share.sum(),1.,atol=1e-9):raise ValueError('Source shares not closed')
    # Scale derived spatial stocks consistently with the explicit C/G/F change.
    aff=pd.read_csv(bundle/'afforestation.csv');scale=aff.M49_Country_Code.map(stock.reference_land_scale)
    for name in ['eligible_area_ha','eligible_area_upper_overlap_ha','source_stock_ha','mapped_source_area_ha','unlocated_source_area_ha']:
        if name in aff:aff[name]*=scale
    aff['source_id']=aff.source_id+';explicit_national_land_reference_scale'
    pscale=pasture.M49_Country_Code.map(stock.reference_land_scale)
    for name in ['FAO_grassland_ha','LUIcube_source_area_ha','LUIcube_grazing_dm_kg','treefree_source_area_ha',
                 'wooded_source_area_ha','wooded_inside_G_area_ha','wooded_inside_G_DM_kg','wooded_outside_G_DM_kg']:
        pasture['reported_'+name]=pasture[name]
        pasture[name]*=pscale
    pasture['source_id']=pasture.source_id+';explicit_national_land_reference_scale'
    pasture_check=land.merge(pasture[['M49_Country_Code','effective_intake_kg_DM_ha']],on='M49_Country_Code',validate='one_to_one')
    pasture_check['pasture_feed_dm_kg']=pasture_check.M49_Country_Code.map(sources[sources.source_kind.eq('pasture')].groupby('M49_Country_Code').annual_dm_kg.sum()).fillna(0)
    pasture_check['pasture_required_ha']=np.where(pasture_check.pasture_feed_dm_kg.gt(0),pasture_check.pasture_feed_dm_kg/pasture_check.effective_intake_kg_DM_ha,0.)
    pasture_check['pasture_area_gap_ha']=pasture_check.pasture_required_ha-pasture_check.grassland_ha
    pasture_check['pasture_capacity_violation']=pasture_check.pasture_area_gap_ha.gt(.001)
    pivot=grass_audit.pivot(index='M49_Country_Code',columns='source_item',values='after_dm_kg')
    for col,item in [('grass_to_permanent_fraction','permanent_meadow_grass'),('grass_to_outside_G_fraction','herbaceous_forage_outside_FAO_G')]:
        space['reported_'+col]=space[col]
        fractions=pivot[item]/pivot.sum(axis=1)
        space[col]=space.M49_Country_Code.map(fractions).fillna(space[col])
    space['reported_origin_method']=space.origin_method
    space.loc[space.M49_Country_Code.isin(pivot.index),'origin_method']='bounded_same_material_origin_calibration_with_explicit_residuals'
    audit=audit_capacity(sources,supply)
    outputs={'land.csv':land,'feed_sources.csv':sources,'feed_origin_land.csv':origins,'nonmarket_supply.csv':supply,
        'afforestation.csv':aff,'pasture_yield.csv':pasture,'resource_capacity_audit.csv':audit,
        'forage_domestic_import_export_ledger.csv':forage,'forage_trade_source_observations.csv':trade,
        'forage_trade_reconciliation_2020.csv':trade_audit.reset_index(),
        'cultivated_forage_yields_resolved.csv':forage,'roughage_origin_resource_2020.csv':space,
        'feed_sources_before_resource_pooling.csv':calibrated,'feed_sources_resource_pools.csv':sources,
        'nonmarket_supply_independent.csv':supply,'reference_pasture_capacity_audit.csv':pasture_check,
        'land_reference_adjustments.csv':land_audit,'outside_G_boundary_calibration.csv':cover_audit,
        'herbaceous_origin_calibration.csv':grass_audit,'herbaceous_capacity_bounds.csv':capacities,
        'forage_yield_calibration.csv':yield_audit,'forage_area_capacity_calibration.csv':pd.DataFrame(mix_audit),
        'additional_processing_quantities.csv':detail,'additional_processing_trade.csv':trade_detail,
        'fishmeal_leaf_quantity_records.csv':fish_detail,'additional_material_supply.csv':added}
    for name,df in outputs.items():df.to_csv(output/name,index=False)
    (output/'forage_resolution.json').write_text(json.dumps(dict(fodder_country_rows=len(space),named_forage_yields=len(forage),
        named_forage_yield_gaps=int((~forage.yield_kg_DM_ha.gt(0)).sum()),pasture_capacity_violations=int(pasture_check.pasture_capacity_violation.sum()),
        status='bounded_calibration_with_open_reference_resource_conflicts'),indent=2),encoding='utf8')
    meta=json.loads((resource_inputs/'resource_validation.json').read_text(encoding='utf8'))
    inputs=[bundle/'feed_sources.csv',bundle/'land.csv',bundle/'pasture_yield.csv',bundle/'afforestation.csv',
        bundle/'supplemental/faostat_land_reference_2015_2020.csv',land_inputs/'feed_sources_before_resource_pooling.csv',
        resource_inputs/'nonmarket_supply.csv',resource_inputs/'forage_domestic_import_export_ledger.csv',forage_trade,
        *[evidence/n for n in ['country_physical_area_and_fodder_bounds.csv','raster_aggregation_manifest.json',
        'qcl_crop_mass_area_2020.csv','coproduct_trade_2020.csv','FI_Trade_PP_2023.1.0.zip','FI_Trade_2023.1.0.zip']],
        supplement/'feed_nutritional_tables_avg.csv',supplement/'DressingPerc.csv',supplement/'livestock_byproducts.csv']
    meta['source_hashes'].update({str(p.resolve()):file_hash(p) for p in inputs})
    spatial_evidence=json.loads((evidence/'raster_aggregation_manifest.json').read_text(encoding='utf8'))
    for record in spatial_evidence.values():
        if not isinstance(record,dict) or 'path' not in record:continue
        if file_hash(record['path'])!=record['sha256']:raise ValueError('Spatial source changed after aggregation')
        meta['source_hashes'][record['path']]=record['sha256']
    names=['S0_70_calibrate_feed_land_reference.py','feed_reference_calibration.py','feed_origin_land.py']
    meta['calibration_implementation_hashes']={n:file_hash(Path(__file__).parent/n) for n in names}
    meta['reference_calibration_policy']='derived_reference_only; total_DMI_fixed; named_ingredients_fixed; bounded_herbaceous_origins_and_proxy_yields; territorial_OPUL_C; existing_F_O_cover; unresolved_material_competing_uses_retained'
    meta['resource_audit_counts']=audit[~audit.source_kind.isin(['pasture','commodity_feed'])].groupby('source_kind').agg(pools=('passes','size'),passes=('passes','sum'),missing=('capacity_missing','sum')).to_dict('index')
    meta['land_reference_countries_adjusted']=int(land_audit.M49_Country_Code.nunique())
    meta['positive_pulse_harvest_without_physical_area']=int(raster.positive_pulse_harvest_without_physical_area.sum())
    meta['full_resource_closure']=False
    (output/'resource_validation.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    return {k:meta[k] for k in ['resource_audit_counts','land_reference_countries_adjusted','positive_pulse_harvest_without_physical_area','full_resource_closure']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','land-inputs','resource-inputs','evidence','forage-trade','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();print(json.dumps(prepare(a.bundle,a.land_inputs,a.resource_inputs,a.evidence,a.forage_trade,a.output),indent=2))
