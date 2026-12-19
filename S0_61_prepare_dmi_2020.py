"""Prepare traceable 2020 feed-DM accounts without changing the SEEDS model.

The authoritative output is annual feed DM by product/background activity.
The per-head column is an explicitly labelled inventory-equivalent adapter,
not an observed physiological intake. Run --apply only after inspecting outputs.
"""
from pathlib import Path
import argparse, datetime, hashlib, importlib.util, json, os, shutil, sys
import numpy as np
import pandas as pd

VERSION = 'SEEDS_DMI_2020_v8_20261022'
KEY = ['M49_Country_Code', 'livestock_commodity']
PRODUCT_MAP = {
    ('Cattle','Meat'):'Cattle, non-dairy', ('Cattle','Milk'):'Cattle, dairy',
    ('Buffalo','Meat'):'Buffalo, non-dairy', ('Buffalo','Milk'):'Buffalo, dairy',
    ('Sheep','Meat'):'Sheep, non-dairy', ('Sheep','Milk'):'Sheep, dairy',
    ('Goats','Meat'):'Goats, non-dairy', ('Goats','Milk'):'Goats, dairy',
    ('Chicken','Meat'):'Chickens, broilers', ('Chicken','Eggs'):'Chickens, layers',
    ('Pigs','Meat'):'Swine',
}
SPECIES = {v:k[0] for k,v in PRODUCT_MAP.items()}
SPECIES.update({'Asses':'Asses','Horses':'Horses','Mules and hinnies':'Mules',
    'Camel, dairy':'Camel','Camel, non-dairy':'Camel','Llamas':'Llamas',
    'Ducks':'Ducks','Turkeys':'Turkeys'})

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def norm(x):
    if pd.isna(x): return None
    return "'"+str(int(float(str(x).strip().lstrip("'")))).zfill(3)

def positive(x):
    return pd.notna(x) and np.isfinite(float(x)) and float(x)>0

def write_csv(df,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp'); df.to_csv(temp,index=False,encoding='utf-8-sig')
    try:
        temp.replace(path)
    except PermissionError:
        # Some synchronized Windows files allow writing but deny replacement.
        # Never change permissions or close another application's handle.
        if not path.is_file():raise
        with path.open('r+b') as handle:
            previous=handle.read()
            try:
                payload=temp.read_bytes()
                handle.seek(0);handle.write(payload);handle.truncate()
                handle.flush();os.fsync(handle.fileno())
            except Exception:
                handle.seek(0);handle.write(previous);handle.truncate();handle.flush()
                raise
        if path.read_bytes()!=payload:raise IOError('Write verification failed')
        temp.unlink()

def read_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module);return module

def model_production(code):
    """Reuse the current model's dictionary/production rules, without a solve."""
    sys.dont_write_bytecode=True
    b=Path(__file__).resolve().parent;sys.path.insert(0,str(b));os.environ['NZF_CODE_ROOT']=str(code)
    dll=None
    if os.name=='nt' and (Path(sys.executable).parent/'Library/bin').exists():
        dll=os.add_dll_directory(str(Path(sys.executable).parent/'Library/bin'))
    import S2_0_load_data as ld
    from S1_0_schema import ScenarioConfig
    paths=ld.DataPaths()
    u=ld.build_universe_from_dict_v3(paths.dict_v3_path,
        ScenarioConfig(years_hist_start=2015,years_hist_end=2020,years_future=[]))
    original=ld._faostat_wide_to_long
    def clean_attrs(frame,*args,**kwargs):
        clean=frame.copy(deep=False);clean.attrs={}
        return original(clean,*args,**kwargs)
    try:
        ld._faostat_wide_to_long=clean_attrs
        all_stats=ld.build_faostat_production_indicators(paths.production_faostat_csv,u,
            ld.load_emis_item_mappings(paths.dict_v3_path),fbs_csv=paths.fbs_csv)
    finally:
        ld._faostat_wide_to_long=original
        if dll is not None:dll.close()
    p=all_stats['production'];p=p[p.year.isin([2015,2020]) & p.commodity.isin(SPECIES)].copy()
    p['M49_Country_Code']=p.M49_Country_Code.map(norm)
    if p.duplicated(['M49_Country_Code','commodity','year']).any():
        raise ValueError('Nonunique current-model production accounts')
    return p

def gleam_allocation(raw,region,fcr):
    folder=raw/'S01_GLEAM/country_2015'
    inc=pd.read_csv(folder/'intakes.csv',comment='#')
    pro=pd.read_csv(folder/'production.csv',comment='#')
    if not inc.Unit.eq('kg DM/year').all():raise ValueError('GLEAM DM unit')
    if not pro.Unit.eq('kg/year').all():raise ValueError('GLEAM product unit')
    for d,keys in [(inc,['ISO3','Animal','LPS','feed_category']),
                   (pro,['ISO3','Animal','LPS','Item','Element'])]:
        if d.duplicated(keys).any():raise ValueError('Duplicate GLEAM source keys')
    iso=region.set_index('ISO3 Code').M49_Country_Code.to_dict()
    pro=pro[((pro.Item=='Meat')&(pro.Element=='CarcassWeight')) |
        (pro.Item.isin(['Milk','Eggs'])&(pro.Element=='Weight'))].copy()
    inc['M49_Country_Code']=inc.ISO3.map(iso)
    inc['source_row']=np.arange(len(inc))+8
    rows=[];checks=[]
    for (country,animal,lps),group in inc[inc.M49_Country_Code.notna()].groupby(
            ['M49_Country_Code','Animal','LPS']):
        total=float(group['DM.intake'].sum())
        if not np.isfinite(total) or total<0:raise ValueError('Invalid source intake')
        products=pro[(pro.ISO3==group.ISO3.iloc[0])&(pro.Animal==animal)&(pro.LPS==lps)]
        selected=[]
        for r in products.itertuples():
            if r.Total<=0:continue
            if (animal,r.Item) not in PRODUCT_MAP:raise ValueError('Unknown GLEAM product')
            par=fcr.get(country,animal,lps,r.Item)
            selected.append(dict(product=r.Item,gleam_product_kg_2015=float(r.Total),
                livestock_commodity=PRODUCT_MAP[(animal,r.Item)],
                fcr_kg_DM_per_kg_product=float(par['value']),fcr_source=par.get('source',''),
                fcr_source_member=par.get('member',''),fcr_source_row=par.get('row',''),
                fcr_proxy_note=par.get('proxy_note','')))
        denom=sum(x['gleam_product_kg_2015']*x['fcr_kg_DM_per_kg_product'] for x in selected)
        if total>0 and not denom and animal=='Cattle' and lps=='Feedlots':
            # Feedlot finishing belongs wholly to meat (GLEAM model description,
            # section 9.3.1). Its output is already in national cattle meat;
            # never add another copy of production to the denominator.
            for _,feed in group.iterrows():
                dm=float(feed['DM.intake'])
                rows.append(dict(M49_Country_Code=country,ISO3=group.ISO3.iloc[0],
                    species=animal,production_system=lps,feed_category=feed.feed_category,
                    source_intake_row=int(feed.source_row),source_dm_kg=dm,
                    allocation_fraction=1.,dm_kg_2015=dm,dm_kg_2015_milk_half=dm,
                    dm_kg_2015_milk_double=dm,product='Meat',
                    livestock_commodity='Cattle, non-dairy',gleam_product_kg_2015=0.,
                    fcr_kg_DM_per_kg_product=np.nan,fcr_source='GLEAM3_section1.5.2.1_Table1.4_feedlot_finishing',
                    fcr_source_member='GLEAM_3_Model_Description.pdf',fcr_source_row='PDF_pages19-20',
                    fcr_proxy_note='Feedlot feed assigned wholly to national meat; no additional product mass'))
            checks.append(dict(M49_Country_Code=country,species=animal,production_system=lps,
                source_dm_kg=total,allocated_dm_kg=total,unallocated_background_dm_kg=0.,
                closure_residual_kg=0.,status='feedlot_finishing_to_meat'))
            continue
        if total>0 and not denom:
            raise ValueError(f'Unallocated positive GLEAM intake: {country}/{animal}/{lps}')
        for item in selected:
            weight=item['gleam_product_kg_2015']*item['fcr_kg_DM_per_kg_product']/denom
            # Sensitivity changes only the relative milk weight, conserving each source total.
            milkden=sum(x['gleam_product_kg_2015']*x['fcr_kg_DM_per_kg_product']*
                (0.5 if x['product']=='Milk' else 1.) for x in selected)
            milkden2=sum(x['gleam_product_kg_2015']*x['fcr_kg_DM_per_kg_product']*
                (2. if x['product']=='Milk' else 1.) for x in selected)
            numerator=item['gleam_product_kg_2015']*item['fcr_kg_DM_per_kg_product']
            for _,feed in group.iterrows():
                rows.append(dict(M49_Country_Code=country,ISO3=group.ISO3.iloc[0],species=animal,
                    production_system=lps,feed_category=feed.feed_category,
                    source_intake_row=int(feed.source_row),source_dm_kg=float(feed['DM.intake']),
                    allocation_fraction=weight,dm_kg_2015=float(feed['DM.intake'])*weight,
                    dm_kg_2015_milk_half=float(feed['DM.intake'])*numerator*
                        (0.5 if item['product']=='Milk' else 1.)/milkden,
                    dm_kg_2015_milk_double=float(feed['DM.intake'])*numerator*
                        (2. if item['product']=='Milk' else 1.)/milkden2,**item))
        allocated=total if denom else 0.
        checks.append(dict(M49_Country_Code=country,species=animal,production_system=lps,
            source_dm_kg=total,allocated_dm_kg=allocated,unallocated_background_dm_kg=0.,
            closure_residual_kg=total-allocated,status='allocated' if total else 'zero_source'))
    detail=pd.DataFrame(rows)
    if detail.empty:raise ValueError('No GLEAM allocation produced')
    # Independent mass closure, not a copied total.
    summed=detail.groupby(['M49_Country_Code','species','production_system']).dm_kg_2015.sum()
    checks=pd.DataFrame(checks)
    for ix,r in checks.iterrows():
        k=(r.M49_Country_Code,r.species,r.production_system)
        checks.loc[ix,'allocated_dm_kg']=summed.get(k,0.)
        checks.loc[ix,'closure_residual_kg']=r.source_dm_kg-summed.get(k,0.)-r.unallocated_background_dm_kg
    if not np.allclose(checks.closure_residual_kg,0,atol=0.05,rtol=0):
        raise ValueError('GLEAM source allocation does not conserve DM')
    return detail,checks

def bridge_to_2020(detail,inventory,production,year_bridge='source_product_intensity'):
    if year_bridge not in ('source_product_intensity','species_inventory'):
        raise ValueError('Unknown DMI year bridge')
    p=production.pivot(index=['M49_Country_Code','commodity'],columns='year',values='production_t')
    p=p.rename(columns={2015:'output_t_2015',2020:'output_t_2020'}).reset_index().rename(columns={'commodity':'livestock_commodity'})
    base=detail.groupby(KEY,as_index=False).agg(dm_kg_2015=('dm_kg_2015','sum'),
        dm_kg_2015_milk_half=('dm_kg_2015_milk_half','sum'),
        dm_kg_2015_milk_double=('dm_kg_2015_milk_double','sum'),
        source_proxy_notes=('fcr_proxy_note',lambda x:'; '.join(sorted(set(str(a) for a in x if pd.notna(a) and str(a))))))
    gp=detail.drop_duplicates(KEY+['production_system'])
    gp=gp.groupby(KEY,as_index=False).gleam_product_kg_2015.sum()
    base=base.merge(gp,on=KEY,validate='one_to_one').merge(inventory,on=KEY,how='outer',validate='one_to_one')
    base=base.merge(p,on=KEY,how='left',validate='one_to_one')
    from product_source_scope import FIELDS
    meta=production[production.year.eq(2020)][['M49_Country_Code','commodity',
        'production_reconciliation_gate','production_reconciliation_method','production_reconciliation_source']+
        [name for name in FIELDS if name in production]]
    base=base.merge(meta.rename(columns={'commodity':'livestock_commodity'}),on=KEY,how='left',validate='one_to_one')
    out=[]
    for _,r in base.iterrows():
        n15,n20=r.stock2015,r.stock2020
        q15,q20=r.get('output_t_2015',np.nan),r.get('output_t_2020',np.nan)
        total15=r.dm_kg_2015
        row=r.to_dict();row.update(reference_year=2020,source_year=2015,
            species=SPECIES.get(r.livestock_commodity,''),annual_total_dmi_kg=np.nan,
            year_multiplier=np.nan,estimation_method='unresolved',source_id='',
            intake_basis='allocated_feed_per_reported_inventory_head',
            coefficient_interpretation='feed_allocation_coefficient_not_physiological_DMI')
        parent15=r.get('parent_stock2015',np.nan);parent20=r.get('parent_stock2020',np.nan)
        if (year_bridge=='species_inventory' and positive(total15) and positive(parent15)
                and positive(parent20) and (positive(q20) or positive(n20))):
            # Preserve domestic species feed per reported resident inventory.
            # Imported animals slaughtered here must not automatically bring a
            # second full lifetime feed budget. Product shares remain the 2015
            # allocation; productivity/diet change is a declared sensitivity.
            factor=parent20/parent15
            row.update(annual_total_dmi_kg=total15*factor,year_multiplier=factor,
                estimation_method='gleam2015_species_inventory_bridge_fixed_product_allocation',
                source_id='S01_GLEAM3_2015;FAOSTAT_parent_species_inventory_2015_2020',
                source_proxy_notes=str(row.get('source_proxy_notes',''))+'; Fixed 2015 allocated feed per resident species head; source stock changes retained; product allocation and diet held constant')
        elif positive(total15) and positive(q20):
            if positive(r.gleam_product_kg_2015):
                factor=q20*1000/r.gleam_product_kg_2015
                method='gleam2015_fcr_allocation_source_coherent_product_intensity'
            else:
                factor=np.nan;method='unresolved_no_reference_output'
            row.update(annual_total_dmi_kg=total15*factor,year_multiplier=factor,
                estimation_method=method,source_id='S01_GLEAM3_2015;S03_Sandstrom2022;SEEDS_reconciled_production')
        elif positive(total15) and positive(n20) and positive(n15):
            factor=n20/n15
            row.update(annual_total_dmi_kg=total15*factor,year_multiplier=factor,
                estimation_method='gleam2015_allocated_background_inventory_growth',
                source_id='S01_GLEAM3_2015;FAOSTAT_archived_inventory')
        elif not positive(n20) and not positive(q20) and r.get('status')=='inactive':
            row.update(annual_total_dmi_kg=0.,year_multiplier=0.,
                estimation_method='inactive_reference_account',source_id='FAOSTAT_archived_inventory')
        if positive(row['annual_total_dmi_kg']) and positive(n20):
            row['annual_dmi_kg_per_head']=row['annual_total_dmi_kg']/n20
        else:row['annual_dmi_kg_per_head']=np.nan
        row['source_to_model_product_ratio_2015']=r.gleam_product_kg_2015/(q15*1000) if positive(r.gleam_product_kg_2015) and positive(q15) else np.nan
        row['annual_total_dmi_kg_same_model_growth_alternative']=total15*q20/q15 if positive(total15) and positive(q15) and positive(q20) else np.nan
        row['dm_kg_2015_national_product_calibrated']=total15*q15*1000/r.gleam_product_kg_2015 if positive(total15) and positive(q15) and positive(r.gleam_product_kg_2015) else np.nan
        row['activity_type']='product' if positive(q20) else 'background'
        row['year_bridge_basis']=year_bridge
        row['stock_scaled_total_dmi_kg']=total15*n20/n15 if positive(total15) and positive(n15) and positive(n20) else np.nan
        for label in ['milk_half','milk_double']:
            row['annual_total_dmi_kg_'+label]=r.get('dm_kg_2015_'+label,np.nan)*row['year_multiplier']
        out.append(row)
    return pd.DataFrame(out)

def fill_species_candidates(accounts,region,defaults,country_regions):
    """Explicit source defaults/within-species donors, never an unlabelled fill."""
    result=accounts.copy()
    reg=region.set_index('M49_Country_Code')
    result['donor_region']=result.M49_Country_Code.map(lambda c:country_regions.get(str(c).lstrip("'")))
    if result.donor_region.isna().any():raise ValueError('Missing explicit geographic donor region')
    result['proxy_review_required']=result.source_proxy_notes.fillna('').ne('')
    for i,r in result.iterrows():
        if positive(r.annual_total_dmi_kg) or r.estimation_method=='inactive_reference_account':continue
        if not positive(r.stock2020):continue
        entry=defaults.get(r.livestock_commodity)
        if entry is None:continue
        n=float(r.stock2020)
        d=dict(entry)
        if d['method']=='camel_lactation_energy':
            if not positive(r.output_t_2020):continue
            dailyme=d['maintenance_MJ_day']
            total=(365*n*dailyme+1000*r.output_t_2020*d['milk_MJ_kg']/d['lactation_efficiency'])/d['diet_ME_MJ_kg_DM']
        else:
            daily=d.get('daily_dmi_kg')
            if daily is None:
                bw=d['body_weight_kg']
                if r.livestock_commodity=='Horses':
                    iso=str(reg.loc[r.M49_Country_Code,'ISO3 Code'])
                    # The official IPCC geographic split is recorded in the parameter file.
                    bw=d['high_weight_kg'] if iso in d['high_weight_iso3'] else bw
                daily=bw*d['daily_fraction_body_weight']
            total=365*n*daily
        result.loc[i,'annual_total_dmi_kg']=total
        result.loc[i,'annual_dmi_kg_per_head']=total/n
        result.loc[i,'estimation_method']=d['method']
        result.loc[i,'source_id']=d['source_id']
        result.loc[i,'source_year']=d.get('source_year',np.nan)
        result.loc[i,'source_proxy_notes']=d['note']
        result.loc[i,'intake_basis']='species_reference_intake_per_reported_inventory_head'
        result.loc[i,'coefficient_interpretation']='species_reference_estimate_not_country_observation'
        result.loc[i,'proxy_review_required']=True
    # Remaining GLEAM-species gaps: use directly anchored national product coefficients,
    # not newly filled rows as donors. Every donor and level remains identifiable.
    anchored=(result.estimation_method.str.startswith('gleam2015_fcr_allocation') |
        result.estimation_method.eq('gleam2015_species_inventory_bridge_fixed_product_allocation') |
        result.estimation_method.isin(['growing_dromedary_study_proxy',
            'camel_lactation_energy','age_integrated_poultry_inventory_reference']))
    original=result[anchored &
        result.output_t_2020.gt(0) & result.annual_total_dmi_kg.gt(0)].copy()
    original['coef']=original.annual_total_dmi_kg/(1000*original.output_t_2020)
    for i,r in result.iterrows():
        if positive(r.annual_total_dmi_kg) or r.estimation_method=='inactive_reference_account':continue
        if not positive(r.output_t_2020):continue
        donors=original[original.livestock_commodity.eq(r.livestock_commodity)]
        regional=donors[donors.donor_region.eq(r.donor_region)]
        scope='same_region' if len(regional)>=3 else 'global_same_product'
        if len(regional)>=3:donors=regional
        if donors.empty:continue
        # Weighted ratio of totals; no unweighted mean of per-country intensities.
        coef=donors.annual_total_dmi_kg.sum()/(1000*donors.output_t_2020.sum())
        total=coef*r.output_t_2020*1000
        result.loc[i,'annual_total_dmi_kg']=total
        result.loc[i,'annual_dmi_kg_per_head']=total/r.stock2020 if positive(r.stock2020) else np.nan
        result.loc[i,'estimation_method']='explicit_'+scope+'_product_coefficient_proxy'
        result.loc[i,'source_id']=';'.join(sorted(set(donors.source_id.astype(str))))
        result.loc[i,'source_proxy_notes']='donors='+','.join(donors.M49_Country_Code.astype(str))
        result.loc[i,'proxy_review_required']=True
    return result

def finish_accounts(accounts):
    a=accounts.copy()
    a['reference_year']=2020
    a['stock_basis']='reported_inventory_equivalent'
    a['herd_account_id']='feed_account::'+a.livestock_commodity.astype(str)
    a['source_reference_year']=a.source_year
    a['feed_dm_kg_per_kg_output']=a.annual_total_dmi_kg/(a.output_t_2020*1000).where(a.output_t_2020.gt(0))
    a['feed_dm_kg_per_t_output']=1000*a.feed_dm_kg_per_kg_output
    a['readiness']=np.select([
        a.estimation_method.eq('inactive_reference_account'),
        a.annual_total_dmi_kg.gt(0)&a.stock2020.gt(0),
        a.annual_total_dmi_kg.gt(0)&a.output_t_2020.gt(0)],
        ['inactive','numeric_prepared_with_declared_basis','product_total_ready_stock_unresolved'],
        default='unresolved')
    a['reference_note']=a.get('reference_note',pd.Series('',index=a.index)).fillna('').astype(str)+\
        '; 2020 model estimate; original source year retained; per-head values are feed-account equivalents, not Tier-2 animal inputs'
    species_evidence=a.groupby(['M49_Country_Code','species']).dm_kg_2015.transform('sum').gt(0)
    no_evidence=(a.readiness.eq('unresolved') & ~a.stock2015.gt(0) & ~a.stock2020.gt(0)
        & ~a.output_t_2015.gt(0) & ~a.output_t_2020.gt(0) & ~a.dm_kg_2015.gt(0)
        & ~a.parent_stock2015.gt(0) & ~a.parent_stock2020.gt(0) & ~species_evidence
        & ~a.species_activity_evidence.fillna(False).astype(bool) & ~a.raw_product_t2015.gt(0) & ~a.raw_product_t2020.gt(0))
    a.loc[no_evidence,'readiness']='no_activity_evidence'
    a['requires_main_model_adapter']=False
    a['main_model_adapter']='dmi_reference_20261021_v1'
    a['production_review_required']=(a.output_t_2020.fillna(0).le(0)&a.dm_kg_2015.gt(0)
        & ~a.readiness.eq('inactive'))
    # Product-allocated feed and physical cohorts are different ledgers. A
    # subgroup with no allocated source product is already inside the GLEAM
    # species total; requiring a second independent DMI duplicates its feed.
    # This applies only where the same species' inventory-bridged source DM is
    # present. Direct per-head species recipes do not satisfy this proof.
    a['scope_resolution']='existing_product_or_background_basis'
    source_species=a.groupby(['M49_Country_Code','species']).dm_kg_2015.transform('sum').gt(0)
    covered_source=a.estimation_method.eq('gleam2015_species_inventory_bridge_fixed_product_allocation') & a.annual_total_dmi_kg.gt(0)
    covered=covered_source.groupby([a.M49_Country_Code,a.species]).transform('any')
    physical_only=(a.readiness.eq('unresolved') & ~a.output_t_2020.gt(0) &
        ~a.dm_kg_2015.gt(0) & source_species & covered & a.parent_stock2020.gt(0))
    a.loc[physical_only,'readiness']='covered_by_species_product_feed_allocation'
    a.loc[physical_only,'activity_type']='physical_group_only'
    a.loc[physical_only,'scope_resolution']='physical_population_retained_feed_already_allocated_to_species_products'
    declared_zero=(a.output_t_2020.eq(0)&a.annual_total_dmi_kg.gt(0)&a.stock2020.gt(0)&
        a.production_reconciliation_method.eq('same_year_exact_QCL_leaf_mass_with_source_flag'))
    a.loc[declared_zero,'production_review_required']=False
    a.loc[declared_zero,'scope_resolution']='zero_reference_product_resident_herd_feed_retained_with_source_evidence'
    from dmi_herd_completion import resident_scope_mask
    resident = resident_scope_mask(a)
    a.loc[resident,'production_review_required'] = False
    a.loc[resident,'scope_resolution'] = 'independent_resident_herd_feed_product_mass_unobserved_or_zero'
    a['production_input_sync_required']=a.production_reconciliation_gate.fillna('not_required').ne('not_required')
    from nonresident_livestock import nonresident_scope_mask
    nonresident = nonresident_scope_mask(a)
    a.loc[nonresident,'readiness'] = 'nonresident_slaughter_scope_reconciled'
    a.loc[nonresident,'production_review_required'] = False
    a.loc[nonresident,'scope_resolution'] = 'imported_meat_slaughter_preserved_no_resident_lifetime_feed'
    a['deployment_status']=np.where(a.production_review_required,
        'review_production_missing_or_zero_before_use','adapter_implemented_candidate_scientific_review_pending')
    a['activity_type']=np.where(a.production_review_required,'output_unresolved',a.activity_type)
    from product_source_scope import validated_excluded_product_keys
    from model_scaffold_scope import POLICY as SCAFFOLD_POLICY, RESIDENT_STATUS
    scoped=validated_excluded_product_keys(a.assign(year=2020,production_t=a.output_t_2020,
                                                   commodity=a.livestock_commodity))
    scaffold_all=pd.Series([scoped.get((c,l),{}).get('product_scope_policy')==SCAFFOLD_POLICY
        for c,l in a[KEY].itertuples(index=False,name=None)],index=a.index)
    resident_scaffold=pd.Series([scoped.get((c,l),{}).get('product_scope_status')==RESIDENT_STATUS
        for c,l in a[KEY].itertuples(index=False,name=None)],index=a.index) & scaffold_all
    if resident_scaffold.any():
        for year in (2015,2020):
            expected=pd.to_numeric(a.loc[resident_scaffold,f'product_scope_resident_stock{year}'],errors='raise')
            for field in [f'stock{year}',f'parent_stock{year}']:
                actual=pd.to_numeric(a.loc[resident_scaffold,field],errors='raise')
                if not (np.isfinite(actual)&actual.gt(0)&np.isclose(actual,expected,rtol=1e-10,atol=1e-6)).all():
                    raise ValueError('Resident scaffold withdrawal must preserve independently pinned physical stock')
        dm=pd.to_numeric(a.loc[resident_scaffold,'annual_total_dmi_kg'],errors='raise')
        if not (np.isfinite(dm)&dm.gt(0)).all():
            raise ValueError('Resident scaffold withdrawal must retain independently prepared positive feed')
        a.loc[resident_scaffold,'activity_type']='background'
        a.loc[resident_scaffold,'product_scope_resident_activity']='withdrawn_product_with_resident_herd'
        a.loc[resident_scaffold,'scope_resolution']='unverified_product_withdrawn_independent_resident_herd_and_feed_retained'
        a.loc[resident_scaffold,'production_review_required']=False
        a.loc[resident_scaffold,'deployment_status']='adapter_implemented_candidate_scientific_review_pending'
    scaffold=scaffold_all & ~resident_scaffold
    # A source-less processing scaffold is outside resident production scope;
    # it is not evidence of zero physical stock. Reject every independent
    # activity signal before assigning zero *model* feed to that exclusion.
    for field in ['stock2015','stock2020','parent_stock2015','parent_stock2020',
                  'output_t_2015','output_t_2020','dm_kg_2015','annual_total_dmi_kg']:
        values=pd.to_numeric(a[field],errors='raise')
        if (scaffold & values.notna() & (~np.isfinite(values) | values.ne(0))).any():
            raise ValueError('Scaffold exclusion cannot erase independent stock, output or feed activity')
    a.loc[scaffold,'annual_total_dmi_kg']=0.
    a.loc[scaffold,'year_multiplier']=0.
    for field in ['annual_dmi_kg_per_head','feed_dm_kg_per_t_output','feed_dm_kg_per_kg_output']:
        a.loc[scaffold,field]=np.nan
    a.loc[scaffold,'estimation_method']='validated_source_only_model_scaffold_exclusion'
    a.loc[scaffold,'activity_type']='excluded_model_scaffold'
    a.loc[scaffold,'readiness']='excluded_model_scaffold_scope_reconciled'
    a.loc[scaffold,'scope_resolution']='source_only_model_quantity_withdrawn_physical_stock_remains_unknown_or_independently_zero'
    a.loc[scaffold,'production_review_required']=False
    excluded=pd.Series([(c,l) in scoped for c,l in a[KEY].itertuples(index=False,name=None)],index=a.index) & ~scaffold_all
    if (excluded & (~a.stock2020.eq(0) | ~a.parent_stock2020.eq(0) | ~a.annual_total_dmi_kg.eq(0))).any():
        raise ValueError('Reviewed product withdrawal cannot erase a positive or unknown resident herd')
    a.loc[excluded,'activity_type']='excluded_unverified_product'
    a.loc[excluded,'readiness']='excluded_unverified_product_scope_reconciled'
    a.loc[excluded,'scope_resolution']='unverified_product_estimate_withdrawn_unknown_mass_zero_resident_scope'
    a.loc[excluded,'production_review_required']=False
    return a

def validate(accounts,allocation,checks,inventory):
    if accounts.duplicated(KEY).any():raise ValueError('Duplicate DMI accounts')
    active=accounts[accounts.readiness.eq('numeric_prepared_with_declared_basis')]
    if active.empty:raise ValueError('No numeric DMI prepared')
    vals=active.annual_dmi_kg_per_head
    if (~np.isfinite(vals)|vals.le(0)).any():raise ValueError('Invalid DMI')
    reconstructed=active.stock2020*active.annual_dmi_kg_per_head
    if not np.allclose(reconstructed,active.annual_total_dmi_kg,rtol=1e-12,atol=0.001):
        raise ValueError('Stock times DMI fails annual total reconstruction')
    prod=accounts[accounts.output_t_2020.gt(0)&accounts.annual_total_dmi_kg.gt(0)]
    if not np.allclose(prod.feed_dm_kg_per_kg_output*prod.output_t_2020*1000,
            prod.annual_total_dmi_kg,rtol=1e-12,atol=0.001):
        raise ValueError('Product coefficient fails annual total reconstruction')
    for col in ['dm_kg_2015','dm_kg_2015_milk_half','dm_kg_2015_milk_double']:
        totals=allocation.groupby(['M49_Country_Code','species','production_system'])[col].sum()
        c=checks.set_index(['M49_Country_Code','species','production_system'])
        expected=c.loc[totals.index,'source_dm_kg']
        if not np.allclose(totals,expected,rtol=1e-12,atol=0.05):raise ValueError('Sensitivity violates source closure')
    return dict(version=VERSION,reference_year=2020,account_count=len(accounts),
        numeric_per_head_count=len(active),product_total_count=len(prod),
        by_readiness=accounts.readiness.value_counts().to_dict(),
        by_method=accounts.estimation_method.value_counts().to_dict(),
        source_allocation_max_residual_kg=float(checks.closure_residual_kg.abs().max()),
        stock_dmi_max_residual_kg=float(abs(reconstructed-active.annual_total_dmi_kg).max()),
        scientific_status='estimates_with_explicit_allocation_and_proxy_assumptions',
        full_feed_bundle_ready=False,main_model_modified=True,
        preprocessor_modifies_main_model=False,main_model_adapter_implemented=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--code-root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--output',type=Path,help='Isolated DMI output directory; leaves the active bundle unchanged')
    parser.add_argument('--livestock-source',type=Path,help='Official normalized FAOSTAT livestock observations with flags and row provenance')
    parser.add_argument('--livestock-census-source',type=Path,help='Dated national census references extracted from FAO GLW metadata')
    parser.add_argument('--resident-stock-observations',type=Path,help='Source-located national physical population observations or explicitly dated estimates')
    parser.add_argument('--nonresident-slaughter-evidence',type=Path,help='Source-backed meat/slaughter throughput separated from observed zero resident stock')
    parser.add_argument('--product-scope-reviews',type=Path,help='Individually pinned source-vintage withdrawals; preserve unknown mass and independent zero-stock evidence')
    parser.add_argument('--model-scaffold-reviews',type=Path,help='Individually pinned source-less processed-row reviews; physical stock remains unknown')
    parser.add_argument('--model-scaffold-proof',type=Path,help='Content-pinned historical/current source audit accompanying model-scaffold reviews')
    parser.add_argument('--herd-completion-targets',type=Path,help='Independent whole-herd DMI targets with every subgroup and allocation provenance')
    parser.add_argument('--year-bridge',choices=['source_product_intensity','species_inventory'],
        default='species_inventory',help='Resident species inventory bridge by default; source_product_intensity retains the former sensitivity')
    args=parser.parse_args();code=args.code_root
    if bool(args.model_scaffold_reviews) != bool(args.model_scaffold_proof):
        parser.error('--model-scaffold-reviews and --model-scaffold-proof must be supplied together')
    b=Path(__file__).resolve().parent;root=code/'input/Land/Feed_pasture'
    raw=root/'raw_update_20261020';verified=root/'verified_20261020'
    if args.livestock_source is None:
        official_default=verified/'supplemental/faostat_qcl_livestock_2015_2020.csv'
        if official_default.is_file():args.livestock_source=official_default
    if args.livestock_census_source is None:
        census_default=verified/'supplemental/glw_physical_reference_2020.csv'
        if census_default.is_file():args.livestock_census_source=census_default
    if args.output is not None and args.apply:
        parser.error('Inspect isolated --output first; publish it as part of a coherent feed/land candidate bundle')
    dest=args.output if args.output is not None else verified/'dmi_2020'
    dest.mkdir(parents=True,exist_ok=True)
    helpers=b/'dmi_preparation_20261021'
    species_parameters = root / 'Parameters/species_reference_parameters.json'
    invmod=read_module('dmi_inventory',helpers/'dmi_inventory.py')
    fcrmod=read_module('dmi_fcr',helpers/'dmi_fcr.py')
    template_path=dest/'intake_template_before.csv'
    if not template_path.exists():
        original_template=verified/'dmi_2020/intake_template_before.csv'
        shutil.copy2(original_template if original_template.exists() else verified/'intake.csv',template_path)
    template=pd.read_csv(template_path);template.M49_Country_Code=template.M49_Country_Code.map(norm)
    region=pd.read_excel(raw/'S25_SEEDS_Reference/dict_v3_snapshot.xlsx',sheet_name='region')
    region.M49_Country_Code=region.M49_Country_Code.map(norm)
    modelcountries=set(pd.read_csv(verified/'land.csv').M49_Country_Code.map(norm))
    region=region[region.M49_Country_Code.isin(modelcountries)].copy()
    if region.M49_Country_Code.duplicated().any():raise ValueError('Country map duplicate')
    print('Loading existing model production accounts...',flush=True)
    production=model_production(code)
    write_csv(production,dest/'model_production_2015_2020.csv')
    prodmod=read_module('dmi_production',helpers/'dmi_production.py')
    production,production_audit=prodmod.reconcile_production(code,production)
    from dmi_preparation_20261021.dmi_completion import recover_product_mass, extend_species_parameters
    production,production_audit=recover_product_mass(production,production_audit,
        pd.read_csv(code/prodmod.SCL_REL,low_memory=False),str(code/prodmod.SCL_REL),modelcountries)
    write_csv(production,dest/'production_reference_2015_2020.csv')
    write_csv(production_audit,dest/'production_reference_adjustments.csv')
    official_source=None
    if args.livestock_source:
        from dmi_preparation_20261021.dmi_scope import read_source,reconcile_mass
        official_source=read_source(args.livestock_source)
        production,production_audit=reconcile_mass(production,production_audit,official_source)
        write_csv(production,dest/'production_reference_2015_2020.csv')
        write_csv(production_audit,dest/'production_reference_adjustments.csv')
    from dmi_herd_completion import extend_inventory_activity_template
    template=extend_inventory_activity_template(template,production,official_source,modelcountries)
    write_csv(template,dest/'intake_template_complete_activity_scope.csv')
    if args.resident_stock_observations:
        from dmi_herd_completion import extend_inventory_template
        template=extend_inventory_template(template,pd.read_csv(args.resident_stock_observations),modelcountries)
    inventory=invmod.build_inventory(code,template,production,official_source=official_source)
    if args.livestock_census_source:
        from dmi_preparation_20261021.dmi_scope import supplement_census_inventory
        inventory=supplement_census_inventory(inventory,pd.read_csv(args.livestock_census_source))
    if args.resident_stock_observations:
        from dmi_herd_completion import apply_physical_stock_evidence
        inventory=apply_physical_stock_evidence(inventory,pd.read_csv(args.resident_stock_observations))
    if args.product_scope_reviews:
        if official_source is None:raise ValueError('Product-scope review needs the newer official source observations')
        from product_source_scope import withdraw_unverified_product_estimates
        production,scope_review=withdraw_unverified_product_estimates(production,inventory,
            pd.read_csv(args.product_scope_reviews),official_source)
        production_audit=pd.concat([production_audit,scope_review],ignore_index=True)
        write_csv(scope_review,dest/'product_scope_withdrawal_audit.csv')
        write_csv(production,dest/'production_reference_2015_2020.csv')
        write_csv(production_audit,dest/'production_reference_adjustments.csv')
        mass=production.set_index(['M49_Country_Code','commodity','year']).production_t
        for year in (2015,2020):
            inventory[f'production_t{year}']=[mass.get((r.M49_Country_Code,r.livestock_commodity,year),np.nan)
                for r in inventory.itertuples(index=False)]
    if args.model_scaffold_reviews:
        from model_scaffold_scope import withdraw_unverified_model_scaffolds
        reviews=pd.read_csv(args.model_scaffold_reviews)
        proof_sha=sha(args.model_scaffold_proof)
        if ('proof_sha256' not in reviews or not reviews.proof_sha256.eq(proof_sha).all()
            or 'proof_path' not in reviews or not reviews.proof_path.map(
                lambda value:Path(value).resolve()==args.model_scaffold_proof.resolve()).all()):
            raise ValueError('Scaffold review must pin the supplied proof path and content hash')
        production,scaffold_audit=withdraw_unverified_model_scaffolds(production,inventory,
            reviews,proof_path=args.model_scaffold_proof,proof_sha256=proof_sha)
        production_audit=pd.concat([production_audit,scaffold_audit],ignore_index=True)
        write_csv(scaffold_audit,dest/'model_scaffold_withdrawal_audit.csv')
        write_csv(production,dest/'production_reference_2015_2020.csv')
        write_csv(production_audit,dest/'production_reference_adjustments.csv')
        mass=production.set_index(['M49_Country_Code','commodity','year']).production_t
        for year in (2015,2020):
            inventory[f'production_t{year}']=[mass.get((r.M49_Country_Code,r.livestock_commodity,year),np.nan)
                for r in inventory.itertuples(index=False)]
    if official_source is not None or args.resident_stock_observations:
        from dmi_preparation_20261021.dmi_scope import estimate_group_shares
        # The authors' country-region mapping is the same donor geography used
        # by the source diet module; physical counts never use feed fractions.
        physical_regions=fcrmod.FCRLookup(raw,region).country_regions
        inventory=estimate_group_shares(inventory,{c:physical_regions.get(str(c).lstrip("'")) for c in inventory.M49_Country_Code})
    write_csv(inventory,dest/'stock_reference_2015_2020.csv')
    print('Allocating source DM and bridging to 2020...',flush=True)
    fcr=fcrmod.FCRLookup(raw,region)
    allocation,checks=gleam_allocation(raw,region,fcr)
    write_csv(allocation,dest/'gleam_allocation_2015.csv')
    write_csv(checks,dest/'gleam_source_closure.csv')
    if args.livestock_census_source:
        from dmi_preparation_20261021.dmi_scope import reconcile_missing_gleam_products
        production,scope_audit=reconcile_missing_gleam_products(production,inventory,allocation)
        production_audit=pd.concat([production_audit,scope_audit],ignore_index=True)
        write_csv(production,dest/'production_reference_2015_2020.csv')
        write_csv(production_audit,dest/'production_reference_adjustments.csv')
        final_mass=production.set_index(['M49_Country_Code','commodity','year']).production_t
        for y in (2015,2020):
            inventory[f'production_t{y}']=[final_mass.get((r.M49_Country_Code,r.livestock_commodity,y),np.nan)
                for r in inventory.itertuples(index=False)]
        write_csv(inventory,dest/'stock_reference_2015_2020.csv')
    accounts=bridge_to_2020(allocation,inventory,production,args.year_bridge)
    defaults=json.loads(species_parameters.read_text(encoding='utf-8'))
    defaults=extend_species_parameters(defaults)
    (dest/'species_parameters_applied.json').write_text(json.dumps(defaults,indent=2),encoding='utf8')
    accounts=fill_species_candidates(accounts,region,defaults,fcr.country_regions)
    if args.herd_completion_targets:
        from dmi_herd_completion import complete_herds
        accounts,herd_audit=complete_herds(accounts,pd.read_csv(args.herd_completion_targets))
        write_csv(herd_audit,dest/'independent_herd_completion_audit.csv')
    if args.nonresident_slaughter_evidence:
        from nonresident_livestock import apply_nonresident_slaughter_scope
        accounts=apply_nonresident_slaughter_scope(accounts,pd.read_csv(args.nonresident_slaughter_evidence))
    accounts=finish_accounts(accounts)
    feed2020=allocation.merge(accounts[KEY+['year_multiplier','estimation_method']],on=KEY,validate='many_to_one')
    feed2020['dm_kg_2020']=feed2020.dm_kg_2015*feed2020.year_multiplier
    write_csv(feed2020,dest/'feed_category_accounts_2020.csv')
    validation=validate(accounts,allocation,checks,inventory)
    validation['year_bridge_basis']=args.year_bridge
    validation['production_reference_audit_rows']=len(production_audit)
    validation['production_reference_applied_rows']=int(production_audit.applied.sum())
    validation['egg_mass_estimated_2020']=int(production_audit.status.eq('estimated_2020_hen_egg_mass').sum())
    validation['egg_mass_recovered_from_SCL_2020']=int(production_audit.status.eq('same_year_SCL_hen_mass_recovered').sum())
    validation['egg_unresolved_2020']=int((production_audit.year.eq(2020)&~production_audit.applied&production_audit.gate.ne('not_required')).sum())
    validation['feedlot_finishing_source_count']=int(checks.status.eq('feedlot_finishing_to_meat').sum())
    validation['feedlot_finishing_dm_kg_2015']=float(checks.loc[checks.status.eq('feedlot_finishing_to_meat'),'source_dm_kg'].sum())
    validation['original_one_head_accounts']=int(inventory.original_model_stock2020.eq(1).sum())
    validation['original_one_head_with_positive_output']=int((inventory.original_model_stock2020.eq(1)&inventory.production_t2020.gt(0)).sum())
    validation['production_review_required_count']=int((accounts.production_review_required|accounts.production_input_sync_required).sum())
    write_csv(accounts,dest/'intake_accounts_2020.csv')
    write_csv(accounts[KEY+['scope_resolution','activity_type','readiness','stock2020',
        'parent_stock2020','output_t_2020','dm_kg_2015','annual_total_dmi_kg','production_reconciliation_source']],
        dest/'activity_scope_decisions_2020.csv')
    write_csv(accounts[accounts.output_t_2020.gt(0)&accounts.annual_total_dmi_kg.gt(0)],dest/'product_feed_coefficients_2020.csv')
    write_csv(accounts[accounts.activity_type.eq('background')],dest/'background_feed_2020.csv')
    write_csv(accounts[accounts.readiness.isin(['unresolved','product_total_ready_stock_unresolved'])],dest/'remaining_dmi_gaps.csv')
    write_csv(accounts[accounts.readiness.eq('inactive')],dest/'inactive_accounts_2020.csv')
    write_csv(accounts[accounts.readiness.eq('no_activity_evidence')],dest/'accounts_without_activity_evidence.csv')
    write_csv(accounts[accounts.production_review_required|accounts.production_input_sync_required],dest/'production_review_required.csv')
    correction=inventory[(inventory.original_model_stock2020.eq(1)&~inventory.stock2020.eq(1)) |
        inventory.stock_delta2020.fillna(0).abs().gt(1e-6)]
    write_csv(correction,dest/'stock_corrections_2020.csv')
    ready=accounts[accounts.readiness.eq('numeric_prepared_with_declared_basis')].copy()
    first=KEY+['annual_dmi_kg_per_head','stock_basis','reference_year','source_id','herd_account_id','activity_type']
    ready=ready[first+[x for x in ready.columns if x not in first]]
    write_csv(ready,dest/'intake_ready_2020.csv')
    if args.apply:
        backup=dest/'before_apply';backup.mkdir(exist_ok=True)
        for fn in ['intake.csv','manifest.json','readiness.json','required_data_gaps.csv']:
            if (verified/fn).exists() and not (backup/fn).exists():shutil.copy2(verified/fn,backup/fn)
        write_csv(ready,verified/'intake.csv')
        manifest=json.loads((verified/'manifest.json').read_text(encoding='utf-8-sig'))
        manifest['status']='candidate_incomplete'
        manifest['dmi_preparation']={**validation,'intake_file':'intake.csv',
            'authoritative_accounts':'dmi_2020/intake_accounts_2020.csv',
            'stock_override_required':'dmi_2020/stock_reference_2015_2020.csv',
            'legacy_stock_basis_gate':'implemented_frozen_product_and_stock_ledger'}
        (verified/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
        state=json.loads((verified/'readiness.json').read_text(encoding='utf-8-sig'))
        oldgaps=pd.read_csv(verified/'required_data_gaps.csv')
        othergaps=oldgaps[oldgaps.file.ne('intake.csv')].copy()
        newgaps=[]
        for _,r in accounts.iterrows():
            if r.readiness in ['unresolved','product_total_ready_stock_unresolved']:
                newgaps.append(dict(file='intake.csv',M49_Country_Code=r.M49_Country_Code,
                    livestock_commodity=r.livestock_commodity,field='DMI_or_stock_account',
                    reason=r.readiness,prepared_supporting_tables='dmi_2020/intake_accounts_2020.csv',
                    remaining_action='Resolve only the identified active-source or denominator gap; no arbitrary one-head floor'))
            if r.production_review_required or r.production_input_sync_required:
                newgaps.append(dict(file='intake.csv',M49_Country_Code=r.M49_Country_Code,
                    livestock_commodity=r.livestock_commodity,field='production_reference',
                    reason='production_reference_missing_or_requires_model_sync',
                    prepared_supporting_tables='dmi_2020/production_review_required.csv',
                    remaining_action='Audit original product units and mapping before deployment'))
        combined=pd.concat([othergaps,pd.DataFrame(newgaps)],ignore_index=True)
        write_csv(combined,verified/'required_data_gaps.csv')
        state['gap_rows']=len(combined)
        state['by_file']=combined.file.value_counts().sort_index().to_dict()
        state['dmi_preparation']=validation
        state['schema_validation']='DMI adapter implemented; rerun S0_66 for source, resource and land diagnostics'
        (verified/'readiness.json').write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding='utf-8')
    sources=[raw/'S01_GLEAM/country_2015/intakes.csv',raw/'S01_GLEAM/country_2015/production.csv',
        raw/'S01_GLEAM/GLEAM_3_Model_Description.pdf',species_parameters,
        helpers/'dmi_completion.py',
        raw/'S03_Sandstrom/Data.zip',raw/'S08_Mekonnen/Appendices_I_to_V.doc',
        code/'input/Manure_Stock/retired-unused-raw/Environment_LivestockManure_E_All_Data_NOFLAG.csv',
        code/'input/Production_Trade/retired-unused-raw/Production_Crops_Livestock_E_All_Data_NOFLAG_2.csv',
        code/'input/Production_Trade/Production_Crops_Livestock_E_All_Data_NOFLAG_yield_refilled_baseYearFilled.csv']
    scl_source=code/prodmod.SCL_REL
    if scl_source.is_file():sources.append(scl_source)
    if args.livestock_source:sources.append(args.livestock_source.resolve())
    if args.livestock_census_source:sources.append(args.livestock_census_source.resolve())
    if args.resident_stock_observations:sources.append(args.resident_stock_observations.resolve())
    if args.herd_completion_targets:sources.append(args.herd_completion_targets.resolve())
    if args.nonresident_slaughter_evidence:sources.append(args.nonresident_slaughter_evidence.resolve())
    if args.product_scope_reviews:sources.append(args.product_scope_reviews.resolve())
    if args.model_scaffold_reviews:sources.extend([args.model_scaffold_reviews.resolve(),args.model_scaffold_proof.resolve(),b/'model_scaffold_scope.py'])
    sources.extend([b/'product_source_scope.py',b/'nonresident_livestock.py',b/'dmi_herd_completion.py',Path(__file__).resolve(),*helpers.glob('*.py')])
    validation['source_hashes']={str(p.relative_to(code) if p.is_relative_to(code) else p):sha(p) for p in sources}
    validation['output_hashes']={p.name:sha(p) for p in dest.glob('*.csv')}
    (dest/'validation.json').write_text(json.dumps(validation,indent=2,ensure_ascii=False),encoding='utf-8')
    if args.apply:
        from feed_land_preparation import run,apply_candidate
        audit=b/'_codex_feed_land_completion_20261021/prepared'
        run(verified,audit,'all')
        apply_candidate(verified,audit)
    print(json.dumps({k:v for k,v in validation.items() if not k.endswith('_hashes')},ensure_ascii=True,indent=2))

if __name__=='__main__':main()
