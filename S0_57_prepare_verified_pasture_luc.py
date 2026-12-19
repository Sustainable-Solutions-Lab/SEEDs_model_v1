"""Build a traceable replacement contract from already downloaded source data.

Does not overwrite original Excel inputs or completed contract CSVs. Candidate
values keep their provenance; unknown total intake/utilization/eligibility are
left missing. --validate reports readiness; it never marks data as reviewed.
"""
from pathlib import Path
import argparse
import json
import hashlib
import zipfile
import shutil
import sys
import pandas as pd
import numpy as np
from pasture_luc_accounts import VERSION, normalize_m49
from pasture_feed_contract import SCHEMAS, load_bundle


def save_new(df,path):
    if not path.exists():df.to_csv(path,index=False,encoding='utf-8-sig')


def prepare(root,output,dict_path,stock_path,feed_path):
    root=Path(root);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cross=pd.read_csv(root/'processed/country_crosswalk.csv',dtype={'M49_Country_Code':str})
    cross.M49_Country_Code=cross.M49_Country_Code.map(normalize_m49)
    countries=set(cross.M49_Country_Code)
    em=pd.read_excel(dict_path,sheet_name='Emis_item')
    species=em[['Item_Emis','Item_Feed_Map']].dropna().drop_duplicates()
    if species.duplicated('Item_Feed_Map').any():raise ValueError('Ambiguous feed-species dictionary')
    to_item=species.set_index('Item_Feed_Map').Item_Emis.to_dict()
    stocks=pd.read_csv(stock_path,dtype={'M49_Country_Code':str},low_memory=False)
    stocks['M49_Country_Code']=stocks.M49_Country_Code.map(normalize_m49)
    positive=stocks[stocks.M49_Country_Code.isin(countries)&stocks.Item.isin(species.Item_Emis)&
                    stocks.Element.astype(str).str.contains('Stock',case=False)&pd.to_numeric(stocks.Y2020,errors='coerce').gt(0)]
    pairs=positive[['M49_Country_Code','Item']].drop_duplicates().rename(columns={'Item':'livestock_commodity'})
    # If a source uses a different inventory label, require a mapping review rather than populate all 3,900 combinations.
    if pairs.empty:raise ValueError('No positive 2020 model livestock stock accounts; review stock mapping')
    pairs['annual_dmi_kg_per_head']=np.nan
    pairs['stock_basis']='annual_mean_inventory';pairs['reference_year']=2020
    pairs['source_id']='';pairs['herd_account_id']=pairs.livestock_commodity
    pairs['activity_type']='';pairs['review_note']='Verify disjoint herd and product allocation; intake is not inferred from FBS'
    save_new(pairs,output/'intake.csv')
    # Preserve all four original source categories; do not collapse stover into grain.
    src=pd.read_csv(root/'processed/feed_source_shares_four_categories.csv',dtype={'M49_Country_Code':str})
    src.M49_Country_Code=src.M49_Country_Code.map(normalize_m49)
    src['livestock_commodity']=src.Species.map(to_item)
    src=src.merge(pairs[['M49_Country_Code','livestock_commodity']],on=['M49_Country_Code','livestock_commodity'],how='inner',validate='many_to_one')
    source_map={'grain (%)':'commodity_feed','stover (%)':'crop_residue','grass (%)':'unresolved_grass','occasional (%)':'unresolved_other'}
    src['source_kind']=src.source_category.str.lower().map(source_map).fillna('unresolved_other')
    src['source_item']=src.source_kind
    src['dm_share']=src.share_normalized
    src['reference_year']=2013;src['source_id']='Herrero2013_SI_S10_S11_existing_regional_proxy'
    src['reference_note']='Historical regional proxy; verify DMI weighting and separate pasture/cultivated forage/other sources'
    save_new(src[SCHEMAS['feed_sources.csv']+['Species','source_category','share_raw','reference_note']],output/'feed_sources.csv')
    # Dry-matter fractions are reusable; use actual Y2020_org profile if present,
    # rather than relabel the copied Y2019 column as a 2020 observation.
    profile=pd.read_excel(feed_path,sheet_name='kgDM_per_head_crop_shares')
    dm=pd.read_excel(feed_path,sheet_name='dm_conversion_coefficients')
    for d in (profile,dm):d.M49_Country_Code=d.M49_Country_Code.map(normalize_m49)
    value_col='Y2020_org' if 'Y2020_org' in profile else 'Y2020'
    profile['livestock_commodity']=profile.Species.map(to_item)
    profile=profile.merge(pairs[['M49_Country_Code','livestock_commodity']],on=['M49_Country_Code','livestock_commodity'],how='inner')
    profile['dm_share']=pd.to_numeric(profile[value_col],errors='coerce')
    profile=profile.merge(dm[['M49_Country_Code','Crop','Y2020']].rename(columns={'Y2020':'dm_fraction'}),on=['M49_Country_Code','Crop'],validate='many_to_one')
    # Dict production-map names, not string heuristics.
    c=em[['Item_Emis','Item_Production_Map']].dropna().drop_duplicates()
    crop_map={name:name for name in set(em.Item_Emis.dropna())}
    for row in c.itertuples(index=False):
        for name in str(row.Item_Production_Map).split(';'):
            crop_map[name.strip()]=row.Item_Emis
    profile['feed_commodity']=profile.Crop.map(crop_map)
    profile['reference_year']=2020 if value_col=='Y2020_org' else 2019
    profile['source_id']='existing_FBS_allocation_'+value_col+';GLEAM_DM_fraction'
    profile['reference_note']='Modeled ingredient profile, not observed livestock-specific ration; verify mapping and normalization'
    profile['profile_source_column']=value_col
    save_new(profile[SCHEMAS['commodity_feed.csv']+['Crop','profile_source_column','reference_note']],output/'commodity_feed.csv')
    # Revised FAOSTAT definition is permanent meadow/pasture (6655), not 6800.
    land=pd.read_csv(root/'processed/Land_cover_FAO_candidate.csv',dtype={'M49_Country_Code':str})
    land.M49_Country_Code=land.M49_Country_Code.map(normalize_m49)
    land=land[land['Item Code'].isin([6620,6655,6646])].copy()
    land['class']=land['Item Code'].map({6620:'cropland_ha',6655:'grassland_ha',6646:'forest_ha'})
    land['ha']=pd.to_numeric(land.Y2020,errors='coerce')*1000.
    if land.duplicated(['M49_Country_Code','class']).any():raise ValueError('Duplicate FAO reference stock')
    wide=land.pivot(index='M49_Country_Code',columns='class',values='ha').reindex(sorted(countries)).reset_index()
    # FAOSTAT accounting identities recover missing zero classes without treating blanks as zero.
    with zipfile.ZipFile(root/'raw/fao/Inputs_LandUse_E_All_Data_(Normalized).zip') as archive:
        source=pd.read_csv(archive.open(next(n for n in archive.namelist() if '(Normalized).csv' in n)),dtype={'Area Code (M49)':str})
    source=source[source.Year.eq(2020)&source['Element Code'].eq(5110)&source['Item Code'].isin([6601,6610,6620,6670])].copy()
    source['M49_Country_Code']=source['Area Code (M49)'].map(normalize_m49)
    source=source[source.M49_Country_Code.isin(countries)]
    if not source.Unit.eq('1000 ha').all():raise ValueError('Unexpected reference area units')
    stock=source.pivot(index='M49_Country_Code',columns='Item Code',values='Value')*1000.
    recovery=[]
    for index,row in wide.iterrows():
        c=row.M49_Country_Code
        if c not in stock.index:continue
        if pd.isna(row.grassland_ha) and pd.notna(stock.loc[c].get(6610)) and pd.notna(row.cropland_ha):
            val=float(stock.loc[c,6610])-float(row.cropland_ha)
            if val < -1e-6:raise ValueError('Agricultural area smaller than cropland')
            wide.at[index,'grassland_ha']=max(0.,val)
            recovery.append(dict(M49_Country_Code=c,land_class='G',area_ha=max(0.,val),identity='FAOSTAT_6610_minus_6620',residual_before_clamping_ha=val))
        if pd.isna(row.forest_ha) and all(pd.notna(stock.loc[c].get(k)) for k in [6601,6610,6670]):
            val=float(stock.loc[c,6601])-float(stock.loc[c,6610])-float(stock.loc[c,6670])
            if abs(val)<=1e-6:
                wide.at[index,'forest_ha']=0.
                recovery.append(dict(M49_Country_Code=c,land_class='F',area_ha=0.,identity='FAOSTAT_6601_minus_6610_minus_6670_exhausts_land',residual_before_clamping_ha=val))
    pd.DataFrame(recovery).to_csv(output/'land_reference_recovery.csv',index=False)
    wide['year']=2020;wide['grassland_definition']='permanent_meadows_and_pastures';wide['source_id']='FAOSTAT_LandUse_5110_6620_6655_6646'
    save_new(wide[SCHEMAS['land.csv']],output/'land.csv')
    agb=pd.read_csv(root/'processed/pasture_model_coverage.csv',dtype={'M49_Country_Code':str})
    agb.M49_Country_Code=agb.M49_Country_Code.map(normalize_m49)
    agb['yield_value_kg_DM_ha']=agb.gross_AGB_kg_DM_ha;agb['yield_basis']='gross_agb';agb['utilization_fraction']=np.nan
    agb['reference_year']=2020;agb['source_id']='Hayek2024_2001_2020_AGB_on_2020_pasture_extent'
    agb['reference_note']='Gross productivity, not consumed forage; no arbitrary multipliers or country mean filling'
    save_new(agb[SCHEMAS['pasture_yield.csv']+['status','reference_note']],output/'pasture_yield.csv')
    aff=pd.DataFrame([dict(M49_Country_Code=c,source_class=k,eligible_area_ha=np.nan,scenario='All',source_id='',exclusions='')
                      for c in sorted(countries) for k in ('C','G')])
    reference_land=pd.read_csv(output/'land.csv',dtype={'M49_Country_Code':str}).set_index('M49_Country_Code')
    for index,row in aff.iterrows():
        col='cropland_ha' if row.source_class=='C' else 'grassland_ha'
        if reference_land.loc[row.M49_Country_Code,col]==0:
            aff.at[index,'eligible_area_ha']=0.
            aff.at[index,'source_id']='FAOSTAT_2020_zero_reference_source_area'
            aff.at[index,'exclusions']='No baseline source-class land is available for conversion'
    save_new(aff,output/'afforestation.csv')
    save_new(pd.DataFrame(columns=SCHEMAS['nonmarket_supply.csv']),output/'nonmarket_supply.csv')
    manifest={'schema_version':VERSION,'reference_year':2020,'status':'candidate_incomplete',
              'source_root':str(root),'required_country_codes':sorted(countries),
              'notes':'Original Excel files unchanged; candidate sources need review. Fill gaps, run validation, then mark status reviewed.',
              'source_sha256':{str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [dict_path,stock_path,feed_path]}}
    if not (output/'manifest.json').exists():(output/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    return readiness(output)


def readiness(directory):
    root=Path(directory)
    manifest_path=root/'manifest.json'
    if manifest_path.exists():
        meta=json.loads(manifest_path.read_text(encoding='utf-8-sig'))
        if meta.get('dmi_preparation'):
            # Prepared product DM is authoritative, including positive output
            # without stock. The old per-head-only scanner loses those accounts.
            # Validation itself does not overwrite the candidate input bundle.
            from feed_land_preparation import run
            audit=Path(__file__).resolve().parent/'_codex_feed_land_completion_20261021/validation'
            result=run(root,audit,'all')
            result['diagnostic_directory']=str(audit)
            print(json.dumps(result,indent=2));return result
    gaps=[]
    def add(file,row,field,reason):
        gaps.append(dict(file=file,M49_Country_Code=row.get('M49_Country_Code',''),livestock_commodity=row.get('livestock_commodity',''),
                         source_class=row.get('source_class',''),field=field,reason=reason))
    for name,required in SCHEMAS.items():
        p=root/name
        if not p.exists():add(name,{},'file','missing');continue
        d=pd.read_csv(p,dtype={'M49_Country_Code':str})
        for field in set(required)-set(d):add(name,{},field,'missing_column')
        if name=='intake.csv':
            for r in d.to_dict('records'):
                for f in ['annual_dmi_kg_per_head','source_id','activity_type']:
                    if pd.isna(r.get(f)) or str(r.get(f,'')).strip()=='':add(name,r,f,'verified_total_intake_and_herd_allocation_required')
        elif name=='feed_sources.csv':
            for r in d.to_dict('records'):
                if str(r.get('source_kind','')).startswith('unresolved') and float(r.get('dm_share',0))>0:
                    add(name,r,'source_kind','separate_permanent_pasture_cultivated_forage_and_other_feed')
        elif name=='land.csv':
            for r in d.to_dict('records'):
                for f in ['cropland_ha','grassland_ha','forest_ha']:
                    if pd.isna(r[f]):add(name,r,f,'missing_2020_reference_land_no_blank_as_zero')
        elif name=='pasture_yield.csv':
            for r in d.to_dict('records'):
                if pd.isna(r['yield_value_kg_DM_ha']) or r['yield_value_kg_DM_ha']<=0:add(name,r,'yield_value_kg_DM_ha','needed_if_positive_pasture_feed')
                if r['yield_basis']=='gross_agb' and pd.isna(r['utilization_fraction']):add(name,r,'utilization_fraction','effective_intake_yield_or_documented_utilization_needed_if_grazing')
        elif name=='afforestation.csv':
            for r in d.to_dict('records'):
                if pd.isna(r['eligible_area_ha']):add(name,r,'eligible_area_ha','source_specific_eligibility_required_for_afforestation_scenarios')
        elif name=='commodity_feed.csv':
            for r in d.to_dict('records'):
                for f in ['feed_commodity','dm_share','dm_fraction']:
                    if pd.isna(r[f]):add(name,r,f,'resolve_existing_source_mapping_or_value')
        elif name=='nonmarket_supply.csv' and d.empty:
            add(name,{},'source_pool','needed_for_positive_residue_coproduct_or_dedicated_forage_demand')
    report=pd.DataFrame(gaps,columns=['file','M49_Country_Code','livestock_commodity','source_class','field','reason'])
    report.to_csv(root/'required_data_gaps.csv',index=False,encoding='utf-8-sig')
    result={'gap_rows':len(report),'by_file':report.groupby('file').size().to_dict(),'schema_validation':'not_run'}
    try:
        load_bundle(root,require_ready=False);result['schema_validation']='passed'
    except (ValueError,KeyError,TypeError) as exc:result['schema_validation']=str(exc)
    (root/'readiness.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));return result


def import_intake(source, directory, dict_path):
    """Merge sourced intake into the candidate contract; never infer missing DMI.

    Partial country coverage is allowed. Existing sourced values may not be
    silently replaced. Completion of the remaining tables is still required.
    """
    manifest_path=Path(directory)/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding='utf-8-sig')).get('dmi_preparation'):
        raise ValueError('Prepared DMI uses a frozen product/stock/source ledger. Update it through S0_61; '
                         'a standalone per-head import would invalidate its account identity.')
    sys.path.insert(0,str(Path(__file__).resolve().parent/'pasture_feed_preprocessing'))
    from prepare_verified_intake import convert
    source=Path(source);root=Path(directory)
    raw=pd.read_csv(source,dtype={'M49_Country_Code':str})
    ledger,_=convert(raw)
    for field in ['herd_account_id','activity_type']:
        if field not in ledger or ledger[field].isna().any() or ledger[field].astype(str).str.strip().eq('').any():
            raise ValueError('Verified intake import requires '+field)
    if not ledger.activity_type.isin(['product','background']).all():raise ValueError('Unknown herd activity_type')
    em=pd.read_excel(dict_path,sheet_name='Emis_item')
    mapping=em[['Item_Feed_Map','Item_Emis']].dropna().drop_duplicates()
    if mapping.duplicated('Item_Feed_Map').any():raise ValueError('Ambiguous livestock mapping')
    if 'livestock_commodity' not in ledger:
        ledger['livestock_commodity']=ledger.Species.map(mapping.set_index('Item_Feed_Map').Item_Emis)
    if not ledger.livestock_commodity.isin(em.Item_Emis.dropna()).all():raise ValueError('Unmapped livestock commodity')
    ledger.M49_Country_Code=ledger.M49_Country_Code.map(normalize_m49)
    keys=['M49_Country_Code','livestock_commodity']
    if ledger.duplicated(keys).any():raise ValueError('Select one documented reference intake per country/activity before import')
    if ledger.source_year.ne(2020).any():
        if 'reference_note' not in ledger or ledger.loc[ledger.source_year.ne(2020),'reference_note'].fillna('').str.strip().eq('').any():
            raise ValueError('Non-2020 intake requires a reference_note describing its use for the reference year')
    target=root/'intake.csv';current=pd.read_csv(target,dtype={'M49_Country_Code':str})
    current.M49_Country_Code=current.M49_Country_Code.map(normalize_m49)
    for field in ['stock_basis','source_id','herd_account_id','activity_type','reference_note','review_note']:
        current[field]=current[field].astype('object') if field in current else pd.Series('',index=current.index,dtype='object')
    current=current.set_index(keys)
    fields={'annual_dmi_kg_per_head':'annual_kg_DM_per_head','stock_basis':'cohort_stock_basis',
            'reference_year':'source_year','source_id':'source_id','herd_account_id':'herd_account_id','activity_type':'activity_type'}
    for row in ledger.to_dict('records'):
        key=tuple(row[k] for k in keys)
        if key not in current.index:raise ValueError('Intake activity outside positive reference inventory: '+str(key))
        old=current.loc[key,'annual_dmi_kg_per_head']
        if pd.notna(old):
            if any(str(current.loc[key,k])!=str(row[v]) for k,v in fields.items() if k!='annual_dmi_kg_per_head') or not np.isclose(float(old),float(row['annual_kg_DM_per_head']),rtol=1e-10,atol=1e-8):
                raise ValueError('Conflicting sourced intake already exists; review the candidate table explicitly: '+str(key))
        for field,origin in fields.items():current.loc[key,field]=row[origin]
        current.loc[key,'reference_note']=row.get('reference_note','Reported 2020 reference intake')
        current.loc[key,'review_note']='Imported from verified source; herd/source classification still subject to bundle review'
    digest=hashlib.sha256(source.read_bytes()).hexdigest();history=root/'intake_import_history';history.mkdir(exist_ok=True)
    oldhash=hashlib.sha256(target.read_bytes()).hexdigest()
    backup=history/('intake_before_'+oldhash[:12]+'.csv')
    if not backup.exists():shutil.copy2(target,backup)
    temp=target.with_suffix('.tmp');current.reset_index().to_csv(temp,index=False,encoding='utf-8-sig');temp.replace(target)
    ledger.to_csv(history/('source_ledger_'+digest[:12]+'.csv'),index=False,encoding='utf-8-sig')
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    manifest['status']='candidate_incomplete';manifest.setdefault('intake_imports',[]).append({'source':str(source),'sha256':digest,'rows':len(ledger)})
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    return len(ledger)


if __name__=='__main__':
    from S2_0_load_data import DataPaths
    paths=DataPaths();base=Path(paths.feed_need_xlsx).parent
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=base/'candidates_20261019')
    parser.add_argument('--output',type=Path,default=base/'verified_20261020')
    parser.add_argument('--validate',action='store_true')
    parser.add_argument('--intake-source',type=Path,help='Import sourced annual/daily/energy-based DMI into existing candidate tables')
    args=parser.parse_args()
    if args.intake_source:
        import_intake(args.intake_source,args.output,paths.dict_v3_path)
        readiness(args.output)
    elif args.validate:
        status=readiness(args.output)
        if status['schema_validation']!='passed':raise SystemExit(2)
    else:prepare(args.root,args.output,paths.dict_v3_path,paths.manure_stock_with_ratio_csv,paths.feed_need_xlsx)
