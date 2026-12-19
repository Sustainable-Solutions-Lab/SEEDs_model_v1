"""Prepare source-resolved feed tables from raw_update_20261020.

Outputs are supplemental CSV/JSON, not an implicit replacement of the reviewed
main-model contract. No invented per-head DMI, diet closure, processing shares,
or year conversion. Re-running preserves templates edited by the user.
"""
from pathlib import Path
import argparse, hashlib, json, zipfile, io, sys, re, datetime, shutil, contextlib
import numpy as np
import pandas as pd

VERSION='feed_reference_preparation_20261020_v1'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def m49(x):
    if pd.isna(x):return None
    try:return "'"+str(int(float(str(x).strip().lstrip("'")))).zfill(3)
    except (ValueError,TypeError):return None

def numeric(d,cols,nonnegative=False):
    for c in cols:
        d[c]=pd.to_numeric(d[c],errors='raise')
        if not np.isfinite(d[c]).all() or (nonnegative and d[c].lt(0).any()):
            raise ValueError(f'Invalid numeric column {c}')

def unique(d,keys,label):
    if d.duplicated(keys).any():raise ValueError(f'Duplicate {label}: {keys}')

class Pipeline:
    def __init__(self,raw,out,code):
        self.raw,self.out,self.code=raw,out,code
        self.dest=out/'supplemental';self.dest.mkdir(parents=True,exist_ok=True)
        self.inputs={};self.outputs={};self.checks={}
        reg=pd.read_excel(self.source('S25_SEEDS_Reference/dict_v3_snapshot.xlsx'),sheet_name='region')
        reg['M49_Country_Code']=reg.M49_Country_Code.map(m49)
        countries=set(pd.read_csv(out/'land.csv').M49_Country_Code.map(m49))
        self.region=reg[reg.M49_Country_Code.isin(countries)].copy()
        unique(self.region,['M49_Country_Code'],'model countries')
        unique(self.region,['ISO3 Code'],'ISO3 map')
        self.iso=self.region.set_index('ISO3 Code').M49_Country_Code.to_dict()
        self.countries=countries

    def source(self,name):
        p=self.raw/name
        if not p.exists():raise FileNotFoundError(p)
        if name not in self.inputs:self.inputs[name]={'sha256':sha(p),'size_bytes':p.stat().st_size}
        return p

    def write(self,d,name,meaning,status='source_resolved_requires_model_mapping',template=False):
        path=self.dest/name;path.parent.mkdir(parents=True,exist_ok=True)
        if not (template and path.exists()):
            tmp=path.with_suffix(path.suffix+'.tmp')
            d.to_csv(tmp,index=False,encoding='utf-8-sig');tmp.replace(path)
        actual=pd.read_csv(path,nrows=0)
        self.outputs[name]={'rows':len(d) if not template or not path.exists() else sum(1 for _ in path.open(encoding='utf-8-sig'))-1,'columns':list(actual.columns),'description':meaning,'status':status,'sha256':sha(path)}
        return d

    def references(self):
        self.write(self.region[['M49_Country_Code','ISO3 Code','ISO2 Code','Area Code','Region_maskID','Region_label_new']], 'country_crosswalk.csv','Current 190-country reference; original mask identifiers retained','validated_keys')
        from item_dictionary import ItemDictionary
        d=ItemDictionary(pd.read_excel(self.raw/'S25_SEEDS_Reference/dict_v3_snapshot.xlsx',sheet_name='Emis_item'))
        self.write(d.rows,'effective_commodity_dictionary.csv','Current effective dictionary, including Other oilcrops and rape/mustard scope','model_definition_snapshot')
        for name in ['item_dictionary.py','oilcrop_accounts.py']:
            self.inputs['PROJECT_CODE/'+name]={'sha256':sha(self.code/name)}
        self.aliases={domain:d.aliases(domain) for domain in ['production','demand','feed_species']}
        inv=pd.read_csv(self.source('S25_SEEDS_Reference/Environment_LivestockManure_with_ratio.csv'),dtype={'M49_Country_Code':str},low_memory=False)
        inv['M49_Country_Code']=inv.M49_Country_Code.map(m49)
        inc=pd.read_csv(self.out/'intake.csv')
        inv=inv[inv.M49_Country_Code.isin(self.countries)&inv.Item.isin(inc.livestock_commodity.unique())&inv.Element.astype(str).str.contains('Stock',case=False)].copy()
        self.write(inv[[c for c in ['M49_Country_Code','Area','Item','Element','Unit','Y2015','Y2020'] if c in inv]],'livestock_inventory_2015_2020.csv','Existing model inventory; point-in-time versus annual-mean basis requires verification','denominator_reference_only')

    def gleam(self):
        folder='S01_GLEAM/country_2015/'
        d=pd.read_csv(self.source(folder+'intakes.csv'),comment='#')
        unique(d,['ISO3','Animal','LPS','feed_category'],'GLEAM intake')
        if not d.Unit.eq('kg DM/year').all():raise ValueError('Unexpected GLEAM intake unit')
        numeric(d,['DM.intake'],True)
        d.insert(0,'source_row',np.arange(len(d))+8)
        d['M49_Country_Code']=d.ISO3.map(self.iso)
        d['source_year']=2015;d['source_id']='S01_GLEAM3_country_2015'
        d=d.rename(columns={'DM.intake':'annual_total_intake_kg_DM'})
        group=['ISO3','Animal','LPS']
        d['system_total_kg_DM']=d.groupby(group).annual_total_intake_kg_DM.transform('sum')
        d['dm_share']=d.annual_total_intake_kg_DM/d.system_total_kg_DM.where(d.system_total_kg_DM.gt(0))
        d['quantity_basis']='country_animal_production_system_total_not_per_head'
        mapping={'Grains':('commodity_feed','ingredient_split_required'),'Oil seed cakes':('coproduct','oilseed_and_processing_route_required'),'By-products':('coproduct','ingredient_and_bioenergy_credit_boundary_required'),'Crop residues':('crop_residue','parent_crop_and_feed_bedding_split_required'),'Fodder crop':('cultivated_forage','crop_type_and_yield_required'),'Grass and leaves':('unresolved_grass_and_browse','split_permanent_pasture_cultivated_grass_and_browse'),'Other edible':('unresolved_edible','ingredient_split_required'),'Other non-edible':('unresolved_other','system_dependent_composition_not_zero_land_by_default')}
        if set(d.feed_category)-set(mapping):raise ValueError('New unmapped GLEAM category')
        d['candidate_source_kind']=d.feed_category.map(lambda k:mapping[k][0])
        d['mapping_requirement']=d.feed_category.map(lambda k:mapping[k][1])
        self.write(d,'gleam3_intake_2015.csv','Annual national-system total DM and source-category shares; zero system shares remain missing','validated_source_totals')
        sums=d.groupby(group,dropna=False).agg(total_dm_kg=('annual_total_intake_kg_DM','sum'),share_sum=('dm_share',lambda x:x.sum(min_count=1)),M49_Country_Code=('M49_Country_Code','first')).reset_index()
        positive=sums.total_dm_kg.gt(0)
        if not np.allclose(sums.loc[positive,'share_sum'],1,rtol=0,atol=1e-12):raise ValueError('GLEAM shares fail closure')
        self.write(sums,'gleam3_system_totals_2015.csv','One row per country/animal/production system; no meat/milk duplication','validated_source_totals')
        self.write(d[d.M49_Country_Code.isna()][['ISO3','COUNTRY']].drop_duplicates(),'gleam3_unmapped_geographies.csv','Source geographies outside the model dictionary are retained','explicit_unmatched')
        p=pd.read_csv(self.source(folder+'production.csv'),comment='#')
        unique(p,['ISO3','Animal','LPS','Item','Element'],'GLEAM production')
        numeric(p,['Total'],True)
        if not p.Unit.eq('kg/year').all():raise ValueError('Unexpected GLEAM production unit')
        p.insert(0,'source_row',np.arange(len(p))+8)
        p['M49_Country_Code']=p.ISO3.map(self.iso);p['source_year']=2015;p['source_id']='S01_GLEAM3_country_2015'
        p['product_basis_selected']=((p.Item=='Meat')&(p.Element=='CarcassWeight'))|((p.Item.isin(['Milk','Eggs']))&(p.Element=='Weight'))
        self.write(p,'gleam3_production_2015.csv','Original carcass/live-weight rows retained; product_basis_selected prevents double-counting','validated_source_values')
        q=p[p.product_basis_selected].copy()
        q=q.merge(sums[group+['total_dm_kg']],on=group,how='outer',validate='many_to_one')
        q['allocation_fraction']=np.nan;q['allocation_method']='';q['allocation_evidence']=''
        q['reference_year_target']=2020;q['target_livestock_commodity']=''
        q['status']='requires_disjoint_product_allocation_and_2015_to_2020_bridge'
        self.write(q,'templates/gleam3_product_allocation.csv','Editable product allocation template; blanks are not zero and no weights are guessed','needs_allocation',True)
        self.write(pd.DataFrame([{'source_category':k,'candidate_source_kind':v[0],'mapping_requirement':v[1]} for k,v in mapping.items()]),'gleam3_category_crosswalk.csv','Five model feed sources plus explicitly unresolved categories','partially_resolved')
        self.write(pd.read_excel(self.source(folder+'feed_items_categories.xlsx')),'gleam3_ingredient_category_definitions.csv','Original feed category definitions; backyard classification differs from other systems')
        self.write(pd.read_csv(self.source(folder+'ruminants_feed_codes.csv'),comment='#',sep=';'),'gleam3_ruminant_feed_definitions.csv','Definitions preserve natural/cultivated grass and browse distinctions')
        self.checks['gleam']={'rows':len(d),'source_countries':int(d.ISO3.nunique()),'model_countries':int(d.M49_Country_Code.nunique()),'global_total_DM_Mt':float(d.annual_total_intake_kg_DM.sum()/1e9),'positive_systems':int(positive.sum()),'max_share_residual':float(abs(sums.loc[positive,'share_sum']-1).max()),'per_head_values_generated':0}

    def faostat(self):
        coverage=[]
        for label,zipname in [('SCL','SCL_All_Data_Normalized.zip'),('FBS','FBS_All_Data_Normalized.zip')]:
            archive=self.source('S10_FAOSTAT/'+zipname)
            records=[]
            with zipfile.ZipFile(archive) as z, contextlib.ExitStack() as stack:
                element_file=next(n for n in z.namelist() if n.endswith('_Elements.csv'))
                self.write(pd.read_csv(z.open(element_file)),f'faostat_{label.lower()}_element_dictionary.csv','Original domain-specific element codes; SCL and FBS codes differ','source_dictionary')
                member=next(n for n in z.namelist() if '(Normalized).csv' in n)
                unpacked=self.raw/'S10_FAOSTAT/SUA_Crops_Livestock_E_All_Data_(Normalized)/SUA_Crops_Livestock_E_All_Data_(Normalized).csv'
                if label=='SCL' and unpacked.exists():
                    self.source(str(unpacked.relative_to(self.raw)))
                    stream=stack.enter_context(unpacked.open('rb'))
                    member=str(unpacked.relative_to(self.raw))
                else:stream=stack.enter_context(z.open(member))
                if stream is not None:
                    offset=2
                    for chunk in pd.read_csv(stream,chunksize=60000,encoding='utf-8-sig',dtype={'Area Code (M49)':str},low_memory=False):
                        selected=chunk[chunk.Year.isin([2015,2020])&chunk.Unit.isin(['t','1000 t','kg'])].copy()
                        selected['source_row']=selected.index+2
                        selected['M49_Country_Code']=selected['Area Code (M49)'].map(m49)
                        selected=selected[selected.M49_Country_Code.isin(self.countries)]
                        records.append(selected)
                        offset+=len(chunk)
            d=pd.concat(records,ignore_index=True)
            unique(d,['M49_Country_Code','Item Code','Element Code','Year'],'FAOSTAT '+label)
            d['value_t']=pd.to_numeric(d.Value,errors='coerce')*d.Unit.map({'t':1.0,'1000 t':1000.0,'kg':0.001})
            d['mass_unit_supported']=d.Unit.isin(['t','1000 t','kg'])
            d['source_id']='S10_FAOSTAT_'+label;d['source_member']=member
            self.write(d,f'faostat_{label.lower()}_utilization_2015_2020.csv','National production, use, trade and stock ledger; source flags retained; SCL/FBS are not additive','validated_keys_and_units')
            feed=d[d.Element.astype(str).str.casefold().eq('feed')].copy()
            expected_feed_code={'SCL':5520,'FBS':5521}[label]
            if feed.empty or set(feed['Element Code'])!={expected_feed_code}:
                raise ValueError(f'{label}: missing feed records or unexpected domain-specific element codes')
            if not feed.mass_unit_supported.all():raise ValueError('Unexpected Feed unit')
            self.write(feed,f'faostat_{label.lower()}_feed_2015_2020.csv','National feed use, not livestock-specific diets or supply caps','validated_keys_and_units')
            for year in [2015,2020]:
                used=feed[feed.Year==year]
                for c in sorted(self.countries):coverage.append(dict(dataset=label,year=year,M49_Country_Code=c,feed_rows=int(used.M49_Country_Code.eq(c).sum()),status='covered' if c in set(used.M49_Country_Code) else 'absent_not_zero'))
            if label=='SCL':
                items=feed[['Item Code','Item']].drop_duplicates().copy()
                derivative=items.Item.str.contains(r'cake|meal|bran|gluten|molasses|pulp|distill|brewer',case=False,regex=True)
                items['candidate_source_kind']=np.where(derivative,'coproduct','requires_commodity_mapping')
                items['mapped_model_commodity']=items.Item.map(lambda x:';'.join(self.aliases['production'].get(re.sub(r'\s+',' ',str(x).strip()).casefold(),())))
                items['mapping_status']=np.where(items.mapped_model_commodity.ne('')&~derivative,'exact_production_alias_candidate','review_required')
                self.write(items,'templates/faostat_feed_item_crosswalk.csv','Exact aliases are candidates only; raw/processed physical basis must match','needs_mapping',True)
            self.checks[label]={'rows':len(d),'feed_2020_rows':int((feed.Year==2020).sum()),'feed_2020_countries':int(feed.loc[feed.Year==2020,'M49_Country_Code'].nunique()),'feed_2020_items':int(feed.loc[feed.Year==2020,'Item Code'].nunique())}
            del d,feed,records
        self.write(pd.DataFrame(coverage),'faostat_feed_country_coverage.csv','Missing national records remain missing','validated_coverage')
        p=self.source('S10_FAOSTAT/land_use/Inputs_LandUse_E_All_Data_(Normalized).zip')
        with zipfile.ZipFile(p) as z:
            d=pd.read_csv(z.open(next(n for n in z.namelist() if '(Normalized).csv' in n)),dtype={'Area Code (M49)':str})
        d=d[d.Year.isin([2015,2020])&d['Element Code'].eq(5110)&d['Item Code'].isin([6601,6610,6620,6633,6655,6646,6670])].copy()
        d['M49_Country_Code']=d['Area Code (M49)'].map(m49);d=d[d.M49_Country_Code.isin(self.countries)]
        if not d.Unit.eq('1000 ha').all():raise ValueError('Unexpected FAO land unit')
        d['area_ha']=d.Value*1000.;d['source_id']='S10_FAOSTAT_LandUse'
        self.write(d,'faostat_land_reference_2015_2020.csv','Permanent pasture and temporary meadows retained separately; existing land contract is unchanged','validated_source_units')

    def parameters(self):
        d=pd.read_excel(self.source('S14_Govoni/Supplementary_DATASET.xlsx'),sheet_name='Data')
        d.insert(0,'source_excel_row',np.arange(len(d))+2)
        d=d.rename(columns={'Dry_matter':'dm_fraction','Mass_fraction (world average)':'processing_mass_fraction'})
        numeric(d,['dm_fraction','processing_mass_fraction'],True)
        if (~d.dm_fraction.between(0,1,inclusive='right')).any():raise ValueError('Govoni DM is not a valid fraction')
        d['source_id']='S14_Govoni_Data';d['availability_status']='needs_processing_throughput_route_and_other_uses'
        self.write(d,'govoni_feed_material_parameters.csv','140 source materials; fractions are not divided by 100; alternative forms not summed','validated_source_units')
        self.checks['govoni']={'rows':len(d),'DM_min':float(d.dm_fraction.min()),'DM_max':float(d.dm_fraction.max())}
        d=pd.read_excel(self.source('S12_ILRI_IMPACT/05_Nutrient_composition.xlsx'),sheet_name='Filtered')
        d.insert(0,'source_excel_row',np.arange(len(d))+2)
        d['dm_fraction']=pd.to_numeric(d['Dry matter % as fed'],errors='coerce')/100.
        d['duplicate_feed_code']=d['IMPACT expanded naming'].duplicated(keep=False)
        d['source_id']='S12_ILRI_Filtered'
        d['status']=np.where(d.duplicate_feed_code,'feed_form_mapping_required','source_parameter')
        self.write(d,'ilri_feed_nutrient_parameters.csv','Rebuilt from original source; not a second additive input to prior ILRI parameters','parameter_library')

    def sandstrom(self):
        selected=['livestock_feed_use2.csv','Livestock_FCR_2.csv','feed_nutritional_tables_avg.csv','RPR_updated_long.csv','Aquafeed_wide.csv','New_FCR.csv','PercFeed.csv','GLEAM_production_systems.csv','livestock_byproducts.csv','Processing.csv','DressingPerc.csv','Cao_et_al_table_S2.csv']
        with zipfile.ZipFile(self.source('S03_Sandstrom/Data.zip')) as z:
            tables={n:pd.read_csv(z.open('Data/'+n),encoding='cp1252') for n in selected}
        for n,d in tables.items():
            d.insert(0,'source_row',np.arange(len(d))+2);d['source_id']='S03_Sandstrom';d['source_member']='Data/'+n
            self.write(d,'sandstrom/'+n,'Original parameter table with exact source-row provenance; no author-script calculations','reference_parameter')
        d=tables['livestock_feed_use2.csv'];regions=['NAm','RUS','WE','EE','NENA','ESEA','OCE','SA','LAC','SSA']
        keys=['animal_species','Commodity','Production system']
        long=d.melt(id_vars=['source_row',*keys,'feed_group','feed_material'],value_vars=regions,var_name='region',value_name='source_percent')
        long['dm_share_raw']=long.source_percent/100.
        long['duplicate_material_key']=long.duplicated(keys+['region','feed_material'],keep=False)
        self.write(long,'sandstrom/feed_profiles_long.csv','No automatic renormalization; duplicate materials explicitly flagged','contains_source_issues')
        closure=long.groupby(keys+['region']).agg(sum_percent=('source_percent','sum'),duplicate_material=('duplicate_material_key','any')).reset_index()
        closure['closure_residual_pp']=closure.sum_percent-100
        closure['status']=np.select([closure.sum_percent.eq(0),closure.duplicate_material,closure.closure_residual_pp.abs().gt(2)],['zero_system_requires_presence_check','duplicate_material_requires_source_review','incomplete_or_overfull_recipe'],default='near_closed_requires_geographic_mapping')
        self.write(closure,'sandstrom/feed_profile_closure.csv','2 percentage points is a diagnostic flag, not acceptance or normalization tolerance','diagnostic')
        self.checks['sandstrom']={'positive_groups':int(closure.sum_percent.gt(0).sum()),'positive_groups_outside_2pp':int((closure.sum_percent.gt(0)&closure.closure_residual_pp.abs().gt(2)).sum()),'duplicated_material_rows':int(long.duplicate_material_key.sum())}

    def karlsson(self):
        path=self.source('S04_Karlsson/Supplementary_Data.xlsx')
        d=pd.read_excel(path,sheet_name='9. Raw data');d['source_excel_row']=np.arange(len(d))+2
        dm=d[d.Element.eq('FeedPar')&d.Unit.eq('DM, kg')][['Feed','value','source_excel_row']].copy()
        unique(dm,['Feed'],'Karlsson DM material')
        dm=dm.rename(columns={'value':'dm_percent','source_excel_row':'dm_source_excel_row'});dm['dm_fraction']=dm.dm_percent/100
        dm['parameter_status']=np.where(dm.dm_fraction.between(0,1,inclusive='right'),'valid_fraction','invalid_or_zero_not_used_as_feed_parameter')
        f=d[d.Scenario.eq('BL')&d.Element.eq('Feeduse')&d.Unit.eq('Weight (ton)')&d.Flow.isin(['EU_dom','EU_imp','RoW_imp'])].copy()
        f=f.merge(dm,on='Feed',how='left',validate='many_to_one')
        if f.dm_fraction.isna().any():raise ValueError('Missing Karlsson DM material mapping')
        f['author_reproduced_feed_t_DM']=f.value*f.dm_fraction
        f['invalid_positive_feed_DM']=~f.dm_fraction.between(0,1,inclusive='right')&f.value.gt(0)
        f['feed_t_DM']=f.author_reproduced_feed_t_DM.mask(f.invalid_positive_feed_DM)
        f['source_period']='2014-2016';f['source_id']='S04_Karlsson'
        names=self.region.set_index('Region_label_new').M49_Country_Code.to_dict()
        f['M49_Country_Code']=f.Region.map(names)
        summary=f.groupby(['Region','Animal','Feed'],dropna=False).agg(feed_t_DM=('feed_t_DM',lambda x:x.sum(min_count=1)),invalid_positive_feed_DM=('invalid_positive_feed_DM','any'),M49_Country_Code=('M49_Country_Code','first')).reset_index()
        summary['country_animal_total_t_DM']=summary.groupby(['Region','Animal']).feed_t_DM.transform('sum')
        summary['dm_share']=summary.feed_t_DM/summary.country_animal_total_t_DM.where(summary.country_animal_total_t_DM.gt(0))
        summary['incomplete_profile']=summary.groupby(['Region','Animal']).invalid_positive_feed_DM.transform('any')
        summary.loc[summary.incomplete_profile,'dm_share']=np.nan
        summary['source_period']='2014-2016'
        self.write(f,'karlsson/feed_consumption_flows.csv','Domestic plus imports; source reproduction distinguished from physical DM when author factors are zero','source_values_with_explicit_DM_gaps')
        self.write(summary,'karlsson/feed_profiles.csv','Country-livestock ingredient profiles; 2014-2016 source period','candidate_profile')
        self.write(dm,'karlsson/feed_DM_fractions.csv','DM percent from author parameters divided by 100','validated_units')
        self.write(f[f.invalid_positive_feed_DM],'karlsson/invalid_DM_records.csv','Positive feed quantities with author DM factor zero; not accepted as zero physical DM','source_parameter_correction_required')
        herd=d[d.Scenario.eq('BL')&d.Element.eq('Herd')].copy()
        self.write(herd,'karlsson/herd_reference.csv','Slaughtered heads and standing inventory must not share a denominator','denominator_reference')
        control=pd.read_excel(path,sheet_name='1. Feed use (BL)',header=None).iloc[11,5]
        calculated=float(f.author_reproduced_feed_t_DM.sum()/1e6)
        if not np.isclose(calculated,float(control),rtol=1e-10,atol=1e-9):raise ValueError('Karlsson source DM control mismatch')
        self.checks['karlsson']={'consumption_rows':len(f),'countries':int(f.Region.nunique()),'animals':int(f.Animal.nunique()),'feed_items':int(f.Feed.nunique()),'author_reproduced_DM_Mt':calculated,'author_F12_Mt':float(control),'difference_Mt':calculated-float(control),'invalid_positive_DM_rows':int(f.invalid_positive_feed_DM.sum()),'incomplete_country_animal_profiles':int(summary.loc[summary.incomplete_profile,['Region','Animal']].drop_duplicates().shape[0])}

    def secondary(self):
        p=self.source('S02_JRC_LAFO/ANNEX_2_LAFO_v2.0.xlsx')
        for sheet in ['TF_livestock','Grass_yields']:
            d=pd.read_excel(p,sheet_name=sheet,header=None)
            d.insert(0,'source_excel_row',np.arange(len(d))+1)
            self.write(d,f'lafo/{sheet}_source_rows.csv','Original worksheet rows; no grazing-to-permanent-pasture mapping','reference_only')
        p=self.source('S06_Heinke/livestock_production_and_water_use.xlsx')
        d=pd.read_excel(p,sheet_name='table_S4');d['source_id']='S06_Heinke'
        self.write(d,'heinke/table_S4.csv','Regional comparison; not per-head DMI','reference_only')
        # Preserve codes and quality flags for all relevant years, avoiding invented units.
        p=self.source('S20_Eurostat_Forage/estat_apro_cpsh1_en.csv');parts=[]
        for d in pd.read_csv(p,chunksize=60000):
            take=d[d.TIME_PERIOD.isin([2015,2020])&d.crops.astype(str).str.startswith('G')].copy();parts.append(take)
        d=pd.concat(parts,ignore_index=True)
        aliases={'EL':'GR','UK':'GB'};iso2=self.region.set_index('ISO2 Code').M49_Country_Code.to_dict()
        d['M49_Country_Code']=d.geo.replace(aliases).map(iso2);d['source_id']='S20_Eurostat_apro_cpsh1'
        self.write(d,'eurostat/forage_observations_2015_2020.csv','Forage observations with crop/measure codes and quality flags retained','requires_measure_and_moisture_basis_mapping')
        labels={'G0000':'Plants harvested green','G1000':'Temporary grasses and grazings','G2000':'Leguminous plants harvested green','G2100':'Lucerne','G2900':'Other leguminous plants harvested green','G2910':'Clover and mixtures','G3000':'Green maize','G9100':'Other cereals harvested green','G9900':'Other plants harvested green n.e.c.'}
        measures={'AR_THS_HA':('area_under_cultivation_ha',1000.),'MAR_THS_HA':('main_area_ha',1000.),'HPRD_HUMD_EU_THS_T':('production_at_EU_humidity_t',1000.),'YLD_HUMD_EU_T_HA':('yield_at_EU_humidity_t_ha',1.),'HUMD_EU_PC':('EU_humidity_percent',1.)}
        if set(d.strucpro)-set(measures):raise ValueError('Unexpected Eurostat measure')
        unique(d,['geo','crops','TIME_PERIOD','strucpro'],'Eurostat observation')
        wide=d.pivot(index=['geo','crops','TIME_PERIOD'],columns='strucpro',values='OBS_VALUE').reset_index()
        flags=d.pivot(index=['geo','crops','TIME_PERIOD'],columns='strucpro',values='OBS_FLAG').reset_index()
        for origin,(target,factor) in measures.items():wide[target]=pd.to_numeric(wide.get(origin,np.nan),errors='coerce')*factor
        wide['M49_Country_Code']=wide.geo.replace(aliases).map(iso2);wide['crop_label']=wide.crops.map(labels)
        wide['dm_fraction']=1-wide.EU_humidity_percent/100.
        wide.loc[~wide.dm_fraction.between(0,1,inclusive='right'),'dm_fraction']=np.nan
        wide['harvested_production_t_DM']=wide.production_at_EU_humidity_t*wide.dm_fraction
        wide['harvested_yield_kg_DM_ha']=wide.yield_at_EU_humidity_t_ha*wide.dm_fraction*1000.
        wide['yield_from_production_and_area_t_ha']=wide.production_at_EU_humidity_t/wide.area_under_cultivation_ha.where(wide.area_under_cultivation_ha.gt(0))
        wide['reported_minus_calculated_yield_t_ha']=wide.yield_at_EU_humidity_t_ha-wide.yield_from_production_and_area_t_ha
        wide['source_id']='S20_Eurostat_apro_cpsh1';wide['yield_basis']='harvested_DM_not_consumed_DM'
        wide['hierarchy_status']=np.where(wide.crops.isin(['G0000','G2000','G2900']),'parent_do_not_add_to_children','named_crop_class')
        wide['status']=np.where(wide.harvested_yield_kg_DM_ha.gt(0)&wide.M49_Country_Code.notna(),'source_DM_yield_available_feed_losses_and_land_basis_pending','missing_yield_or_outside_model')
        self.write(wide,'eurostat/forage_DM_yield_2015_2020.csv','DM derived using the humidity in the same source row group; harvested yield still requires feeding-loss and land-basis alignment','unit_conversion_valid')
        self.write(flags,'eurostat/forage_measure_flags.csv','Quality flags match the exact country/crop/year/measure key','source_flags_retained')
        candidates=wide[wide.TIME_PERIOD.eq(2020)&wide.M49_Country_Code.notna()&wide.harvested_yield_kg_DM_ha.gt(0)&wide.hierarchy_status.eq('named_crop_class')].copy()
        self.write(candidates,'cultivated_forage_yield_candidates_2020.csv','Named forage classes only; no automatic global filling or harvest-loss adjustment','source_DM_yield_candidate')
        self.checks['eurostat']={'DM_yield_2020_candidates':len(candidates),'model_countries':int(candidates.M49_Country_Code.nunique()),'humidity_from_source':True}
        # Existing downloaded residue fields: reuse the tested reader and aggregation,
        # with paths now entirely rooted under raw_update_20261020.
        sys.path.insert(0,str(self.code/'pasture_feed_preprocessing'))
        from prepare_residue import read_year,aggregate
        nc=self.source('S23_Smerald_Residues/crop_residue_usage_mean.nc')
        with zipfile.ZipFile(self.source('S23_Smerald_Residues/input_data.zip')) as z:
            grid=pd.read_csv(z.open('input_data/global_country_grid.txt'),sep=' ')
            rpr=pd.read_csv(z.open('input_data/RPR_updated_long.csv'),encoding='cp1252')
        data=read_year(nc,2020)
        out,summary=aggregate(data,grid,self.region,2020)
        out['source_id']='S23_Smerald'
        out['residue_crop_scope']='cereals_only_per_source_NetCDF_metadata'
        out['scope_evidence']='crop_residue_usage_mean.nc: title and residue_production.long_name restrict output to cereals; larger RPR parameter table is not output coverage'
        self.write(out,'residue_use_2020_country.csv','CEREAL residues only; animal use is feed AND bedding; feed_only deliberately missing','mass_balance_valid_crop_scope_and_feed_split_pending')
        self.write(rpr,'smerald_RPR_parameters.csv','Original residue-to-product parameters, separate from actual feeding','reference_parameter')
        self.checks['residue']=summary
        for p in sorted((self.raw/'S22_Piipponen_2022').glob('Sheet*.csv')):
            self.source(str(p.relative_to(self.raw)));d=pd.read_csv(p,sep=';',decimal=',');d['source_file']=p.name
            self.write(d,'piipponen/'+p.name,'Original period and AU units retained; no 2020 relabeling','reference_parameter')
        p=self.source('S24_Sahlin_2024/41893_2024_1398_MOESM3_ESM.xlsx')
        d=pd.read_excel(p,sheet_name='Background data 3');keys=pd.read_excel(p,sheet_name='Data')[['Country','ISO 3166 numeric']].drop_duplicates()
        d=d.merge(keys,on='Country',how='left',validate='one_to_one')
        d['M49_Country_Code']=d['ISO 3166 numeric'].map(m49);d['status']='scenario_supply_not_historical_observation'
        self.write(d,'sahlin_scenario_grass_supply.csv','Ecological scenario reference; combined geographies not split','scenario_reference')
        extraction=[
            dict(source_id='S05',file='S05_IFEEDER/Feed_Consumption_Report_2020_Data2019.pdf',location='PDF pp.198-199',required='2020 no-COVID and COVID estimated cases separately',unit_rule='short_ton * 0.90718474 = metric_tonne',status='PDF_retained_manual_table_review'),
            dict(source_id='S21',file='S21_USDA_Crop_2020/USDA_2020_Crop_Production_Summary.pdf',location='hay and silage area/production/yield tables',required='national 2020 values, crop and harvested-moisture basis',unit_rule='short_ton/acre * 0.90718474/0.40468564224 = t/ha',status='PDF_retained_manual_table_review')]
        self.write(pd.DataFrame(extraction),'pdf_table_extraction_queue.csv','Existing local PDFs; this is a processing queue, not a request for another download','pending_table_validation')

    def finalize(self):
        self.write(pd.DataFrame([dict(file=k,**{x:v[x] for x in ['rows','description','status']}) for k,v in self.outputs.items()]),'table_catalog.csv','One entry per prepared table','catalog')
        manifest={'version':VERSION,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'raw_root':str(self.raw),'reference_contract_year':2020,'status':'source_tables_prepared_model_contract_incomplete','source_files':self.inputs,'outputs':self.outputs,'checks':self.checks,'main_model_modified':False,'automatic_promotion':False}
        (self.dest/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
        meta=json.loads((self.out/'manifest.json').read_text(encoding='utf-8-sig'))
        meta['supplemental_preparation']={'version':VERSION,'raw_root':str(self.raw),'manifest':'supplemental/manifest.json','status':manifest['status']}
        # Existing status is intentionally unchanged; preprocessing is not approval.
        (self.out/'manifest.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        from S0_57_prepare_verified_pasture_luc import readiness
        current=readiness(self.out)
        gaps=pd.read_csv(self.out/'required_data_gaps.csv',dtype={'M49_Country_Code':str})
        support={'intake.csv':'supplemental/gleam3_system_totals_2015.csv; supplemental/templates/gleam3_product_allocation.csv','feed_sources.csv':'supplemental/gleam3_category_crosswalk.csv; supplemental/gleam3_intake_2015.csv','commodity_feed.csv':'supplemental/faostat_scl_feed_2015_2020.csv; supplemental/karlsson/feed_profiles.csv','pasture_yield.csv':'supplemental/spatial/hayek_AGB_country.csv; supplemental/spatial/luicube_grazing_harvest_proxy.csv','afforestation.csv':'supplemental/spatial/tcc_country_diagnostics.csv; supplemental/spatial/copernicus_country_class_areas_2020.csv','nonmarket_supply.csv':'supplemental/govoni_feed_material_parameters.csv; supplemental/residue_use_2020_country.csv; supplemental/cultivated_forage_yield_candidates_2020.csv'}
        gaps['prepared_supporting_tables']=gaps.file.map(support).fillna('')
        gaps['remaining_action']='resolve_account_definition_or_mapping_not_necessarily_download_more_data'
        animal_map={'Cattle, dairy':'Cattle','Cattle, non-dairy':'Cattle','Buffalo, dairy':'Buffalo','Buffalo, non-dairy':'Buffalo','Sheep, dairy':'Sheep','Sheep, non-dairy':'Sheep','Goats, dairy':'Goats','Goats, non-dairy':'Goats','Swine':'Pigs','Chickens, broilers':'Chicken','Chickens, layers':'Chicken'}
        totals=pd.read_csv(self.dest/'gleam3_system_totals_2015.csv',dtype={'M49_Country_Code':str})
        have=set(zip(totals.loc[totals.total_dm_kg.gt(0),'M49_Country_Code'],totals.loc[totals.total_dm_kg.gt(0),'Animal']))
        for i,r in gaps[gaps.file.eq('intake.csv')].iterrows():
            available=(r.M49_Country_Code,animal_map.get(r.livestock_commodity)) in have
            gaps.at[i,'remaining_action']='2015_total_available_need_product_allocation_year_bridge_and_stock_basis' if available else 'current_GLEAM_table_has_no_positive_matching_animal_country_total'
        gaps.to_csv(self.out/'required_data_gaps.csv',index=False,encoding='utf-8-sig')
        current['source_preparation']={'status':manifest['status'],'source_table_count':len(self.outputs),'per_head_DMI_not_inferred_from_system_totals':True}
        (self.out/'readiness.json').write_text(json.dumps(current,ensure_ascii=False,indent=2),encoding='utf-8')
        (self.dest/'README.md').write_text('# Prepared feed source tables\n\n`table_catalog.csv` lists every table and its use. `manifest.json` records input hashes, output hashes and numerical checks. Original geography, source year and feed basis remain explicit. These tables supplement the existing contract; they do not silently replace it.\n\nGLEAM 2015 values are total national-system DM. Product allocations, 2020 bridging, per-head denominators and unresolved feed-source mappings must be completed before promotion. `templates/` is preserved on rerun. Archive or explicitly revise templates when source data changes.\n\nRun `python S0_59_prepare_feed_reference_tables.py` from new_clear. No raw file, main-model module or CFG is modified.\n',encoding='utf-8')
        print(json.dumps({'status':manifest['status'],'tables':len(self.outputs),'checks':self.checks},default=str),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--raw-root',type=Path);ap.add_argument('--output',type=Path)
    ap.add_argument('--only',choices=['all','references','gleam','faostat','parameters','sandstrom','karlsson','secondary'],default='all')
    a=ap.parse_args();code=Path(__file__).resolve().parent;base=code/'input/Land/Feed_pasture'
    p=Pipeline(a.raw_root or base/'raw_update_20261020',a.output or base/'verified_20261020',code)
    p.references()
    steps=['gleam','faostat','parameters','sandstrom','karlsson','secondary'] if a.only=='all' else ([] if a.only=='references' else [a.only])
    for name in steps:
        print('START '+name,flush=True);getattr(p,name)();print('DONE '+name,flush=True)
    if a.only=='all':p.finalize()
    else:
        (p.dest/f'partial_run_{a.only}.json').write_text(json.dumps({'version':VERSION,'inputs':p.inputs,'outputs':p.outputs,'checks':p.checks},indent=2,default=str),encoding='utf-8')
        print(json.dumps({'partial':a.only,'checks':p.checks},default=str),flush=True)

if __name__=='__main__':main()
