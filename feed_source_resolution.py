"""Resolve total feed DM into traceable ingredients without losing source mass.

Published diets supply ingredient priors, not new national observations. GLEAM
category totals remain frozen. Every proxy/normalization and residual definition
is exported. Non-land supplements, food waste and woody browse stay explicit;
they must not be disguised as grain or a zero-land coproduct.
"""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd

KEYS = ['M49_Country_Code', 'livestock_commodity']
GRAIN = {'barley':'Barley','maize':'Maize','millet':'Millet','rice':'Rice',
         'sorghum':'Sorghum','wheat':'Wheat','cassava':'Cassava','pulses':'Pulses','oats':'Oats'}


def material_kind(material):
    if material in GRAIN: return 'commodity_feed'
    if material in ('fresh_grass','hay','grass_and_leaves'): return 'grass_origin_mixture'
    if material == 'leaves': return 'woody_browse'
    if material in ('legumes_and_silage','fodder_beet','alfalfa','green_oats'): return 'cultivated_forage'
    if material in ('crop_residues','pulses_straw','sugarcane_tops','banana_residues','wheat_straw','barley_straw'): return 'crop_residue'
    if material in ('limestone','complements(aminoacids,minerals)','mineral_salt'): return 'external_supplement'
    if material == 'swill': return 'food_waste'
    if material in ('oilseed_meal','soybean_meal','rapeseed_meal','sunflowerseed_meal','cottonseed_meal',
                    'palmkernel_cake','bran','dry_pb_grain_ind','molasses','pulp','distillers_grains',
                    'fishmeal','meat_meal','dried_whey','soybean_oil','rapeseed_oil'): return 'coproduct'
    if material == 'concentrate_unspecified': return 'concentrate_recipe_unresolved'
    raise ValueError('Feed material has no explicit definition: '+material)


def category_materials(category, profile, *, animal, system):
    """Condition an ingredient prior on a frozen GLEAM category definition."""
    m = profile.feed_material
    k = m.map(material_kind)
    if category == 'Grains': use=m.isin(set(GRAIN)-{'cassava'})
    elif category == 'Oil seed cakes': use=m.str.contains('meal|cake') & ~m.isin(['fishmeal','meat_meal'])
    elif category == 'By-products': use=k.eq('coproduct') & ~m.str.contains('meal|cake|oil')
    elif category == 'Crop residues': use=k.eq('crop_residue')
    elif category == 'Fodder crop': use=k.eq('cultivated_forage')
    elif category == 'Grass and leaves': use=k.isin(['grass_origin_mixture','woody_browse'])
    elif category == 'Other edible': use=m.isin(['cassava','soybean_oil','rapeseed_oil'])
    elif category == 'Other non-edible':
        # GLEAM's backyard category includes local grain, not just waste.
        use=k.isin(['food_waste','external_supplement']) | m.eq('fishmeal')
        if system == 'Backyard': use |= m.isin(GRAIN)
    else: raise ValueError('Unknown frozen GLEAM category '+category)
    return profile.loc[use & profile.dm_share_raw.gt(0)].copy()


def reference_diet(commodity):
    """Explicit species study/reference diets for non-GLEAM species.

    Returned weights are kg DM or relative DM weights, never fresh/DM mixed.
    A missing concentrate recipe is retained for independent ingredient closure.
    """
    if commodity=='Llamas':
        return {'alfalfa':1.},'Dittmann2014_alfalfa_trial'
    if commodity=='Horses':
        return {'hay':1.},'Auburn_Extension2022_NRC2007_maintenance_forage_only_scenario'
    if commodity=='Asses':
        return {'barley_straw':.75,'hay':.25},'Donkey_Sanctuary_maintenance_75pct_straw_25pct_grass_hay_scenario'
    if commodity=='Mules and hinnies':
        conc=1.88*.9502
        return {'oats':conc*.40,'pulses':conc*.30,'bran':conc*.27,'mineral_salt':conc*.03,
                'hay':4*.9562,'green_oats':9.4*.1775},'Bala2017_Table1_offered_ration_DM_conversion_proxy_for_consumed_composition'
    if commodity=='Camel, dairy':
        return {'barley':2.64,'sunflowerseed_meal':.90,'wheat_straw':1.80,'alfalfa':4.10},'Guerouali_ICAR11_Table1_rowwise_recipe_proxy_sum9.44_reported_total10.44_inconsistent'
    if commodity=='Camel, non-dairy':
        # Table1 footnote: 55% corn,15% soybean meal,10% cottonseed meal,
        # 15% wheat bran,5% mineral mixture. Convert this formula to DM with
        # published ingredient DM; retain Table2's measured total DM split.
        w={'maize':.55*.87,'soybean_meal':.15*.932,'cottonseed_meal':.10*.909,
           'bran':.15*.87,'mineral_salt':.05}
        den=sum(w.values())
        return {'alfalfa':1.01,**{k:.65*v/den for k,v in w.items()}},'Askar2025_Tables1_2_low_concentrate;Sandstrom_ingredient_DM_conversion'
    if commodity=='Ducks':
        # MSU E1260 Table2 grower formula. It is a historical reference ration,
        # not a reconstructed global 2020 duck ration. Ingredients are carried
        # in dry form; 90% DM default except mineral/salt (100%), recorded below.
        raw={'wheat':60,'bran':40,'maize':30,'barley':34,'alfalfa':6,'meat_meal':5,
             'fishmeal':3,'dried_whey':4,'soybean_meal':13,'mineral_salt':5}
        return {k:v*(1. if k=='mineral_salt' else .9) for k,v in raw.items()},'MSU_E1260_Table2_grower_bulk_recipe_90pct_DM_proxy_trace_vitamins_excluded'
    return None


def resolve(bundle, dmi_root, output):
    bundle,dmi_root,output=map(Path,(bundle,dmi_root,output));output.mkdir(parents=True,exist_ok=True)
    a=pd.read_csv(dmi_root/'intake_accounts_2020.csv')
    active=a[a.annual_total_dmi_kg.gt(0)&a.activity_type.isin(['product','background'])].copy()
    f=pd.read_csv(dmi_root/'feed_category_accounts_2020.csv')
    profiles=pd.read_csv(bundle/'supplemental/sandstrom/feed_profiles_long.csv')
    from config_paths import get_input_base
    archive=Path(get_input_base())/'Land/Feed_pasture/raw_update_20261020/S03_Sandstrom/Data.zip'
    with zipfile.ZipFile(archive) as z:
        regions=pd.read_csv(z.open('Data/countries.csv'),encoding='latin1')
    regions['M49_Country_Code']=regions.D.map(lambda x:"'"+str(int(x)).zfill(3))
    profile_region=regions.set_index('M49_Country_Code').GLEAMgroup.to_dict()
    profile_region.update({"'520":'OCE',"'807":'WE',"'630":'LAC',"'748":'SSA',"'728":'SSA'})
    profiles['feed_material']=profiles.feed_material.str.strip()
    if profiles.dm_share_raw.lt(0).any():raise ValueError('Negative source recipe weight')
    ingredients=[];review=[]
    def emit(account, category, total, part, source, method, system='all'):
        weights=part.groupby('feed_material').dm_share_raw.sum()
        denom=float(weights.sum())
        if total<=0:return
        if denom<=0:
            ingredients.append(dict(zip(KEYS,(account.M49_Country_Code,account.livestock_commodity)),
                feed_category=category,production_system=system,source_item='UNRESOLVED:'+category,
                source_kind='ingredient_recipe_unresolved',annual_dm_kg=total,dm_share=total/account.annual_total_dmi_kg,
                source_id=source,reference_year=2020,method=method,prior_weight_sum=denom))
            return
        for material,w in weights.items():
            if w<=0:continue
            dm=total*float(w)/denom
            ingredients.append(dict(zip(KEYS,(account.M49_Country_Code,account.livestock_commodity)),
                feed_category=category,production_system=system,source_item=material,source_kind=material_kind(material),
                annual_dm_kg=dm,dm_share=dm/account.annual_total_dmi_kg,source_id=source,reference_year=2020,
                method=method,prior_weight_sum=denom))
    for account in active.itertuples(index=False):
        c,l=account.M49_Country_Code,account.livestock_commodity;total=account.annual_total_dmi_kg
        direct=reference_diet(l)
        own=f[f.M49_Country_Code.eq(c)&f.livestock_commodity.eq(l)&f.dm_kg_2020.notna()]
        if direct is not None and own.empty:
            weights,source=direct
            emit(account,'species_reference_recipe',total,pd.DataFrame({'feed_material':weights.keys(),'dm_share_raw':weights.values()}),source,'declared_species_reference_recipe')
            review.append(dict(zip(KEYS,(c,l)),method='species_reference_recipe',source_id=source,category_source='same_DMI_species_study_or_declared_reference_ration'))
            continue
        product='Dairy' if ', dairy' in l else 'Eggs' if l=='Chickens, layers' else 'Meat'
        animal='Pig' if l=='Swine' else 'Chicken' if l.startswith('Chickens') or l=='Turkeys' else 'Cattle'
        group=profile_region.get(c)
        if group is None:raise ValueError('Missing published ingredient region for '+c)
        base=profiles[profiles.animal_species.eq(animal)&profiles.Commodity.eq(product)&profiles.region.eq(group)]
        if base.empty:raise ValueError(f'No source-backed regional ingredient recipe: {l}/{account.donor_region}')
        if own.empty:
            # Same-product donors supply category proportions weighted by DM.
            donors=f[f.livestock_commodity.eq(l)&f.dm_kg_2020.gt(0)].merge(a[KEYS+['donor_region']],on=KEYS,validate='many_to_one')
            regional=donors[donors.donor_region.eq(account.donor_region)]
            if not regional.empty:donors=regional
            if not donors.empty:
                own=donors.groupby(['production_system','feed_category'],as_index=False).dm_kg_2020.sum()
                own.dm_kg_2020*=total/own.dm_kg_2020.sum()
                origin='same_product_regional_or_global_DM_weighted_category_proxy'
            else:
                # Turkey diet recipe is explicitly a regional chicken-broiler
                # ingredient proxy; turkey total DMI remains species-specific.
                system='Broilers' if animal=='Chicken' else 'Mixed'
                part=base[base['Production system'].eq(system)]
                if part.empty:part=base
                emit(account,'whole_recipe_proxy',total,part,'Sandstrom2022_livestock_feed_use2',
                     'same_region_chicken_broiler_recipe_proxy_for_turkey' if l=='Turkeys' else 'explicit_regional_recipe_proxy',system)
                review.append(dict(zip(KEYS,(c,l)),method='whole_recipe_proxy',source_id='Sandstrom2022',category_source='declared_cross_species_ingredient_proxy'))
                continue
        else:
            own=own.groupby(['production_system','feed_category'],as_index=False).dm_kg_2020.sum()
            if not np.isclose(own.dm_kg_2020.sum(),total,rtol=1e-9,atol=1e-4):raise ValueError('Frozen category total differs from DMI')
            origin='frozen_GLEAM_category_totals'
        for row in own.itertuples(index=False):
            system={'Feedlots':'Feedlot','Grassland':'Grazing'}.get(row.production_system,row.production_system)
            part=base[base['Production system'].eq(system)]
            if part.empty:part=base
            selected=category_materials(row.feed_category,part,animal=animal,system=system)
            if selected.empty:
                selected=category_materials(row.feed_category,base,animal=animal,system=system)
            if selected.empty:
                # Regional zero is not an absent ingredient definition: consult
                # other published regions, retaining this transfer explicitly.
                world=profiles[profiles.animal_species.eq(animal)&profiles.Commodity.eq(product)]
                selected=category_materials(row.feed_category,world,animal=animal,system=system)
            if selected.empty and row.feed_category=='Grass and leaves':
                selected=pd.DataFrame({'feed_material':['grass_and_leaves'],'dm_share_raw':[1.]})
            emit(account,row.feed_category,float(row.dm_kg_2020),selected,'GLEAM3_category;Sandstrom2022_ingredient_prior',origin,system)
        review.append(dict(zip(KEYS,(c,l)),method=origin,source_id='GLEAM3;Sandstrom2022',category_source=origin))
    detail=pd.DataFrame(ingredients)
    sums=detail.groupby(KEYS).annual_dm_kg.sum();target=active.set_index(KEYS).annual_total_dmi_kg
    if not np.allclose(sums.reindex(target.index),target,rtol=1e-10,atol=1e-4):raise ValueError('Ingredient resolution lost DMI')
    detail.to_csv(output/'feed_ingredient_resolution.csv',index=False,encoding='utf-8-sig')
    export_candidate_tables(detail,active,bundle,output)
    pd.DataFrame(review).to_csv(output/'source_recipe_provenance.csv',index=False,encoding='utf-8-sig')
    closure=pd.DataFrame({'total_dm_kg':target,'ingredient_dm_kg':sums}).reset_index()
    closure['residual_kg']=closure.ingredient_dm_kg-closure.total_dm_kg
    closure.to_csv(output/'ingredient_mass_closure.csv',index=False)
    status=dict(active_accounts=len(active),ingredient_rows=len(detail),max_mass_residual_kg=float(closure.residual_kg.abs().max()),
        source_kind_dm_kg=detail.groupby('source_kind').annual_dm_kg.sum().to_dict(),
        unresolved_ingredient_rows=int(detail.source_kind.str.endswith('unresolved').sum()),
        composition_basis='frozen_category_totals_and_explicitly_normalized_published_ingredient_priors',
        ready_for_model=False,remaining_contract='grass origin partition and nonmarket resource/processing/land bounds')
    (output/'source_resolution.json').write_text(json.dumps(status,indent=2),encoding='utf8')
    return detail,status


def export_candidate_tables(detail, active, bundle, output):
    """Publish ingredient-aware candidate schemas; do not bypass model gates."""
    d=detail.copy()
    canonical=dict(GRAIN,maize='Maize (corn)')
    # This dictionary has Beans, dry but not the complete Pulses aggregate.
    # Preserve its demand explicitly until that aggregate is represented.
    d.loc[d.source_item.eq('pulses'),'source_kind']='unrepresented_primary_feed'
    d['mapping_requirement']=d.source_kind.map({
        'commodity_feed':'named_primary_commodity_bound_to_dictionary_DM',
        'grass_origin_mixture':'permanent_temporary_and_adjacent_origin_partition',
        'cultivated_forage':'named_forage_domestic_trade_and_land_bound',
        'coproduct':'named_processing_pool_and_net_supply_bound',
        'crop_residue':'parent_crop_edible_residue_and_competing_use_bound',
        'external_supplement':'explicit_non_crop_supplement_resource_contract',
        'food_waste':'explicit_waste_recovery_pool_no_new_primary_crop_claim',
        'woody_browse':'wooded_grazing_supply_and_land_boundary_contract',
        'unrepresented_primary_feed':'Pulses_aggregate_not_equal_to_Beans_dry',
    })
    d['definition_status']='ingredient_identified_resource_boundary_audited_separately'
    group=KEYS+['source_kind','source_item','mapping_requirement','definition_status']
    s=d.groupby(group,as_index=False).agg(annual_dm_kg=('annual_dm_kg','sum'),
        source_id=('source_id',lambda x:';'.join(sorted(set(x)))),
        reference_year=('reference_year','first'))
    target=active.set_index(KEYS).annual_total_dmi_kg
    s['dm_share']=[q/target.loc[(c,l)] for c,l,q in s[KEYS+['annual_dm_kg']].itertuples(index=False,name=None)]
    s['reference_note']='DMI total conserved; published ingredient priors and species recipes are explicit estimates, not national observed composition'
    s.to_csv(output/'feed_sources.csv',index=False,encoding='utf-8-sig')
    dictionary=pd.read_csv(bundle/'supplemental/effective_commodity_dictionary.csv')
    dm=dictionary[['Item_Emis','DM_coef']].drop_duplicates().dropna()
    if dm.Item_Emis.duplicated().any():raise ValueError('Conflicting model commodity DM fractions')
    dm=dm.set_index('Item_Emis').DM_coef
    comm=s[s.source_kind.eq('commodity_feed')].copy()
    comm['feed_commodity']=comm.source_item.map(canonical)
    comm['dm_fraction']=comm.feed_commodity.map(dm)
    if not comm.dm_fraction.gt(0).all():raise ValueError('A named commodity lacks its dictionary DM basis')
    denom=comm.groupby(KEYS).annual_dm_kg.transform('sum')
    comm['dm_share']=comm.annual_dm_kg/denom
    comm['source_id']=comm.source_id+';dict_v3_Emis_item_DM_coef'
    comm['annual_raw_commodity_t']=comm.annual_dm_kg/comm.dm_fraction/1000
    comm.to_csv(output/'commodity_feed.csv',index=False,encoding='utf-8-sig')
    comm.groupby(['M49_Country_Code','feed_commodity'],as_index=False).agg(
        annual_dm_kg=('annual_dm_kg','sum'),annual_raw_commodity_t=('annual_raw_commodity_t','sum')).to_csv(output/'commodity_feed_reference_2020.csv',index=False)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);p.add_argument('--dmi',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    x=p.parse_args();_,status=resolve(x.bundle,x.dmi,x.output);print(json.dumps(status,indent=2))
