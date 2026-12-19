"""Sourced full-ration efficiency endpoints in kg DM per comparable product, with national nutrition limits."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

KEY = ['M49_Country_Code', 'livestock_commodity']
GROUP = ['M49_Country_Code', 'group']
SYSTEM = ['M49_Country_Code', 'livestock_commodity', 'production_system']

def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def physical_intake_floors(bundle, recipe):
    """Largest allowed proportional reduction covering every selected subset of reference herds."""
    signed=json.loads((bundle/'provenance/release_receipt.json').read_bytes())['input_proof']['bundle_hashes']
    names=['accounts.csv','source_nutrition_requirements.csv','nutrient_coefficients.csv','future_recipe_materials.csv',
           'industrial_materials_2020_reference.csv','physical_energy_budgets.csv']
    for n in ['intake.csv','feed_sources.csv']:
        if _hash(bundle/n)!=signed[n]:
            raise ValueError(f'Physical calibration differs from the signed reference {n}')
    for n in names:
        if _hash(recipe/n)!=signed['future_recipe/'+n]:
            raise ValueError(f'Unverified source nutrition panel {n}')
    accounts=pd.read_csv(recipe/'accounts.csv',usecols=KEY+['species','group','annual_total_dmi_kg','baseline_simulated_dmi_kg'])
    material=pd.read_csv(recipe/'future_recipe_materials.csv',usecols=KEY+['group','species','material','dm_kg'])
    qty=material.groupby(KEY+['group','species','material'],as_index=False).dm_kg.sum()
    grades=pd.read_csv(recipe/'nutrient_coefficients.csv',usecols=['M49_Country_Code','species','material','nutrient','value_per_kg_DM'])
    if grades.duplicated(['M49_Country_Code','species','material','nutrient']).any():
        raise ValueError('Duplicate underlying material nutrient coefficients')
    nutrients=qty.merge(grades,on=['M49_Country_Code','species','material'],how='left')
    if nutrients[['nutrient','value_per_kg_DM']].isna().any().any():
        raise ValueError('A positive reference feed has no source nutrient values')
    nutrients['moment']=nutrients.dm_kg*nutrients.value_per_kg_DM
    moments=nutrients.groupby(KEY+['group','nutrient'],as_index=False).moment.sum()
    req=pd.read_csv(recipe/'source_nutrition_requirements.csv')
    if req.duplicated(GROUP+['nutrient']).any() or set(req.basis)!={'annual_total','per_kg_basal_DM'}:
        raise ValueError('Duplicate or unknown original whole-ration nutrition constraint')
    norms=accounts.merge(req,on=GROUP,how='left',validate='many_to_many')
    norms=norms.merge(moments,on=KEY+['group','nutrient'],how='left',validate='one_to_one')
    fixed=norms.nutrient.eq('source_DMI_reference')
    norms.loc[fixed,'moment']=norms.loc[fixed,'annual_total_dmi_kg']
    if norms[['moment','lower','upper']].isna().any().any():
        raise ValueError('Verified ration is missing an ingredient moment or source bound')
    density=norms.basis.eq('per_kg_basal_DM')
    pieces=[]
    for side,sign in [('lower',1.),('upper',-1.)]:
        active=np.isfinite(norms[side])
        act=norms.loc[active,KEY+['group','nutrient','basis','moment','baseline_simulated_dmi_kg',side]].copy()
        act['side']=side
        ratio=density[active]
        # Absolute whole-herd limits have one country/group RHS. Density bounds use basal DM only.
        act['contribution']=sign*(act.moment-act[side].where(ratio,0.)*act.baseline_simulated_dmi_kg)
        act['threshold']=sign*act[side].where(~ratio,0.)
        act['positive_contribution']=act.contribution.clip(lower=0.)
        act['magnitude']=act.moment.abs()+abs(act[side].where(ratio,0.)*act.baseline_simulated_dmi_kg)
        pieces.append(act)
    inequalities=pd.concat(pieces,ignore_index=True)
    groups=GROUP+['nutrient','basis','side']
    agg=inequalities.groupby(groups).agg(reference_lhs=('contribution','sum'),required=('threshold','first'),
        positive_part=('positive_contribution','sum'),magnitude=('magnitude','sum')).reset_index()
    slack=agg.reference_lhs-agg.required
    tol=1e-5+np.maximum(agg.magnitude,abs(agg.required))*1e-8
    if (slack < -tol).any():
        raise ValueError(f'Reference ration already violates signed condition: {agg.loc[slack < -tol].head().to_dict("records")}')
    # For any chosen subset, reducing each ration by at most slack/sum(positive contributions)
    # preserves the physical inequality even when the other products in the country keep their ration.
    pos=agg.positive_part.gt(tol)
    agg['minimum_multiplier']=0.
    agg.loc[pos,'minimum_multiplier']=(1.-slack[pos].clip(lower=0.)/agg.positive_part[pos]).clip(0.,1.)
    agg['limiting_constraint']=agg.nutrient+'/'+agg.side
    tight=agg.sort_values('minimum_multiplier',ascending=False,kind='stable').drop_duplicates(GROUP)
    return accounts.merge(tight[GROUP+['minimum_multiplier','limiting_constraint']],on=GROUP,validate='many_to_one'),agg


def build_benchmarks(bundle, dictionary, raw_dir, recipe, output):
    physical,limits=physical_intake_floors(bundle,recipe)
    accounts=pd.read_csv(bundle/'intake.csv',usecols=KEY+['bound_stock_head','annual_dmi_kg_per_head','reference_output_t','activity_type'])
    accounts=accounts.merge(physical,on=KEY,how='left',validate='one_to_one')
    if accounts[['minimum_multiplier','annual_dmi_kg_per_head','bound_stock_head']].isna().any().any():
        raise ValueError('A domestic herd lacks its signed full-ration reference')
    geo=pd.read_excel(dictionary,'region',usecols=['M49_Country_Code','ISO3 Code','Income_group','Region_agg2','Region_agg5']).drop_duplicates('M49_Country_Code')
    accounts=accounts.merge(geo.drop(columns='ISO3 Code'),on='M49_Country_Code',how='left',validate='many_to_one')
    allocations=pd.read_csv(bundle/'dmi_2020/gleam_allocation_2015.csv')
    src=pd.read_csv(raw_dir/'intakes.csv',comment='#')
    production=pd.read_csv(raw_dir/'production.csv',comment='#')
    if set(src.Unit)!={'kg DM/year'} or set(production.Unit)!={'kg/year'}:
        raise ValueError('Unexpected GLEAM intake or production unit')
    source_keys=['ISO3','Animal','LPS','feed_category']
    if src.duplicated(source_keys).any() or production.duplicated(['ISO3','Animal','LPS','Item','Element']).any():
        raise ValueError('Duplicate GLEAM system/feed category or production observation')
    source_geo=geo.loc[geo['ISO3 Code'].str.fullmatch('[A-Z]{3}', na=False)].set_index('ISO3 Code').M49_Country_Code
    if not source_geo.index.is_unique:
        raise ValueError('More than one M49 country for a GLEAM source ISO3')
    src['M49_Country_Code']=src.ISO3.map(source_geo)
    source_total=src.groupby(['M49_Country_Code','Animal','LPS','feed_category'])['DM.intake'].sum(min_count=1)
    reconstructed=allocations.groupby(['M49_Country_Code','species','production_system','feed_category']).dm_kg_2015.sum(min_count=1)
    np.testing.assert_allclose(reconstructed,source_total.reindex(reconstructed.index),rtol=1e-10,atol=1e-4)
    # All source masses in positive-output and positive-feed-only systems enter the country numerator once.
    alloc=allocations.groupby(SYSTEM).dm_kg_2015.sum(min_count=1).rename('dm').reset_index()
    product_map=allocations[['species','product','livestock_commodity']].drop_duplicates()
    products=production.loc[(production.Item.eq('Meat')&production.Element.eq('CarcassWeight'))
                            |(production.Item.isin(['Milk','Eggs'])&production.Element.eq('Weight'))].rename(
                                columns={'Animal':'species','Item':'product','LPS':'production_system','Total':'output'})
    products['M49_Country_Code']=products.ISO3.map(source_geo)
    products=products.merge(product_map,on=['species','product'],validate='many_to_one')
    products=products.dropna(subset=['M49_Country_Code'])
    systems=products[SYSTEM+['output']].merge(alloc,on=SYSTEM,how='outer',validate='one_to_one')
    if (systems[['output','dm']]<0).any().any():
        raise ValueError('Negative physical GLEAM feed or product mass')
    systems['positive_output_missing_feed']=systems.output.gt(0)&~systems.dm.gt(0)
    groups=systems.groupby(KEY)
    country=groups.agg(output=('output',lambda x:x.sum(min_count=1)),dm=('dm',lambda x:x.sum(min_count=1)),
                       incomplete=('positive_output_missing_feed','any'))
    # Entirely omitted overhead systems are only those whose denominator is unavailable/zero.
    country['carry_kg_feed_only']=systems.loc[~systems.output.gt(0)].groupby(KEY).dm.sum(min_count=1).reindex(country.index,fill_value=0.)
    country['own_ratio']=(country.dm/country.output.where(country.output.gt(0))).where(~country.incomplete & country.dm.gt(0))
    systems=systems.merge(country[['own_ratio','carry_kg_feed_only','output']].rename(columns={'output':'national_q'}),on=KEY,validate='many_to_one')
    systems['ratio']=systems.dm.div(systems.output.where(systems.output.gt(0)))+systems.carry_kg_feed_only.div(systems.national_q.where(systems.national_q.gt(0)))
    systems.loc[~systems.dm.gt(0),'ratio']=np.nan
    accounts['output_per_head_kg']=1000.*accounts.reference_output_t/accounts.bound_stock_head
    profiles={k:g.loc[g.output.gt(0)].copy() for k,g in systems.groupby(KEY)}
    donor=systems[systems.ratio.gt(0)&systems.own_ratio.notna()].merge(accounts[KEY+['output_per_head_kg','Region_agg2','Income_group','Region_agg5']],on=KEY,how='inner',validate='many_to_one')
    donor=donor[donor.output_per_head_kg.gt(0)].copy()
    records=[]
    source_rows=[]
    for acct in accounts.itertuples(index=False):
        c,j=acct.M49_Country_Code,acct.livestock_commodity
        own=country.own_ratio.get((c,j),np.nan)
        mix=profiles.get((c,j))
        system_mix=({str(r.production_system):float(r.output/mix.output.sum()) for r in mix.itertuples()} if mix is not None and len(mix) else {})
        base=float(acct.annual_dmi_kg_per_head)
        if not np.isfinite(base) or base<=0:
            raise ValueError(f'Invalid full-ration reference for {c}/{j}')
        for level in ['global','regional','country']:
            observed=own
            donors_used=set()
            if acct.activity_type=='background':
                tier='local_calibrated_background_inventory'
                observed=np.nan
            elif np.isfinite(own):
                tier='local_GLEAM_2015_country_full_ration_allocated_to_product'
            elif system_mix:
                rates={}
                for row in mix.itertuples():
                    sys_name=row.production_system
                    if np.isfinite(row.ratio) and row.ratio>0:
                        rates[sys_name]=row.ratio
                        continue
                    pool=donor[donor.livestock_commodity.eq(j)&donor.production_system.eq(sys_name)&donor.M49_Country_Code.ne(c)]
                    if level=='regional':
                        pool=pool[pool.Region_agg2.eq(acct.Region_agg2)]
                    if not len(pool):
                        break
                    # Match source productivity quartiles (kg of the same product per inventory head) before geography.
                    bounds=pool.output_per_head_kg.quantile([.25,.5,.75]).to_numpy()
                    band=np.searchsorted(bounds,acct.output_per_head_kg)
                    pool=pool[np.searchsorted(bounds,pool.output_per_head_kg.to_numpy())==band]
                    cohort=pool
                    for gs in [('Region_agg5','Income_group'),('Region_agg5',),('Region_agg2','Income_group'),('Region_agg2',),('Income_group',)]:
                        peers=pool.copy()
                        for name in gs:peers=peers[peers[name].eq(getattr(acct,name))]
                        if len(peers)>=2:
                            cohort=peers
                            break
                    if not len(cohort):
                        break
                    rate=float(cohort.ratio.quantile(.05))
                    rates[sys_name]=rate
                    donors_used.update(cohort.M49_Country_Code)
                    source_rows.extend(dict(country=c,livestock_commodity=j,reference_level=level,system=sys_name,donor=r.M49_Country_Code,
                        kg_dm_per_kg_product=r.ratio,system_output_share=system_mix[sys_name]) for r in cohort.itertuples())
                if rates.keys()==system_mix.keys():
                    observed=sum(rates[k]*v for k,v in system_mix.items())
                    tier='local_system_mix_with_same_product_system_peer_p05'
                else:
                    tier='local_calibrated_reference_no_complete_comparable_system'
                    donors_used.clear()
            else:
                tier='local_calibrated_reference_no_supported_production_system'
            target=(float(observed)*acct.output_per_head_kg if np.isfinite(observed) else np.nan)
            lower=base*acct.minimum_multiplier
            effective=min(base,max(target,lower)) if np.isfinite(target) else base
            records.append(dict(M49_Country_Code=c,livestock_commodity=j,reference_level=level,
                activity_type=acct.activity_type,group=acct.group,base_kg_dm_head=base,
                source_target_kg_dm_head=target,admissible_min_kg_dm_head=lower,effective_kg_dm_head=effective,
                source_tier=tier,source_year=2015 if np.isfinite(observed) else 2020,system_mix=json.dumps(system_mix,sort_keys=True),
                donor_countries='|'.join(sorted(donors_used)),limiting_nutrient=acct.limiting_constraint,
                limiting_basis=('verified_reference_DMI_proxy_not_measured_physiological_requirement' if
                    acct.limiting_constraint.startswith('source_DMI_reference/') else 'signed_energy_protein_or_ration_quality_requirement'),
                source_kg_dm_kg_product=observed,output_kg_per_head=acct.output_per_head_kg,
                retained_local_reference=(not np.isfinite(target) or effective==base)))
    table=pd.DataFrame(records)
    output.mkdir(parents=True,exist_ok=True)
    table.to_csv(output/'feed_efficiency_benchmarks.csv',index=False)
    limits.to_csv(output/'feed_efficiency_physical_constraints.csv.gz',index=False)
    systems.to_csv(output/'feed_efficiency_national_systems.csv.gz',index=False)
    pd.DataFrame(source_rows,columns=['country','livestock_commodity','reference_level','system','donor','kg_dm_per_kg_product','system_output_share']).to_csv(output/'feed_efficiency_peers.csv',index=False)
    by_level={}
    for level,g in table.groupby('reference_level'):
        requested=g.source_target_kg_dm_head.lt(g.base_kg_dm_head*(1-1e-8))
        achieved=g.effective_kg_dm_head.lt(g.base_kg_dm_head*(1-1e-8))
        by_level[level]=dict(active_accounts=len(g),requested_reduction=int(requested.sum()),realized_reduction=int(achieved.sum()),
            retained_at_baseline_by_nutrient_or_proxy=int((requested&~achieved).sum()),source_tiers=g.source_tier.value_counts().to_dict(),
            limits_for_baseline_retention=g.loc[requested&~achieved,'limiting_nutrient'].value_counts().to_dict())
    inputs=[dictionary,raw_dir/'intakes.csv',raw_dir/'production.csv',bundle/'dmi_2020/gleam_allocation_2015.csv',
            bundle/'intake.csv',bundle/'feed_sources.csv',bundle/'provenance/release_receipt.json',
            *[recipe/n for n in ('accounts.csv','source_nutrition_requirements.csv','nutrient_coefficients.csv','future_recipe_materials.csv',
                                 'industrial_materials_2020_reference.csv','physical_energy_budgets.csv')]]
    report=dict(policy='full_ration_matched_efficiency_2015_2020_v1',source_years=[2015,2020],
        coverage='GLEAM national animal/system full-ration kg DM/year with source product mass allocation (FCR proxy for coproducts). '
            'Reference year 2020 is the calibrated whole-ration inventory. No annual history is synthesized.',
        physical_conditions='Preserve signed national full-ration annual energy, protein, fibre and other nutrition conditions. '
            'source_DMI_reference is a certified baseline dry-matter proxy, not a measured physiological requirement.',
        holdings='A missing system classification or peer retains the verified domestic baseline. Background accounts do not carry product efficiency.',
        bounds='2020 source recipe and nutrient conditions for the same animals and products. Quantities may change in the market.',
        inputs_sha256={x.name:_hash(x) for x in inputs},levels=by_level)
    (output/'feed_efficiency_provenance.json').write_text(json.dumps(report,indent=2)+'\n')
    return table

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('bundle','dictionary','raw-dir','recipe','output'):parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    build_benchmarks(args.bundle,args.dictionary,args.raw_dir,args.recipe,args.output)
