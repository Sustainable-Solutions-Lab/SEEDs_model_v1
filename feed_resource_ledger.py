"""Feed resource ledgers with explicit source and calibration policies.

SUA downstream leaf accounts include imports, exports, stocks and competing
uses. They are fixed-reference resource caps, not processing yields multiplied
by all primary output. Crop residue bounds use the authors' exact formula and
preserve their country/crop provenance. Industrial supplements and food waste
use the user-authorized frozen 2020 reference, clearly separated from observed
independent capacities. Missing capacity in other classes stays missing.
"""
from config_paths import get_data_path
from pathlib import Path
import json, zipfile
import numpy as np
import pandas as pd
from pasture_luc_accounts import normalize_m49

USES=['Feed','Seed','Loss','Processed','Other uses (non-food)',
      'Food supply quantity (tonnes)','Tourist consumption','Residuals']


def historical_fixed_supply(sources: pd.DataFrame, source_sha256: str,
                            frozen: pd.DataFrame | None = None) -> pd.DataFrame:
    """Freeze baseline use once; subsequent rebuilds reuse that exact supply.

    This is a declared reference scenario, not a measurement of industrial
    capacity or total recoverable waste. Future demand never expands the cap.
    """
    from pasture_feed_contract import HISTORICAL_FIXED_KINDS, EXTERNAL_BOUNDARIES, validate_external_capacity
    keys=['M49_Country_Code','source_kind','source_item']
    if frozen is not None:
        out=frozen.copy()
        if not set(out.source_kind)<=HISTORICAL_FIXED_KINDS:
            raise ValueError('Historical supply policy is limited to supplements and food waste')
        if not out.capacity_basis.eq('historical_fixed_reference').all():
            raise ValueError('Frozen historical supply has an inconsistent basis')
    else:
        a=sources.loc[sources.source_kind.isin(HISTORICAL_FIXED_KINDS)].copy()
        if not pd.to_numeric(a.reference_year,errors='coerce').eq(2020).all():
            raise ValueError('Historical fixed supply must originate in the 2020 reference')
        amount=pd.to_numeric(a.annual_dm_kg,errors='coerce')
        if (~np.isfinite(amount)|amount.lt(0)).any():
            raise ValueError('Historical source quantity must be finite and nonnegative')
        if a.duplicated(keys+['livestock_commodity']).any():
            raise ValueError('Duplicate historical feed source accounts')
        a['annual_dm_kg']=amount
        out=a.groupby(keys,as_index=False).agg(
            historical_reference_dm_kg=('annual_dm_kg','sum'),
            historical_source_ids=('source_id',lambda v:';'.join(sorted(set(v.astype(str))))),
            historical_activity_count=('livestock_commodity','nunique'))
        out['exogenous_available_dm_kg']=out.historical_reference_dm_kg
        out['parent_commodity']='__exogenous__'
        out['available_dm_kg_per_t_output']=0.
        out['other_uses_dm_kg']=0.
        out['yield_kg_DM_ha']=np.nan
        out['reference_year']=2020
        out['source_id']='user_authorized_20261022_fixed_2020_reference;source_sha256='+source_sha256
        out['historical_source_sha256']=source_sha256
        out['capacity_basis']='historical_fixed_reference'
        out['supply_policy']='fixed_2020_quantity'
        out['capacity_valid']=True
        out['resource_boundary']=out.source_kind.map(EXTERNAL_BOUNDARIES)
        out['availability_basis_note']=(
            'User-authorized historical reference use, including declared model estimates; '
            'not independently measured capacity. Frozen country/material annual DM cap; '
            'no automatic expansion with future demand. Waste is the existing swill stream '
            'only, not an additional claim on food-loss or processing recovery.')
    out['M49_Country_Code']=out.M49_Country_Code.map(normalize_m49)
    if out.duplicated(keys).any():raise ValueError('Duplicate frozen historical supply pools')
    for row in out.itertuples(index=False):validate_external_capacity(row,require_ready=False)
    return out


def sua_balance(source, year=2020):
    d=source[source.Year.eq(year)&source.Unit.eq('t')].copy()
    key=['M49_Country_Code','Item Code','Item']
    if d.duplicated(key+['Element']).any():raise ValueError('Duplicate SUA country/item/element')
    d['Value']=pd.to_numeric(d.Value,errors='coerce')
    p=d.pivot(index=key,columns='Element',values='Value')
    cols=['Production','Import quantity','Export quantity','Stock Variation']+USES
    observed=p.reindex(columns=cols).notna()
    p=p.reindex(columns=cols).fillna(0.)
    # Modern normalized SUA stock variation is accumulation (+), withdrawal
    # (-). Test this convention against every complete account independently.
    p['supply_t']=p.Production+p['Import quantity']-p['Export quantity']-p['Stock Variation']
    p['uses_t']=p[USES].sum(axis=1)
    p['balance_residual_t']=p.supply_t-p.uses_t
    p['opposite_stock_sign_residual_t']=p.supply_t+2*p['Stock Variation']-p.uses_t
    p['feed_observed']=observed.Feed
    p['supply_element_observed']=observed[['Production','Import quantity','Export quantity']].any(axis=1)
    p['recorded_competing_uses_t']=p[USES[1:]].sum(axis=1)
    p['available_for_feed_t']=p.supply_t-p.recorded_competing_uses_t
    p['balance_rounding_tolerance_t']=1.+1e-8*p.uses_t.abs()
    p['balance_valid']=p.balance_residual_t.abs().le(p.balance_rounding_tolerance_t)
    p['feed_zero_implied_by_closed_balance']=~p.feed_observed & p.available_for_feed_t.abs().le(p.balance_rounding_tolerance_t)
    p['capacity_valid']=p.balance_valid&(p.feed_observed|p.feed_zero_implied_by_closed_balance)&p.Feed.ge(0)&p.available_for_feed_t.ge(-p.balance_rounding_tolerance_t)
    refs=d.groupby(key).source_row.agg(lambda v:';'.join(str(int(x)) for x in v))
    p['source_rows']=refs;p['reference_year']=year;p['source_id']='FAOSTAT_SUA_normalized_same_vintage'
    return p.reset_index()


def pool_definitions(items, parameters):
    """Mutually exclusive leaf sets. Generic recipes share one physical pool."""
    def codes(pattern):return set(items.loc[items.Item.str.contains(pattern,case=False,regex=True),'Item Code'].astype(int))
    # Oil cakes share a national pool: distinct named and generic recipe rows
    # cannot each claim a second copy of the same cake supply.
    cakes=codes(r'^Cake of |^Cake, oilseeds|^Cake, poppy')-{37,61}
    brans=codes(r'^Bran of (wheat|rice|barley|maize|rye|oats|millet|sorghum|buckwheat|fonio|triticale|mixed grain|cereals)')|{37,61,846}
    pools={'oilseed_cakes':cakes,'cereal_milling_coproducts':brans,
        'molasses':{165},'dried_whey':{900},'soybean_oil':{237},'rapeseed_oil':{271}}
    # Unrepresented pulses are leaf products outside Beans,dry. Do not assign
    # them to the Beans model commodity or include processed pulse derivatives.
    pools['other_pulses']={181,187,191,195,197,201,203,205,210,211}
    memberships=[code for ids in pools.values() for code in ids]
    if len(memberships)!=len(set(memberships)):raise ValueError('Overlapping downstream resource pools')
    mapping={x:'oilseed_cakes' for x in ['oilseed_meal','soybean_meal','rapeseed_meal','sunflowerseed_meal','cottonseed_meal','palmkernel_cake']}
    mapping.update(bran='cereal_milling_coproducts',dry_pb_grain_ind='cereal_milling_coproducts')
    # DM values below are explicit generic grade proxies from Govoni source
    # rows. Downstream SUA mass is already processed; never multiply it by an
    # extraction yield a second time.
    index=parameters.set_index('source_excel_row')
    dm={}
    sources={}
    grades={238:108,272:87,269:126,332:27,17:132,35:92,59:50,165:122,237:110,271:88}
    for pool,ids in pools.items():
        for item in ids:
            if item in grades:
                row=index.loc[grades[item]];dm[item]=float(row.dm_fraction);sources[item]=f'Govoni_source_row_{grades[item]}'
            elif pool=='other_pulses':dm[item]=.9;sources[item]='Sandstrom_RPR_pulses_dry_matter_generic_grade_proxy'
            elif pool in {'oilseed_cakes','cereal_milling_coproducts'}:
                rowno=108 if pool=='oilseed_cakes' else 132
                dm[item]=float(index.loc[rowno].dm_fraction);sources[item]=f'Govoni_source_row_{rowno}_explicit_same_class_DM_proxy'
            elif item==900:dm[item]=.97;sources[item]='INRA_CIRAD_AFZ_FAO_Feedipedia_node12893_sweet_dry_whey_mean_97pct'
            else:dm[item]=np.nan;sources[item]='dry_matter_parameter_required'
    return pools,mapping,dm,sources


def downstream_supply(balances, parameters):
    pools,mapping,dm,dm_sources=pool_definitions(balances[['Item Code','Item']].drop_duplicates(),parameters)
    item_pool={code:pool for pool,ids in pools.items() for code in ids}
    a=balances[balances['Item Code'].isin(item_pool)].copy()
    a['resource_pool']=a['Item Code'].map(item_pool);a['dm_fraction']=a['Item Code'].map(dm)
    a['dm_parameter_source']=a['Item Code'].map(dm_sources)
    # At most the smaller of recorded feed and independently reconstructed feed
    # availability. Negative residuals and absent feeds are not zero-capacity observations.
    a['feed_cap_dm_kg']=np.minimum(a.Feed,a.available_for_feed_t.clip(lower=0))*a.dm_fraction*1000
    a['usable']=a.capacity_valid & a.dm_fraction.gt(0) & a.dm_fraction.le(1)
    a.loc[~a.usable,'feed_cap_dm_kg']=np.nan
    records=[]
    for (c,pool),g in a.groupby(['M49_Country_Code','resource_pool']):
        valid=g.usable.all()
        cap=g.feed_cap_dm_kg.sum() if valid else np.nan
        kind='unrepresented_primary_feed' if pool=='other_pulses' else 'coproduct'
        records.append(dict(M49_Country_Code=c,source_kind=kind,source_item=pool,
            parent_commodity='__exogenous__',available_dm_kg_per_t_output=0.,
            exogenous_available_dm_kg=cap,other_uses_dm_kg=0.,yield_kg_DM_ha=np.nan,
            reference_year=2020,source_id='FAOSTAT_SUA_2020;Govoni_DM;leaf_rows='+str(';'.join(g.source_rows)),
            credit_boundary='excludes_bioenergy_feed_credit',capacity_basis='independent_source_quantity',
            coefficient_basis='fixed_downstream_reference_balance',
            resource_boundary='primary_leaf_outside_main_commodity_accounts' if kind!='coproduct' else 'downstream_processing_balance_fixed_reference',
            availability_basis_note='Primary processing remains in canonical food accounts; downstream material constrained once. No additional primary-feed or land charge. Incremental model bioenergy coproduct credit is separate and excluded.',
            capacity_valid=valid,source_leaf_codes=';'.join(str(int(x)) for x in g['Item Code'])))
    return pd.DataFrame(records),a,mapping


def residue_supply(qcl, rpr, *, missing_parameter_policy='strict'):
    """Author formula: primary tonnes * DM * RPR * UsedRes (Byproducts.R:50)."""
    p=qcl[qcl.Year.eq(2020)&qcl.Element.eq('Production')&qcl.Unit.eq('t')&qcl.Value.notna()].copy()
    if p.duplicated(['Area Code','Item Code']).any():raise ValueError('Duplicate primary crop observations')
    r=rpr.dropna(subset=['Area Code','Item Code']).copy()
    # Author table has South Sudan labelled as Sudan's FAO code 276. Bind
    # that explicit country name to the current official code (277), retaining
    # the numerical regional parameter; do not duplicate Sudan production.
    if 'Area' in p and 'AreaName' in r:
        codes=p[p.Area.eq('South Sudan')]['Area Code'].unique()
        if len(codes)==1:r.loc[r.AreaName.eq('South Sudan'),'Area Code']=codes[0]
    from feed_residue_parameters import complete_residue_parameters, POLICY
    r=complete_residue_parameters(p,r,policy=missing_parameter_policy)
    # The author file repeats identical numerical parameters for Sudan and
    # Palestine mapping variants. Do not add them as additional production.
    values=['RPR','Dry_matter','UsedRes']
    conflicts=r.groupby(['Area Code','Item Code'])[values].nunique().gt(1).any(axis=1)
    if conflicts.any():raise ValueError('Conflicting duplicate residue parameters')
    r=r.drop_duplicates(['Area Code','Item Code'])
    selected={44,89,94,56,79,75,27,71,83,97,15,203,176,181,191,195,201,187,197,211,125,414,417,420,156}
    if missing_parameter_policy == POLICY:
        selected.update({108,205,210})
    r=r[r['Item Code'].isin(selected)]
    a=p.merge(r,on=['Area Code','Item Code'],how='inner',suffixes=('_FAO','_parameter'),validate='one_to_one')
    a['M49_Country_Code']=a['Area Code (M49)'].map(normalize_m49)
    a['total_residue_dm_kg']=a.Value*1000*a.Dry_matter*a.RPR
    a['eligible_feed_residue_dm_kg']=a.total_residue_dm_kg*a.UsedRes
    a['not_allocated_to_feed_dm_kg']=a.total_residue_dm_kg-a.eligible_feed_residue_dm_kg
    a['capacity_basis']='documented_upper_bound'
    a['source_id']=a.parameter_source_id+';FAOSTAT_QCL_2020;quantity_times_DRY_times_RPR_times_UsedRes'
    return a


def bind_pools(sources, mapping, *, identity_columns=()):
    """Share physical supplies while optionally retaining nutrient identities."""
    a=sources.copy()
    if 'ingredient_before_resource_pool' in a:
        a['ingredient_before_resource_pool']=a.ingredient_before_resource_pool.fillna(a.source_item)
    else:a['ingredient_before_resource_pool']=a.source_item
    a['source_item']=a.source_item.map(mapping).fillna(a.source_item)
    key=['M49_Country_Code','livestock_commodity','source_kind','source_item']
    if any(name not in a or a[name].isna().any() for name in identity_columns):
        raise ValueError('Missing retained feed-material identity')
    key += [name for name in identity_columns if name not in key]
    records=[]
    for keys,g in a.groupby(key,sort=False):
        row=g.iloc[0].to_dict();row.update(zip(key,keys))
        for name in ['annual_dm_kg','dm_share']:row[name]=g[name].sum()
        row['ingredient_before_resource_pool']=';'.join(sorted({x for v in g.ingredient_before_resource_pool.astype(str) for x in v.split(';')}))
        for field in ('source_id','reference_note'):
            if field in g:row[field]=';'.join(sorted(set(g[field].dropna().astype(str))))
        row['reference_note']=str(row.get('reference_note',''))+'; Named and generic ingredients share one finite national material pool; ingredient ratios remain source priors, not independent supplies'
        records.append(row)
    return pd.DataFrame(records)


def split_pulses(sources,profiles,balances,dictionary):
    """Partition the whole Pulses ingredient; neither subset equals the whole.

    The observed SUA feed mix is a composition proxy. Its bean share enters
    the model's Beans,dry commodity and the residual has a separate scope.
    """
    key=['M49_Country_Code','livestock_commodity']
    bean=dictionary[dictionary.Item_Production_Map.eq('Beans, dry')][['Item_Emis','DM_coef']].dropna().drop_duplicates()
    if len(bean)!=1:raise ValueError('Need one exact Beans,dry production/DM mapping')
    commodity=str(bean.iloc[0].Item_Emis);dm=float(bean.iloc[0].DM_coef)
    if not 0<dm<=1:raise ValueError('Invalid dictionary bean DM fraction')
    pulse_codes={176,181,187,191,195,197,201,203,205,210,211}
    b=balances[balances['Item Code'].isin(pulse_codes)&balances.M49_Country_Code.isin(sources.M49_Country_Code.unique())].copy()
    b['feed_dm']=b.Feed.clip(lower=0)*np.where(b['Item Code'].eq(176),dm,.9)
    total=b.groupby('M49_Country_Code').feed_dm.sum()
    beans=b[b['Item Code'].eq(176)].groupby('M49_Country_Code').feed_dm.sum()
    if not total.sum()>0:raise ValueError('No independent pulse-feed mixture evidence')
    global_share=beans.sum()/total.sum();rows=[];added=[];audit=[]
    for row in sources.to_dict('records'):
        if row['source_item']!='pulses':rows.append(row);continue
        c=row['M49_Country_Code'];own=total.get(c,0.)>0
        share=float(beans.get(c,0.)/total[c]) if own else float(global_share)
        method='country_SUA_feed_leaf_mix' if own else 'global_SUA_feed_leaf_mix_proxy'
        for material,fraction,kind in [('beans_dry',share,'commodity_feed'),('other_pulses',1-share,'unrepresented_primary_feed')]:
            if fraction<=0:continue
            r=dict(row);r.update(source_item=material,source_kind=kind,annual_dm_kg=row['annual_dm_kg']*fraction,dm_share=row['dm_share']*fraction)
            r['source_id']=str(r['source_id'])+';FAOSTAT_SUA_2020_pulse_partition;'+method
            r['reference_note']=str(r.get('reference_note',''))+'; Whole Pulses split into Beans,dry and remaining pulse leaves; reported feed mix is an explicit composition proxy'
            r['mapping_requirement']='named_primary_commodity_bound_to_dictionary_DM' if kind=='commodity_feed' else 'remaining_primary_pulse_leaves_require_independent_resource_and_land_account'
            rows.append(r)
            if kind=='commodity_feed':
                m=dict(r);m.update(feed_commodity=commodity,dm_fraction=dm,annual_raw_commodity_t=r['annual_dm_kg']/dm/1000);added.append(m)
        audit.append({**{k:row[k] for k in key},'original_pulses_dm_kg':row['annual_dm_kg'],'beans_dm_kg':row['annual_dm_kg']*share,
            'other_pulses_dm_kg':row['annual_dm_kg']*(1-share),'bean_fraction':share,'method':method})
    result=pd.DataFrame(rows)
    profiles=pd.concat([profiles,pd.DataFrame(added)],ignore_index=True)
    if profiles.duplicated(key+['feed_commodity']).any():raise ValueError('Duplicate commodity profiles after pulse partition')
    profiles['dm_share']=profiles.annual_dm_kg/profiles.groupby(key).annual_dm_kg.transform('sum')
    grain=result[result.source_kind.eq('commodity_feed')].groupby(key).annual_dm_kg.sum()
    got=profiles.groupby(key).annual_dm_kg.sum()
    if not np.allclose(got.reindex(grain.index),grain,rtol=1e-10,atol=.001):raise ValueError('Pulse partition broke primary commodity feed closure')
    return result,profiles,pd.DataFrame(audit)


def bind_residue_sources(sources,residue,cereal_bounds,product_map=None,*,identity_columns=()):
    """Split generic recipes among independently available crop pools once.

    Crop composition is an explicit availability-weighted estimate. Demand is
    never used to increase a pool. Cereal feed+bedding is only an upper bound;
    use the smaller author estimate and national cereal upper bound.
    """
    r=residue.copy();r['source_pool']='residue_'+r['Item Code'].astype(int).astype(str)
    cereals={15,27,44,56,71,75,79,83,89,94,97,108}
    r['cereal']=r['Item Code'].isin(cereals)
    cap=cereal_bounds.dropna(subset=['M49_Country_Code']).set_index('M49_Country_Code').feed_and_bedding_t_DM*1000
    totals=r[r.cereal].groupby('M49_Country_Code').eligible_feed_residue_dm_kg.sum()
    ratios=(cap/totals).clip(upper=1)
    r['cereal_bound_multiplier']=r.M49_Country_Code.map(ratios).fillna(1.)
    r.loc[~r.cereal,'cereal_bound_multiplier']=1.
    r['feed_cap_dm_kg']=r.eligible_feed_residue_dm_kg*r.cereal_bound_multiplier
    # Repeated named and generic recipe ingredients bind to the SAME pool.
    specific={'barley_straw':{44},'wheat_straw':{15},'sugarcane_tops':{156},
        'pulses_straw':{176,181,187,191,195,197,201,203,205,210,211}}
    # Named straw has a narrower compatibility set than generic residues.
    # Reserve those claims before choosing the generic, unobserved crop mix.
    # Otherwise generic residues consume a second share of the named crop even
    # when compatible residual supply remains unused elsewhere in the country.
    residue_need=sources[sources.source_kind.eq('crop_residue')].groupby(
        ['M49_Country_Code','source_item']).annual_dm_kg.sum()
    weights={};generic_methods={}
    for c,crops in r[r.feed_cap_dm_kg.gt(0)].groupby('M49_Country_Code'):
        caps=crops.set_index('source_pool').feed_cap_dm_kg
        claimed=pd.Series(0.,index=caps.index)
        for item,codes in specific.items():
            subset=crops[crops['Item Code'].isin(codes)].set_index('source_pool').feed_cap_dm_kg
            if subset.empty:continue
            fractions=subset/subset.sum()
            weights[c,item]=fractions
            claimed.loc[fractions.index]+=fractions*float(residue_need.get((c,item),0.))
        residual=(caps-claimed).clip(lower=0)
        if residual.sum()>0:
            weights[c,'__generic__']=residual[residual.gt(0)]/residual.sum()
            generic_methods[c]='remaining_national_crop_capacity_after_named_claims'
        else:
            weights[c,'__generic__']=caps/caps.sum()
            generic_methods[c]='no_unclaimed_capacity_original_mix_retained_with_shortfall'
    # An observed zero is a known finite resource, not a missing source.
    # Bind exact single-crop ingredients even when their documented cap is
    # zero, so the audit reports the positive shortfall rather than a null.
    for c,crops in r.groupby('M49_Country_Code'):
        for item,codes in specific.items():
            if len(codes) != 1 or (c,item) in weights:
                continue
            subset=crops[crops['Item Code'].isin(codes)]
            if len(subset) == 1 and subset.feed_cap_dm_kg.iloc[0] == 0:
                weights[c,item]=pd.Series([1.],index=subset.source_pool)
    rows=[]
    for row in sources.to_dict('records'):
        if row['source_kind']!='crop_residue':rows.append(row);continue
        c=row['M49_Country_Code'];item=row['source_item']
        fractions=weights.get((c,item if item in specific else '__generic__'))
        if fractions is None:rows.append(row);continue
        method='named_crop_compatibility_preserved' if item in specific else generic_methods[c]
        for pool,fraction in fractions.items():
            v=dict(row)
            v['ingredient_before_resource_pool']=item;v['source_item']=pool
            v['annual_dm_kg']*=fraction;v['dm_share']*=fraction
            v['reference_note']=str(v.get('reference_note',''))+'; Residue allocation: '+method
            rows.append(v)
    a=bind_pools(pd.DataFrame(rows),{},identity_columns=identity_columns)
    parents=r.Item_FAO.map(product_map or {}).fillna('__exogenous__')
    supply=pd.DataFrame(dict(M49_Country_Code=r.M49_Country_Code,source_kind='crop_residue',source_item=r.source_pool,
        parent_commodity=parents,available_dm_kg_per_t_output=0.,exogenous_available_dm_kg=r.feed_cap_dm_kg,
        other_uses_dm_kg=0.,yield_kg_DM_ha=np.nan,reference_year=2020,source_id=r.source_id,
        capacity_basis='documented_upper_bound',capacity_valid=True,source_leaf_codes=r['Item Code'],
        availability_basis_note='Fixed 2020 author crop-use bound, additionally bounded by Smerald national cereal feed+bedding where available; bedding is not assumed edible, so this is an upper bound'))
    return a,supply,r


def outside_g_supply(sources, spatial):
    a=bind_pools(sources,{'browse_outside_FAO_G':'outside_G_forage','herbaceous_forage_outside_FAO_G':'outside_G_forage'})
    r=spatial.dropna(subset=['M49_Country_Code']).copy()
    supply=pd.DataFrame(dict(M49_Country_Code=r.M49_Country_Code,source_kind='nonpasture_grazing',source_item='outside_G_forage',
        parent_commodity='__exogenous__',available_dm_kg_per_t_output=0.,exogenous_available_dm_kg=r.wooded_outside_G_DM_kg,
        other_uses_dm_kg=0.,yield_kg_DM_ha=np.nan,reference_year=2020,
        source_id='LUIcube2020_GL_owlgrazing;source_FAO_G_spatial_partition',capacity_basis='independent_source_quantity',
        capacity_valid=True,resource_boundary='outside_FAO_G_fixed_land_cover',
        availability_basis_note='One shared browse/herbaceous pool, no extra permanent-pasture area. Valid only with source land cover held fixed; dynamic LUC coupling must be checked separately.'))
    return a,supply


def forage_supply(sources,yields,trade,spatial):
    """Fixed-origin reference: imports satisfy feed without domestic hectares.

    Exports are conservatively assigned domestic production; possible reexports
    and unused imports remain explicit. Missing trade is a scenario assumption,
    never a reported zero. The aggregate domestic harvest cap is independent.
    """
    need=sources[sources.source_kind.eq('cultivated_forage')].groupby(
        ['M49_Country_Code','source_item'],as_index=False).annual_dm_kg.sum()
    out=need.merge(yields[['M49_Country_Code','source_item','yield_kg_DM_ha','source_id']],
        on=['M49_Country_Code','source_item'],how='left',validate='one_to_one')
    t=trade.copy();t['M49_Country_Code']=t.M49_Country_Code.map(normalize_m49)
    fractions={636:.35,641:.35,647:.161,649:.161,651:.35,655:.161,857:.9,859:.9,862:.9}
    t['dm']=t['Item Code'].map(fractions)
    if (t.dm.isna() & pd.to_numeric(t.Y2020,errors='coerce').gt(0)).any():
        raise ValueError('Positive reference-year trade forage needs an explicit DM definition')
    t['dm_basis']='Eurostat_G2100_G3000_65pct_humidity_for_silage;Feedipedia_node11842_root_16.1pct_proxy;USDA_AMS_5017-1_dry_hay_90pct'
    t.loc[t['Item Code'].eq(651),'dm_basis']='Unspecified_other_forage_mix: explicit_fresh_silage_35pct_DM_reference_scenario; composition_not_observed; range_10_to_90pct'
    t['dm_kg']=pd.to_numeric(t.Y2020,errors='coerce')*1000*t.dm
    t.loc[pd.to_numeric(t.Y2020,errors='coerce').eq(0),'dm_kg']=0.
    t['target']=np.where(t['Item Code'].isin([641,862]),'alfalfa',np.where(t['Item Code'].eq(647),'fodder_beet',
        np.where(t['Item Code'].eq(636),'legumes_and_silage','other_forage')))
    space=spatial.set_index('M49_Country_Code')
    cap=space.effective_feed_dm_kg
    # A traded forage can be absent from the domestic livestock recipe. Its
    # exports still use domestic hectares under the declared origin policy.
    present=set(zip(out.M49_Country_Code,out.source_item))
    exports=t[t.Element.eq('Export Quantity')&t.dm_kg.gt(0)&t.M49_Country_Code.isin(space.index)]
    extra=[]
    for (c,item),g in exports.groupby(['M49_Country_Code','target']):
        if (c,item) in present:continue
        if item=='other_forage' and out.M49_Country_Code.eq(c).any():continue
        y=space.loc[c].get('effective_yield_kg_DM_ha',np.nan)
        if not np.isfinite(y) or y<=0:
            existing=out.loc[out.M49_Country_Code.eq(c),'yield_kg_DM_ha']
            y=existing[existing.gt(0)].median()
        if not np.isfinite(y) or y<=0:
            raise ValueError(f'Exported forage needs an explicit domestic yield: {c}/{item}')
        extra.append(dict(M49_Country_Code=c,source_item=item,annual_dm_kg=0.,yield_kg_DM_ha=y,
            source_id='export_only_forage;declared_same_country_FODD_yield_proxy',
            reference_note='No local recipe demand. Exports retain domestic land responsibility; yield is a declared country forage proxy.'))
    if extra:out=pd.concat([out,pd.DataFrame(extra)],ignore_index=True)
    for c,g in out.groupby('M49_Country_Code'):
        total=g.annual_dm_kg.sum()
        for i,row in g.iterrows():
            targeted=t[t.M49_Country_Code.eq(c)&t.target.eq(row.source_item)]
            generic=t[t.M49_Country_Code.eq(c)&t.target.eq('other_forage')]
            share=row.annual_dm_kg/total if total>0 else float(row.source_item=='other_forage')
            if row.source_item=='other_forage':targeted=targeted.iloc[:0] # generic trade counted once
            imports=targeted.loc[targeted.Element.eq('Import Quantity'),'dm_kg'].sum(min_count=1)
            exports=targeted.loc[targeted.Element.eq('Export Quantity'),'dm_kg'].sum(min_count=1)
            gi=generic.loc[generic.Element.eq('Import Quantity'),'dm_kg'].sum(min_count=1)
            ge=generic.loc[generic.Element.eq('Export Quantity'),'dm_kg'].sum(min_count=1)
            known=any(pd.notna(x) for x in (imports,exports,gi,ge))
            imports=(0 if pd.isna(imports) else imports)+(0 if pd.isna(gi) else gi*share)
            exports=(0 if pd.isna(exports) else exports)+(0 if pd.isna(ge) else ge*share)
            used=min(imports,row.annual_dm_kg)
            out.loc[i,'imports_dm_kg']=imports;out.loc[i,'exports_dm_kg']=exports
            out.loc[i,'unassigned_imports_dm_kg']=imports-used
            out.loc[i,'domestic_feed_fraction']=1-used/row.annual_dm_kg if row.annual_dm_kg>0 else 1.
            out.loc[i,'trade_status']='observed_trade_with_declared_moisture_and_crop_mix' if known else 'no_observed_trade_reference_zero_trade_scenario_not_observation'
            out.loc[i,'domestic_feed_dm_kg']=row.annual_dm_kg-used
            out.loc[i,'domestic_reference_area_ha']=(row.annual_dm_kg-used+exports)/row.yield_kg_DM_ha
            used_rows=pd.concat([targeted,generic if share>0 else generic.iloc[:0]])
            out.loc[i,'trade_source_id']='FAOSTAT_Trade_CropsLivestock_archived_2020_leaf_items;'+str(';'.join(used_rows.source_row.astype(str)))
        country=out.loc[g.index]
        domestic_need=float(country.domestic_feed_dm_kg.sum())
        total_exports=float(country.exports_dm_kg.sum())
        domestic_cap=float(cap.get(c,np.nan))
        if not np.isfinite(domestic_cap) or domestic_cap<0:
            raise ValueError(f'Domestic forage capacity is missing or invalid: {c}')
        # Reserve fixed exports once, then allocate the remaining crop-mix
        # capacity to domestic feed. Import-heavy recipes cannot consume a
        # second share of domestic land/capacity just because their total DM
        # demand is large.
        feed_cap=max(0.,domestic_cap-total_exports)
        fraction=country.domestic_feed_dm_kg/domestic_need if domestic_need>0 else country.domestic_feed_dm_kg*0
        out.loc[g.index,'exogenous_available_dm_kg']=feed_cap*fraction+country.imports_dm_kg
        export_fraction=country.exports_dm_kg/total_exports if total_exports>0 else country.exports_dm_kg*0
        out.loc[g.index,'reference_export_shortfall_dm_kg']=max(0.,total_exports-domestic_cap)*export_fraction
        out.loc[g.index,'allocated_domestic_capacity_dm_kg']=feed_cap*fraction+min(total_exports,domestic_cap)*export_fraction
        out.loc[g.index,'country_unallocated_domestic_capacity_dm_kg']=max(0.,domestic_cap-float(out.loc[g.index,'allocated_domestic_capacity_dm_kg'].sum()))
    out['source_kind']='cultivated_forage';out['parent_commodity']='__dedicated_forage__'
    out['available_dm_kg_per_t_output']=0.;out['other_uses_dm_kg']=0.;out['reference_year']=2020
    out['capacity_basis']='independent_source_quantity';out['capacity_valid']=out.yield_kg_DM_ha.gt(0)
    out['availability_basis_note']='Domestic LUIcube FODD resource reserves fixed exports, then allocates remaining capacity among domestic feed claims; imports excluded from domestic feed hectares. Export-only crops retain land responsibility. Missing trade is a scenario, not an observation.'
    return out,t


def audit_capacity(sources,supply):
    key=['M49_Country_Code','source_kind','source_item']
    need=sources.groupby(key,as_index=False).annual_dm_kg.sum()
    caps=supply.groupby(key,as_index=False).exogenous_available_dm_kg.sum(min_count=1)
    a=need.merge(caps,on=key,how='left',validate='one_to_one')
    a['capacity_missing']=a.exogenous_available_dm_kg.isna()
    a['shortfall_dm_kg']=(a.annual_dm_kg-a.exogenous_available_dm_kg).clip(lower=0)
    a['passes']=~a.capacity_missing & a.shortfall_dm_kg.le(.001+1e-9*a.annual_dm_kg)
    return a


def prepare(bundle, qcl_zip, sandstrom_zip, sources, output, spatial=None, forage_yields=None, forage_trade=None,commodity_feed=None,historical_supply=None,*,residue_parameter_policy='strict'):
    bundle,output=Path(bundle),Path(output);output.mkdir(parents=True,exist_ok=True)
    from dmi_reference import file_hash
    s=pd.read_csv(sources);raw=pd.read_csv(bundle/'supplemental/faostat_scl_utilization_2015_2020.csv',low_memory=False)
    history_path=Path(historical_supply) if historical_supply is not None else bundle/'supplemental/historical_fixed_supply_2020.csv'
    if historical_supply is not None and not history_path.is_file():raise FileNotFoundError(history_path)
    frozen=pd.read_csv(history_path) if history_path.is_file() else None
    history=historical_fixed_supply(s,file_hash(sources),frozen)
    history.to_csv(output/'historical_fixed_supply_2020.csv',index=False)
    balances=sua_balance(raw);balances.to_csv(output/'SUA_leaf_resource_balance_2020.csv',index=False)
    from config_paths import get_src_base
    dictionary=pd.read_excel(Path(get_data_path('dict_v3_path')),sheet_name='Emis_item')
    if commodity_feed is not None:
        s,profiles,partition=split_pulses(s,pd.read_csv(commodity_feed),balances,dictionary)
        profiles.to_csv(output/'commodity_feed.csv',index=False)
        profiles.groupby(['M49_Country_Code','feed_commodity'],as_index=False)[['annual_dm_kg','annual_raw_commodity_t']].sum().to_csv(output/'commodity_feed_reference_2020.csv',index=False)
        partition.to_csv(output/'pulses_partition_audit.csv',index=False)
    sup,detail,mapping=downstream_supply(balances,pd.read_csv(bundle/'supplemental/govoni_feed_material_parameters.csv'))
    detail.to_csv(output/'downstream_leaf_resources_2020.csv',index=False)
    resolved=bind_pools(s,mapping)
    z=zipfile.ZipFile(qcl_zip);member=next(n for n in z.namelist() if n.endswith('.csv') and 'Normalized' in n)
    crops=[]
    for chunk in pd.read_csv(z.open(member),chunksize=300000,low_memory=False):
        part=chunk.loc[chunk.Year.eq(2020)&chunk.Element.eq('Production')&chunk.Unit.eq('t')].copy()
        part['source_row']=part.index+2;crops.append(part)
    z2=zipfile.ZipFile(sandstrom_zip)
    residue=residue_supply(pd.concat(crops,ignore_index=True),pd.read_csv(z2.open('Data/RPR_updated_long.csv'),encoding='latin1'),missing_parameter_policy=residue_parameter_policy)
    from config_paths import get_src_base
    dictionary=dictionary[['Item_Emis','Item_Production_Map']].dropna().drop_duplicates()
    counts=dictionary.groupby('Item_Production_Map').Item_Emis.nunique()
    unique=dictionary[dictionary.Item_Production_Map.isin(counts[counts.eq(1)].index)]
    product_map=unique.set_index('Item_Production_Map').Item_Emis.to_dict()
    resolved,rsup,residue=bind_residue_sources(resolved,residue,pd.read_csv(bundle/'supplemental/residue_use_2020_country.csv'),product_map)
    sup=pd.concat([sup,rsup,history],ignore_index=True)
    if spatial is not None:
        resolved,gsup=outside_g_supply(resolved,pd.read_csv(spatial));sup=pd.concat([sup,gsup],ignore_index=True)
        if forage_yields is not None and forage_trade is not None:
            fsup,ft=forage_supply(resolved,pd.read_csv(forage_yields),pd.read_csv(forage_trade),pd.read_csv(spatial))
            sup=pd.concat([sup,fsup],ignore_index=True)
            fsup.to_csv(output/'forage_domestic_import_export_ledger.csv',index=False)
            ft.to_csv(output/'forage_trade_source_observations.csv',index=False)
            countries=set(pd.read_csv(spatial).M49_Country_Code.dropna())
            observed=ft[ft.M49_Country_Code.isin(countries)].groupby(['M49_Country_Code','Element']).dm_kg.sum().unstack(fill_value=0)
            assigned=fsup.groupby('M49_Country_Code')[['imports_dm_kg','exports_dm_kg']].sum()
            trade_audit=observed.join(assigned,how='outer').fillna(0)
            trade_audit['export_unassigned_dm_kg']=trade_audit.get('Export Quantity',0)-trade_audit.exports_dm_kg
            trade_audit['import_outside_current_recipe_dm_kg']=trade_audit.get('Import Quantity',0)-trade_audit.imports_dm_kg
            if (trade_audit.export_unassigned_dm_kg.abs()>(.001+1e-9*trade_audit.exports_dm_kg)).any():
                raise ValueError('Forage exports lost or duplicated during source allocation')
            if (trade_audit.import_outside_current_recipe_dm_kg<-(.001+1e-9*trade_audit.imports_dm_kg)).any():
                raise ValueError('Forage imports counted more than once')
            trade_audit['unassigned_import_policy']='retained_in_trade_ledger_not_assumed_consumed_by_incompatible_recipe'
            trade_audit.to_csv(output/'forage_trade_reconciliation_2020.csv')
    residue.to_csv(output/'crop_residue_author_bounds_2020.csv',index=False)
    resolved.to_csv(output/'feed_sources_resource_pools.csv',index=False)
    sup.to_csv(output/'nonmarket_supply_independent.csv',index=False)
    sup.to_csv(output/'nonmarket_supply.csv',index=False)
    audit=audit_capacity(resolved,sup);audit.to_csv(output/'resource_capacity_audit.csv',index=False)
    summary={'source_balance_rows':len(balances),'source_balance_valid':int(balances.balance_valid.sum()),
        'source_opposite_stock_sign_median_abs_residual_t':float(balances.opposite_stock_sign_residual_t.abs().median()),
        'source_stock_accumulation_sign_median_abs_residual_t':float(balances.balance_residual_t.abs().median()),
        'reference_supply_pools':len(sup),'valid_supply_pools':int(sup.capacity_valid.sum()),
        'historical_fixed_supply_pools':len(history),
        'historical_fixed_supply_dm_kg':history.groupby('source_kind').historical_reference_dm_kg.sum().to_dict(),
        'historical_fixed_supply_policy':'fixed_2020_quantity_user_authorized_20261022',
        'historical_fixed_supply_reused':frozen is not None,
        'resource_audit_counts':audit.groupby('source_kind').agg(pools=('passes','size'),passes=('passes','sum'),missing=('capacity_missing','sum')).to_dict('index'),
        'residue_bounds':len(residue),'full_resource_closure':False}
    inputs=[bundle/'supplemental/faostat_scl_utilization_2015_2020.csv',
        bundle/'supplemental/govoni_feed_material_parameters.csv',bundle/'supplemental/residue_use_2020_country.csv',
        qcl_zip,sandstrom_zip,Path(get_data_path('dict_v3_path')),sources,spatial,forage_yields,forage_trade,commodity_feed,
        history_path if frozen is not None else None,
        Path(__file__).with_name('feed_residue_parameters.py')]
    summary['source_hashes']={str(Path(p).resolve()):file_hash(p) for p in inputs if p is not None}
    summary['implementation_sha256']=file_hash(__file__)
    summary['residue_parameter_policy']=residue_parameter_policy
    summary['residue_parameter_implementation_sha256']=file_hash(Path(__file__).with_name('feed_residue_parameters.py'))
    (output/'resource_validation.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    return summary
