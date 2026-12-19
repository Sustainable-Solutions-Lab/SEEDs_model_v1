"""Resolve shared downstream pools into disjoint observed material capacities.

Splitting does not increase a complete source pool. Feed quantities are taken
from the same independently closed SUA downstream leaf balances, after other
uses. Old generic recipe mass is a prior only; its allocation is audited.
Different species can then use different materials without duplicating supply.
"""
import numpy as np
import pandas as pd

TARGET_POOLS={'oilseed_cakes','cereal_milling_coproducts'}
MATERIALS={238:'soybean_meal',245:'groundnut_meal',253:'copra_meal',259:'palmkernel_cake',269:'sunflowerseed_meal',272:'rapeseed_meal',332:'cottonseed_meal',335:'linseed_meal',17:'bran',35:'rice_bran',37:'rice_bran_defatted',59:'maize_bran',61:'maize_germ_meal',846:'corn_gluten_feed'}
EXACT_RECIPE_CODES={x:k for k,x in MATERIALS.items() if k in {238,259,269,272,332}}


def rescale_basal_recipe_preserving_supplements(prior,supplement_materials):
    """Rescale active account food DM while retaining original supplement kg.

    Resource capacities are deliberately not inputs. Original supplement mass
    is a fixed source convention, with no nutrient credit for unknown blends.
    A target smaller than that fixed quantity is rejected rather than clipping
    the supplement or changing total intake. Zero/inactive accounts should be
    explicitly withdrawn by the caller before invoking this active-account API.
    """
    p=prior.copy();keys=['M49_Country_Code','livestock_commodity']
    if (~np.isfinite(p.annual_dm_kg)|p.annual_dm_kg.lt(0)).any():raise ValueError('Invalid original ingredient DM')
    if (~np.isfinite(p.annual_total_dmi_kg)|p.annual_total_dmi_kg.le(0)).any():raise ValueError('Active account needs positive finite target DMI')
    if p.groupby(keys).annual_total_dmi_kg.nunique().gt(1).any():raise ValueError('Inconsistent account target DMI')
    fixed=p.nutrient_material.isin(supplement_materials)
    p['_fixed']=p.annual_dm_kg.where(fixed,0.);p['_basal']=p.annual_dm_kg.where(~fixed,0.)
    F=p.groupby(keys)._fixed.transform('sum');B=p.groupby(keys)._basal.transform('sum');target=p.annual_total_dmi_kg
    if target.lt(F).any():raise ValueError('Target DMI is smaller than fixed original supplement mass')
    if ((B<=0)&target.gt(F)).any():raise ValueError('No original basal food to rescale')
    before=p.groupby(keys).annual_dm_kg.sum()
    multiplier=np.divide(target-F,B,out=np.zeros(len(p)),where=B.to_numpy()>0)
    p.loc[~fixed,'annual_dm_kg']*=multiplier[~fixed]
    audit=p.groupby(keys,as_index=False).agg(target_DM_kg=('annual_total_dmi_kg','first'),after_DM_kg=('annual_dm_kg','sum'),fixed_supplement_DM_kg=('_fixed','sum'),old_basal_DM_kg=('_basal','sum'))
    audit['before_DM_kg']=pd.MultiIndex.from_frame(audit[keys]).map(before.to_dict())
    if not np.allclose(audit.after_DM_kg,audit.target_DM_kg,rtol=1e-12,atol=1e-5):raise ValueError('Rescaled basal diet does not conserve target DMI')
    audit['policy']='original_supplement_kg_fixed_no_nutrient_credit;basal_only_rescaled_to_independent_total_DMI;no_capacity_input'
    return p.drop(columns=['_fixed','_basal']),audit


def rescale_recipe_to_independent_activity(prior, supplement_materials):
    """Scale demand with an independent account activity, never its supply cap.

    This explicitly named sensitivity retains original ingredient shares,
    including supplements. Historical supply quantities are not arguments and
    must remain unchanged downstream. Supplement blends receive no nutritional
    credit; adequacy of their quantity requires a separate composition review.
    """
    p=prior.copy();keys=['M49_Country_Code','livestock_commodity']
    if (~np.isfinite(p.annual_dm_kg)|p.annual_dm_kg.lt(0)).any():raise ValueError('Invalid original ingredient DM')
    if (~np.isfinite(p.annual_total_dmi_kg)|p.annual_total_dmi_kg.le(0)).any():raise ValueError('Active account needs positive finite target DMI')
    if p.groupby(keys).annual_total_dmi_kg.nunique().gt(1).any():raise ValueError('Inconsistent account target DMI')
    original=p.groupby(keys).annual_dm_kg.transform('sum')
    if original.le(0).any():raise ValueError('No original recipe to scale with activity')
    fixed=p.nutrient_material.isin(supplement_materials)
    p['_before']=p.annual_dm_kg;p['_supp_before']=p.annual_dm_kg.where(fixed,0.)
    p['annual_dm_kg']*=p.annual_total_dmi_kg/original
    p['_supp_after']=p.annual_dm_kg.where(fixed,0.)
    audit=p.groupby(keys,as_index=False).agg(target_DM_kg=('annual_total_dmi_kg','first'),before_DM_kg=('_before','sum'),after_DM_kg=('annual_dm_kg','sum'),before_supplement_DM_kg=('_supp_before','sum'),after_supplement_DM_kg=('_supp_after','sum'))
    if not np.allclose(audit.after_DM_kg,audit.target_DM_kg,rtol=1e-12,atol=1e-5):raise ValueError('Activity-scaled recipe does not conserve target DMI')
    audit['policy']='independent_activity_scaled_demand;original_supply_cap_unchanged;no_supplement_nutrient_credit;no_capacity_input'
    return p.drop(columns=['_before','_supp_before','_supp_after']),audit

def split_downstream_resources(capacities,prior,leaf_balances):
    """For ONE country, return new caps/prior, source audit and leaf identities.

    The caller must filter leaf_balances to the country. Unknown leaf caps are
    absent from eligible capacities and remain explicit in the returned audit.
    If no leaf records exist for a parent, its existing aggregate is retained
    with an explicit incomplete material-identity flag (never multiplied).
    """
    cap=capacities.copy();p=prior.copy();audit=[];identities={}
    if leaf_balances.duplicated(['Item Code']).any():raise ValueError('Duplicate downstream physical material')
    for parent in sorted(TARGET_POOLS):
        leaves=leaf_balances[leaf_balances.resource_pool.eq(parent)].copy()
        if leaves.empty:
            audit.append(dict(parent_pool=parent,policy='aggregate_retained_no_leaf_coverage',old_capacity_dm_kg=float(cap.loc[cap.pool.eq(parent),'capacity_dm_kg'].sum()) if cap.pool.eq(parent).any() else np.nan,new_known_capacity_dm_kg=np.nan))
            continue
        valid=leaves.usable.fillna(False).astype(bool)&pd.to_numeric(leaves.feed_cap_dm_kg,errors='coerce').ge(0)
        leaves['leaf_pool']='downstream_'+leaves['Item Code'].astype(int).astype(str)
        leaves['nutrient_material']=[MATERIALS.get(int(k),'oilseed_meal' if parent=='oilseed_cakes' else 'bran') for k in leaves['Item Code']]
        old=cap[cap.pool.eq(parent)]
        oldcap=float(old.capacity_dm_kg.iloc[0]) if len(old)==1 else np.nan
        known=float(leaves.loc[valid,'feed_cap_dm_kg'].sum())
        if valid.all() and np.isfinite(oldcap) and not np.isclose(oldcap,known,rtol=1e-8,atol=1e-4):raise ValueError('Complete material leaves disagree with original shared capacity')
        cap=cap[~cap.pool.eq(parent)].copy()
        for (_,r),usable in zip(leaves.iterrows(),valid):
            code=int(r['Item Code']);pool=r.leaf_pool;identities[pool]=(r.nutrient_material,'coproduct')
            if usable:cap=pd.concat([cap,pd.DataFrame([dict(pool=pool,capacity_dm_kg=float(r.feed_cap_dm_kg),source_id=str(r.source_id)+';exact_SUA_leaf='+str(code)+';rows='+str(r.source_rows)+';DM='+str(r.dm_parameter_source))])],ignore_index=True)
            audit.append(dict(parent_pool=parent,pool=pool,source_leaf_code=code,source_leaf_item=r.Item,nutrient_material=r.nutrient_material,policy='disjoint_observed_leaf_no_extra_capacity',capacity_known=bool(usable),capacity_dm_kg=float(r.feed_cap_dm_kg) if usable else np.nan,old_capacity_dm_kg=oldcap,new_known_capacity_dm_kg=known,complete_source_leaf_coverage=bool(valid.all()),nutrient_grade_policy='material_specific_source_grade' if code in MATERIALS else 'same_class_generic_quality_proxy_not_local_grade',source_id=r.source_id,source_rows=r.source_rows,dm_parameter_source=r.dm_parameter_source))
        oldprior=p[p.pool.eq(parent)].copy();p=p[~p.pool.eq(parent)].copy();new=[]
        weights=leaves.loc[valid&leaves.feed_cap_dm_kg.gt(0),['leaf_pool','nutrient_material','feed_cap_dm_kg']].copy()
        if weights.empty:
            # Only a numerical recipe prior is distributed when all recorded
            # source quantities are zero/unknown; this creates no eligibility.
            weights=leaves[['leaf_pool','nutrient_material']].copy();weights['feed_cap_dm_kg']=1.
        weights['weight']=weights.feed_cap_dm_kg/weights.feed_cap_dm_kg.sum()
        for _,r in oldprior.iterrows():
            exact=EXACT_RECIPE_CODES.get(r.nutrient_material)
            if exact is not None:
                q=r.to_dict();q['pool']='downstream_'+str(exact);q['source_item']=q['pool'];q['prior_material_resolution']='same_named_recipe_material_to_exact_SUA_leaf';new.append(q)
            else:
                for w in weights.itertuples():
                    q=r.to_dict();q['pool']=w.leaf_pool;q['source_item']=w.leaf_pool;q['nutrient_material']=w.nutrient_material;q['annual_dm_kg']=float(r.annual_dm_kg)*w.weight;q['prior_material_resolution']='generic_recipe_prior_partitioned_by_independent_available_leaf_DM_NOT_constraint';new.append(q)
        if new:
            revised=pd.DataFrame(new)
            if not np.isclose(oldprior.annual_dm_kg.sum(),revised.annual_dm_kg.sum(),rtol=1e-12,atol=1e-5):raise ValueError('Recipe DM changed during material identity split')
            p=pd.concat([p,revised],ignore_index=True)
    if cap.pool.duplicated().any():raise ValueError('Split material capacity duplicates a physical pool')
    return cap,p,pd.DataFrame(audit),identities
