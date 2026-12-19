"""Territorial land responsibilities for feed outside the market crop nodes.

Reported statistics remain untouched. Derived land calibration is explicit,
and feed on existing cover cannot be maintained by planting replacement forest.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from pasture_luc_accounts import normalize_m49

ORIGIN_COLUMNS=['M49_Country_Code','source_kind','source_item','land_class','area_ha',
    'area_per_kg_DM','account_policy','reference_year','source_id','definition_status']
PULSES_LAND_POLICY = 'included_in_crop_production_area'


def balance_land_reference(land: pd.DataFrame, observations: pd.DataFrame):
    """Minimum proportional contraction when reported C+G+F exceeds land area.

    Preserve the reported composition; do not assign all inconsistency to forest
    or create negative 'other land'. This is a calibration, not an observation.
    """
    out=land.copy();cols=['cropland_ha','grassland_ha','forest_ha']
    ref=observations[observations.Year.eq(2020)&observations.Item.eq('Land area')].copy()
    ref['M49_Country_Code']=ref.M49_Country_Code.map(normalize_m49)
    if ref.M49_Country_Code.duplicated().any():raise ValueError('Duplicate national land-area references')
    out['land_area_ha']=out.M49_Country_Code.map(ref.set_index('M49_Country_Code').area_ha)
    if (~np.isfinite(out.land_area_ha)|out.land_area_ha.le(0)).any():raise ValueError('Missing national land area')
    total=out[cols].sum(axis=1)
    factor=np.minimum(1.,out.land_area_ha/total.where(total.gt(0))).fillna(1.)
    rows=[]
    for col in cols:
        out['reported_'+col]=out[col]
        out[col]=out[col]*factor
        for i in out.index[factor.lt(1-1e-12)]:
            rows.append(dict(M49_Country_Code=out.at[i,'M49_Country_Code'],field=col,
                reported_ha=out.at[i,'reported_'+col],calibrated_ha=out.at[i,col],
                adjustment_ha=out.at[i,col]-out.at[i,'reported_'+col],factor=float(factor.loc[i]),
                method='proportional_CGF_contraction_to_national_land_area',
                source_id=str(out.at[i,'source_id'])+';FAOSTAT_Land_area_2020',
                source_is_observation=False))
    out['reference_land_scale']=factor
    out['other_land_ha']=(out.land_area_ha-out[cols].sum(axis=1)).clip(lower=0)
    assert np.allclose(out[cols].sum(axis=1)+out.other_land_ha,out.land_area_ha,rtol=1e-12,atol=1e-5)
    changed=factor.lt(1-1e-12)
    out.loc[changed,'source_id']=out.loc[changed,'source_id'].astype(str)+';explicit_proportional_reference_calibration_20261022'
    return out,pd.DataFrame(rows)


def prepare_origin_accounts(land: pd.DataFrame, supply: pd.DataFrame,
                            pasture: pd.DataFrame, pulse_area: pd.DataFrame | None = None):
    """Retain optional pulse-area provenance and account for browse cover.

    Other pulses are included in production-based cropland calibration and
    receive no separate fixed land reservation. F/O attribution uses maximum
    feasible forest overlap as an explicit conservative national scenario.
    """
    stock=land.set_index('M49_Country_Code');p=pasture.set_index('M49_Country_Code')
    pulse=None if pulse_area is None else pulse_area.set_index('M49_Country_Code')
    if pulse is not None and (pulse.index.has_duplicates or
            (~np.isfinite(pulse.physical_area_ha)|pulse.physical_area_ha.lt(0)).any()):
        raise ValueError('Invalid optional other-pulse reference area')
    out=supply.copy();rows=[];audit=[]
    for c,l in stock.iterrows():
        scale=float(l.get('reference_land_scale',1.))
        if pulse is not None and c in pulse.index:
            raw=float(pulse.at[c,'physical_area_ha'])
            reference_area=raw*scale
            if reference_area>l.cropland_ha+max(1e-4,l.cropland_ha*1e-8):
                raise ValueError(f'Other-pulse reference area exceeds national cropland: {c}')
            rows.append(dict(M49_Country_Code=c,source_kind='unrepresented_primary_feed',source_item='other_pulses',
                land_class='C',area_ha=reference_area,area_per_kg_DM=0.,account_policy=PULSES_LAND_POLICY,
                reference_year=2020,source_id=str(pulse.loc[c].get('area_source_id','Matej2025_LUIcube_CL_OPUL_physical_area_2020'))+';FAOSTAT_land_calibration',
                definition_status=str(pulse.loc[c].get('area_definition','declared_territorial_area_reference')),reference_area_before_boundary_scale_ha=raw,
                reference_land_scale=scale,land_attribution='included_in_production_cropland_no_separate_reservation'))
        selected=out.M49_Country_Code.eq(c)&out.source_kind.eq('unrepresented_primary_feed')&out.source_item.eq('other_pulses')
        out.loc[selected,'resource_land_status']=PULSES_LAND_POLICY
        selected=out.M49_Country_Code.eq(c)&out.source_kind.eq('nonpasture_grazing')
        if not selected.any():continue
        if selected.sum()!=1:raise ValueError('Outside-G sources must use one shared national cover pool')
        idx=out.index[selected][0];cap=float(out.at[idx,'exogenous_available_dm_kg'])
        original=max(0.,float(p.loc[c,'wooded_source_area_ha'])-float(p.loc[c,'wooded_inside_G_area_ha']))
        eligible=original*scale
        physical_max=float(l.forest_ha+l.other_land_ha)
        retained=min(eligible,physical_max)
        boundary_scale=retained/original if original>0 else 0.
        bounded_cap=cap*boundary_scale
        out.at[idx,'exogenous_available_dm_kg']=bounded_cap
        out.at[idx,'resource_land_status']='existing_F_O_cover_linked_to_gross_conversion'
        active_area=retained if bounded_cap>0 else 0.
        f_area=min(active_area,float(l.forest_ha));o_area=active_area-f_area
        audit.append(dict(M49_Country_Code=c,source_area_before_ha=original,source_area_after_ha=retained,
            source_capacity_before_dm_kg=cap,source_capacity_after_dm_kg=bounded_cap,boundary_scale=boundary_scale,
            forest_overlap_lower_ha=max(0.,retained-float(l.other_land_ha)),forest_overlap_upper_ha=f_area,
            method='maximum_feasible_forest_overlap_national_conservative_reference',
            note='F/O split is an explicit national allocation assumption, not a measured parcel-level intersection.'))
        for cls,value in [('F',f_area),('O',o_area)]:
            rows.append(dict(M49_Country_Code=c,source_kind='nonpasture_grazing',source_item=out.at[idx,'source_item'],
                land_class=cls,area_ha=value,area_per_kg_DM=value/bounded_cap if bounded_cap>0 else 0.,
                account_policy='existing_cover_per_DM',reference_year=2020,
                source_id='LUIcube2020_outside_FAO_G;FAOSTAT_national_land;conservative_maximum_forest_overlap',
                definition_status='declared_existing_cover_reference' if bounded_cap>0 or retained==0 else 'zero_capacity_positive_source_area',
                reference_capacity_dm_kg=bounded_cap,reference_land_scale=scale,
                land_attribution='existing_cover_only_no_credit_for_new_forest'))
    origins=pd.DataFrame(rows) if rows else pd.DataFrame({
        col:pd.Series(dtype=float if col in {'area_ha','area_per_kg_DM','reference_year'} else str)
        for col in ORIGIN_COLUMNS})
    return origins,out,pd.DataFrame(audit)


def validate_origin_accounts(origins: pd.DataFrame, land: pd.DataFrame) -> None:
    if not set(ORIGIN_COLUMNS)<=set(origins):raise ValueError('Incomplete feed origin-land schema')
    key=['M49_Country_Code','source_kind','source_item','land_class']
    if origins.duplicated(key).any():raise ValueError('Duplicate origin-land responsibilities')
    if not set(origins.land_class)<= {'C','F','O'}:raise ValueError('Invalid origin land class')
    for col in ['area_ha','area_per_kg_DM']:
        if (~np.isfinite(origins[col])|origins[col].lt(0)).any():raise ValueError('Invalid origin '+col)
    if not origins.reference_year.eq(2020).all():raise ValueError('Mixed origin reference years')
    stocks=land.set_index('M49_Country_Code')
    for col in ['cropland_ha','forest_ha','other_land_ha']:
        if col not in stocks or (~np.isfinite(stocks[col])|stocks[col].lt(0)).any():
            raise ValueError('Invalid origin national stock: '+col)
    if 'land_area_ha' in stocks:
        total=stocks[['cropland_ha','grassland_ha','forest_ha','other_land_ha']].sum(axis=1)
        if not np.allclose(total,stocks.land_area_ha,rtol=1e-9,atol=.01):raise ValueError('National land reference does not close')
    for (c,cls),g in origins.groupby(['M49_Country_Code','land_class']):
        if c not in stocks.index:raise ValueError('Unknown origin country')
        field={'C':'cropland_ha','F':'forest_ha','O':'other_land_ha'}[cls]
        limit=float(stocks.at[c,field])
        if g.area_ha.sum()>limit+max(.001,limit*1e-8):raise ValueError('Combined origin area exceeds land stock')
    for row in origins.itertuples(index=False):
        field={'C':'cropland_ha','F':'forest_ha','O':'other_land_ha'}[row.land_class]
        if row.M49_Country_Code not in stocks.index or field not in stocks:
            raise ValueError('Origin-land account lacks its national stock')
        limit=float(stocks.at[row.M49_Country_Code,field])
        if row.area_ha>limit+max(.001,limit*1e-8):raise ValueError('Origin area exceeds land stock')
        if row.account_policy in {'fixed_territorial_primary_area',PULSES_LAND_POLICY}:
            if row.land_class!='C' or row.source_kind!='unrepresented_primary_feed' or row.area_per_kg_DM!=0:
                raise ValueError('Invalid fixed primary-crop area policy')
            if row.account_policy==PULSES_LAND_POLICY and row.source_item!='other_pulses':
                raise ValueError('Only other pulses use the included production-area policy')
        elif row.account_policy=='existing_cover_per_DM':
            if row.land_class not in {'F','O'} or row.source_kind!='nonpasture_grazing':
                raise ValueError('Invalid existing-cover responsibility')
            cap=getattr(row,'reference_capacity_dm_kg',np.nan)
            if row.area_ha>0 and (not np.isfinite(cap) or cap<=0 or not np.isclose(row.area_per_kg_DM*cap,row.area_ha,rtol=1e-9,atol=.001)):
                raise ValueError('Existing-cover area/DM conversion is not identified')
        else:raise ValueError('Unknown origin-land policy')


def origin_contract(origins: pd.DataFrame, land: pd.DataFrame) -> dict:
    validate_origin_accounts(origins,land)
    pulses=origins.source_kind.eq('unrepresented_primary_feed')&origins.source_item.eq('other_pulses')
    # Resolve legacy source tables at the model boundary without rewriting them.
    # Their area is provenance, already absorbed by national crop calibration.
    included=origins[pulses].groupby('M49_Country_Code').area_ha.sum().to_dict()
    fixed=origins[origins.account_policy.eq('fixed_territorial_primary_area')&~pulses].groupby('M49_Country_Code').area_ha.sum().to_dict()
    links=origins[origins.account_policy.eq('existing_cover_per_DM')].to_dict('records')
    return dict(other_primary_cropland_base_ha=fixed,origin_cover_links=links,
                other_pulses_land_policy=PULSES_LAND_POLICY,other_pulses_reference_area_ha=included,
                other_land_reference_ha=land.set_index('M49_Country_Code').other_land_ha.to_dict())


def constrain_retained_cover(model,contract,expressions,country,year,*,forest_remaining,other_remaining,land_scale=1.):
    """Arguments for remaining stocks are in solver land units, after gross loss."""
    import gurobipy as gp
    constraints={}
    for cls,remaining in [('F',forest_remaining),('O',other_remaining)]:
        linked=[r for r in contract.get('origin_cover_links',[]) if r['M49_Country_Code']==country and r['land_class']==cls]
        if not linked:continue
        occupied=gp.LinExpr(0.)
        for row in linked:
            key=(country,year,row['source_kind'],row['source_item'])
            need=expressions.get(key,gp.LinExpr(0.))
            factor=(contract.get('nonpasture_yield_multipliers',{}).get((country,year),1.)
                    if row['source_kind']=='nonpasture_grazing' and row['source_item']=='outside_G_forage' else 1.)
            occupied+=need*float(row['area_per_kg_DM'])/(land_scale*factor)
        constraints[country,year,cls]=model.addConstr(occupied<=remaining,name=f'feed_origin_retained_{cls}[{country},{year}]')
    return constraints
