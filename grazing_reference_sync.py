"""Keep independent grazing capacity, effective yield and origin land in sync.

The NPP reference is independent of livestock demand. This adapter never uses
feed demand to increase yield or land. It applies the same retained F/O area
boundary used by the land contract to outside-G biomass, then rewrites the
DM-to-area coefficients from that one capacity reference.
"""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from feed_origin_land import validate_origin_accounts

SCENARIOS={'author_factors','retain_historical_envelope','grazable_0p3','grazable_0p44'}


def synchronize_grazing_reference(land,pasture,supply,origins,capacity_path,capacity_sha256,*,scenario='author_factors'):
    """Return (pasture, supply, origins, audit) without changing land stocks.

    Capacity CSVs must identify their exact grassland area and reference land
    scale. Source pasture areas use the calibrated territorial reference; when
    original reported areas are retained, their scaling is checked explicitly.
    This is a named NPP/grazing-policy estimate, not a new pasture observation.
    """
    if scenario not in SCENARIOS:raise ValueError('Unknown grazing reference scenario')
    path=Path(capacity_path)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=capacity_sha256:
        raise ValueError('Independent grazing capacity source changed or missing')
    npp=pd.read_csv(path).set_index('M49_Country_Code')
    if 'outsideG_capacity_boundary' in npp and npp.outsideG_capacity_boundary.notna().any():
        raise ValueError('Retained-cover boundary already applied; use original independent NPP source')
    stocks=land.set_index('M49_Country_Code')
    y=pasture.copy().set_index('M49_Country_Code');s=supply.copy();o=origins.copy()
    if stocks.index.has_duplicates or y.index.has_duplicates or npp.index.has_duplicates:
        raise ValueError('Unique national grazing references required')
    if not set(stocks.index)<=set(npp.index) or set(stocks.index)!=set(y.index):
        raise ValueError('Independent grazing and pasture country coverage differs')
    columns=['grassland_ha','reference_land_scale',scenario+'_G_dm_kg',scenario+'_outsideG_dm_kg']
    if not set(columns)<=set(npp):raise ValueError('Grazing capacity source schema incomplete')
    npp=npp.loc[stocks.index]
    values=npp[columns].to_numpy(float)
    if not np.isfinite(values).all() or (values<0).any():raise ValueError('Invalid independent grazing capacity')
    if not np.allclose(npp.grassland_ha,stocks.grassland_ha,rtol=1e-12,atol=1e-6):
        raise ValueError('Grazing capacity grassland geography differs')
    scales=stocks.get('reference_land_scale',pd.Series(1.,index=stocks.index))
    if not np.allclose(npp.reference_land_scale,scales,rtol=1e-12,atol=1e-12):
        raise ValueError('Grazing capacity territorial scaling differs')
    validate_origin_accounts(o,land)
    source_id=f'independent_NPP_reference:{scenario};sha256={capacity_sha256}'
    for name in ['yield_value_kg_DM_ha','yield_basis','utilization_fraction','effective_intake_kg_DM_ha','source_id']:
        if name in y:y['previous_'+name]=y[name]
    for frame,names in [(s,['exogenous_available_dm_kg','source_id']),
                        (o,['reference_capacity_dm_kg','area_per_kg_DM','source_id'])]:
        for name in names:
            if name in frame:frame['previous_'+name]=frame[name]
    rows=[]
    for c,l in stocks.iterrows():
        gcap=float(npp.at[c,scenario+'_G_dm_kg']);garea=float(l.grassland_ha)
        if garea==0 and gcap>0:raise ValueError('Positive pasture capacity has no pasture land')
        effective=gcap/garea if garea>0 else 0.
        y.at[c,'yield_value_kg_DM_ha']=effective;y.at[c,'effective_intake_kg_DM_ha']=effective
        if 'pasture_yield_kg_per_ha' in y:y.at[c,'pasture_yield_kg_per_ha']=effective
        y.at[c,'yield_basis']='effective_intake';y.at[c,'utilization_fraction']=1.
        y.at[c,'source_id']=str(y.at[c,'previous_source_id'])+';'+source_id
        area_values=[]
        for name in ['wooded_source_area_ha','wooded_inside_G_area_ha']:
            if name not in y:raise ValueError('Outside-G source geography missing')
            value=float(y.at[c,name])
            if not np.isfinite(value) or value<0:raise ValueError('Invalid outside-G source area')
            reported='reported_'+name
            if reported in y and pd.notna(y.at[c,reported]):
                expected=float(y.at[c,reported])*float(scales[c])
                if not np.isclose(value,expected,rtol=1e-10,atol=1e-5):
                    raise ValueError('Outside-G source area scaling is ambiguous')
            area_values.append(value)
        source_area=area_values[0]-area_values[1]
        if source_area < -1e-6:raise ValueError('Outside-G source area negative')
        source_area=max(0.,source_area)
        smask=s.M49_Country_Code.eq(c)&s.source_kind.eq('nonpasture_grazing')&s.source_item.eq('outside_G_forage')
        omask=o.M49_Country_Code.eq(c)&o.source_kind.eq('nonpasture_grazing')&o.source_item.eq('outside_G_forage')
        if smask.sum()!=1 or set(o.loc[omask,'land_class'])!={'F','O'}:
            raise ValueError('One shared outside-G capacity and F/O origin accounts required')
        retained=float(o.loc[omask,'area_ha'].sum())
        if retained>source_area+max(1e-5,source_area*1e-9):raise ValueError('Retained outside-G land exceeds source geography')
        ratio=min(1.,retained/source_area) if source_area>0 else 0.
        raw=float(npp.at[c,scenario+'_outsideG_dm_kg']);bounded=raw*ratio
        if retained>0 and bounded<=0:raise ValueError('Positive retained feeding cover lacks positive grazing capacity')
        oldcap=float(s.loc[smask,'exogenous_available_dm_kg'].iloc[0])
        s.loc[smask,'exogenous_available_dm_kg']=bounded
        s.loc[smask,'source_id']=s.loc[smask,'previous_source_id'].astype(str)+';'+source_id+';retained_FO_area_boundary'
        o.loc[omask,'reference_capacity_dm_kg']=bounded
        o.loc[omask,'area_per_kg_DM']=o.loc[omask,'area_ha']/bounded if bounded>0 else 0.
        o.loc[omask,'source_id']=o.loc[omask,'previous_source_id'].astype(str)+';'+source_id
        rows.append(dict(M49_Country_Code=c,scenario=scenario,grassland_ha=garea,
                         pasture_capacity_dm_kg=gcap,effective_pasture_yield_kgDM_ha=effective,
                         previous_pasture_yield_kgDM_ha=y.at[c,'previous_effective_intake_kg_DM_ha'] if 'previous_effective_intake_kg_DM_ha' in y else np.nan,
                         outsideG_source_area_ha=source_area,retained_FO_area_ha=retained,
                         outsideG_retained_area_fraction=ratio,outsideG_before_boundary_dm_kg=raw,
                         outsideG_bounded_capacity_dm_kg=bounded,previous_outsideG_capacity_dm_kg=oldcap,
                         source_locator=str(path.resolve()),source_sha256=capacity_sha256,
                         policy='independent_capacity_same_geography_no_demand_fit',
                         land_stock_changed=False,source_geography_not_expanded=True))
    validate_origin_accounts(o,land)
    y['grazing_capacity_scenario']=scenario
    y['grazing_capacity_source_sha256']=capacity_sha256
    return y.reset_index(),s,o,pd.DataFrame(rows)
