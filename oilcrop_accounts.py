"""User-defined Oilpalm account: oilcrops except soy, groundnut, rape and sunflower.

The model label is retained for compatibility. Every mass quantity is derived
from FBS primary-oilcrop tonnes; oil-equivalent tonnes and oil trades are not
mixed into that account. Area is the corresponding FAOSTAT aggregate less the
four separately modeled crop areas. The raw dictionary/workbooks are immutable.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

VERSION='other_oilcrops_primary_v1_20261020'
MODEL_ITEM='Oilpalm'
SOURCE_ITEM='Oilcrops excluding soybean groundnut rapeseed sunflower'
FBS_PARENT='Oilcrops'
FBS_MEMBERS=('Soyabeans','Groundnuts','Rape and Mustardseed','Sunflower seed')
MODEL_MEMBERS=('Soya beans','Groundnut','Rapeseed','sunflower')
AREA_PARENT='Oilcrops, Oil Equivalent'


def residual_diet_targets(profile, *, additional_countries=None):
    """Reconcile explicit nutrition targets before removing the overlapping oilcrop parent."""
    keys=['M49_Country_Code','Element']
    targets=[c for c in profile if str(c).casefold().startswith('eat_lancet')]
    parents=profile[profile.Item.eq(FBS_PARENT)]
    if not targets or parents.empty:
        return profile,[]
    subset=profile[profile.Item.isin([FBS_PARENT,*FBS_MEMBERS,SOURCE_ITEM])]
    if subset.duplicated([*keys,'Item']).any():
        raise ValueError('Duplicate EAT oilcrop country, food and nutrient')
    out=profile.copy()
    residual=out[out.Item.eq(SOURCE_ITEM)].set_index(keys)
    parent=parents.set_index(keys)
    new_keys=parent.index.difference(residual.index)
    if additional_countries is not None:
        new_keys=new_keys[new_keys.get_level_values(keys[0]).isin(additional_countries)]
    # Carry identifiers and units only. Historical and other policy quantities
    # on the parent refer to all oilseeds.
    metadata=[c for c in ('Area','Area Code (M49)','Element Code','Unit','nutrient_key') if c in parent]
    extras=parent.loc[new_keys,metadata].assign(Item=SOURCE_ITEM).reset_index()
    if len(extras):
        out=pd.concat([out,extras],ignore_index=True)
    destination=out.index[out.Item.eq(SOURCE_ITEM)]
    dest_keys=pd.MultiIndex.from_frame(out.loc[destination,keys])
    audit=[]
    for col in targets:
        wide=subset.pivot(index=keys,columns='Item',values=col).apply(pd.to_numeric,errors='raise').reindex(parent.index)
        children=wide.reindex(columns=FBS_MEMBERS).sum(axis=1,min_count=len(FBS_MEMBERS))
        remainder=wide[FBS_PARENT]-children
        tolerance=1.e-12*np.maximum(1.,wide[FBS_PARENT].abs()+children.abs())
        valid=remainder.ge(-tolerance)
        explicit=wide.get(SOURCE_ITEM,pd.Series(np.nan,index=wide.index))
        calculated=explicit.combine_first(remainder.where(valid).clip(lower=0.))
        original=pd.to_numeric(out.loc[destination,col],errors='raise')
        replacement=calculated.reindex(dest_keys).set_axis(destination)
        out.loc[destination,col]=original.combine_first(replacement)
        statuses=np.select([explicit.notna(),remainder.isna(),~valid],
            ['explicit_residual_target','missing_parent_or_child_keep_reference','children_exceed_parent_keep_reference'],
            default='parent_less_four_children')
        for (country,nutrient),p,s,v,status in zip(wide.index,wide[FBS_PARENT],children,calculated,statuses):
            audit.append(dict(country=country,commodity=MODEL_ITEM,element=nutrient,profile_column=col,
                parent_target=p,four_children_target=s,updated=v,status=status))
    return out,audit


def fill_missing_oilseed_production(frame, production, *, audit=None):
    """Fill blank excluded-child Production from the independent crop source.

    A missing member row within a country covered by FAOSTAT is a structural
    zero; an existing blank remains unknown. Never use an oil yield as tonnes.
    """
    d=frame.copy()
    if not {'Item','Element','M49_Country_Code','Unit'}.issubset(d):return d
    if not d.Item.eq(FBS_PARENT).any():return d
    mapping={'Soyabeans':['Soya beans'],'Groundnuts':['Groundnuts, excluding shelled'],
        'Rape and Mustardseed':['Rape or colza seed','Mustard seed'],'Sunflower seed':['Sunflower seed']}
    p=production[production.Element.eq('Production')].copy()
    countries=set(p.M49_Country_Code)
    ycols=[c for c in d if isinstance(c,str) and c.startswith('Y') and c[1:].isdigit() and c in p]
    p=p[p.Item.isin({name for names in mapping.values() for name in names})].copy()
    factor=p.Unit.astype(str).str.lower().str.strip().map({'t':1.,'1000 t':1000.,'kg':.001})
    if factor.isna().any():raise ValueError('Unknown crop production mass unit')
    p[ycols]=p[ycols].apply(pd.to_numeric,errors='coerce').mul(factor,axis=0)
    p=p[['M49_Country_Code','Item',*ycols]].drop_duplicates()
    if p.duplicated(['M49_Country_Code','Item']).any():raise ValueError('Conflicting oilseed source production')
    lookup=p.set_index(['M49_Country_Code','Item'])
    for index,row in d[d.Item.isin(mapping)&d.Element.eq('Production')].iterrows():
        country=row.M49_Country_Code
        if country not in countries:continue
        unit_factor={'t':1.,'1000 t':1000.}.get(str(row.Unit).strip().lower())
        if unit_factor is None:raise ValueError('Unknown FBS production mass unit')
        for column in ycols:
            if pd.notna(row[column]):continue
            values=[float(lookup.loc[(country,item),column]) if (country,item) in lookup.index else 0.
                for item in mapping[row.Item]]
            if not np.isfinite(values).all():continue
            value=sum(values)/unit_factor
            d.at[index,column]=value
            if audit is not None:audit.append(dict(country=country,item=row.Item,year=int(column[1:]),
                value_t=sum(values),source='FAOSTAT_primary_crop_for_missing_FBS_child_production'))
    return d


def effective_dictionary(rows):
    """Apply the user's explicit scope correction in new_clear only."""
    d=rows.copy()
    if 'Item_Emis' not in d:return d
    mask=d.Item_Emis.eq(MODEL_ITEM)
    for column,value in {
        'Item_Production_Map':SOURCE_ITEM,'Item_Production_Element':'Production',
        'Production_file_source':'FoodBalanceSheets_E_All_Data_NOFLAG.csv',
        'Item_Demand_Map':SOURCE_ITEM,'Item_Nutrition_Map':SOURCE_ITEM,
        'Item_Trade_Map':SOURCE_ITEM,'Trade_file_source':'FoodBalanceSheets_E_All_Data_NOFLAG.csv',
        'Item_Area_Map':SOURCE_ITEM,'Item_Yield_Map':SOURCE_ITEM,
    }.items():
        if column in d:d.loc[mask,column]=value
    # The existing FBS Rapeseed category explicitly includes mustardseed.
    # Use that same mass category for production/trade and both crop areas.
    rape=d.Item_Emis.eq('Rapeseed')
    for column,value in {
        'Item_Production_Map':'Rape and Mustardseed',
        'Production_file_source':'FoodBalanceSheets_E_All_Data_NOFLAG.csv',
        'Item_Trade_Map':'Rape and Mustardseed',
        'Trade_file_source':'FoodBalanceSheets_E_All_Data_NOFLAG.csv',
        'Item_Area_Map':'Rape and Mustardseed','Item_Yield_Map':'Rape and Mustardseed',
    }.items():
        if column in d:d.loc[rape,column]=value
    return d


def derive_fbs_rows(frame, *, audit=None, strict=True):
    """Return source rows plus a residual account at the same source unit."""
    d=frame.copy()
    if not {'M49_Country_Code','Item','Element','Unit'}.issubset(d):return d
    d=d[~d.Item.eq(SOURCE_ITEM)].copy()
    keys=['M49_Country_Code','Element','Unit']
    ycols=[c for c in d if isinstance(c,str) and c.startswith('Y') and c[1:].isdigit()]
    subset=d[d.Item.isin([FBS_PARENT,*FBS_MEMBERS])].copy()
    subset=subset.drop_duplicates(keys+['Item']+ycols)
    if subset.duplicated(keys+['Item']).any():raise ValueError('Conflicting FBS oilcrop aggregate rows')
    parents=subset[subset.Item.eq(FBS_PARENT)].set_index(keys)
    if parents.empty:return d
    total=parents[ycols].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    parts=[subset[subset.Item.eq(member)].set_index(keys)[ycols].reindex(parents.index,fill_value=0.)
           .apply(pd.to_numeric,errors='coerce').to_numpy(float) for member in FBS_MEMBERS]
    children=np.sum(parts,axis=0)
    result=total-children
    physical=np.array([
            str(e).strip().lower() in {'production','food','feed','seed','processing','losses',
                'other uses (non-food)','tourist consumption','import quantity','export quantity'}
            for e in parents.index.get_level_values('Element')])
    def rounding_resolution(values):
        resolution=np.full(values.shape,1e-6)
        for places in range(6,-1,-1):
            resolution=np.where(np.isclose(values,np.round(values,places),atol=1e-10,rtol=0),
                                10.**-places,resolution)
        return resolution
    tolerance=.5*rounding_resolution(total)
    for member,term in zip(FBS_MEMBERS,parts):
        observed=parents.index.isin(subset[subset.Item.eq(member)].set_index(keys).index)
        tolerance+=.5*rounding_resolution(term)*observed[:,None]
    # A reported zero parent bounds every nonnegative component to zero.
    # This is an explicit parent-control inference, not a missing-join zero.
    zero_parent=physical[:,None]&(total==0)&~np.isfinite(result)&(
        np.nansum(np.stack(parts),axis=0)<=tolerance)
    result=np.where(zero_parent,0.,result)
    bad=physical[:,None]&np.isfinite(result)&(result < -tolerance)
    if bad.any() and strict:
        row,col=np.argwhere(bad)[0]
        raise ValueError(f'Oilcrop parent smaller than excluded children: {parents.index[row]}/{ycols[col]}: {result[row,col]}')
    rounded=physical[:,None]&np.isfinite(result)&(result<0)
    adjusted=np.where(rounded,0.,result)
    adjusted=np.where(bad,np.nan,adjusted)
    new=parents.copy();new['Item']=SOURCE_ITEM
    new['oilcrop_scope_version']=VERSION;new[ycols]=adjusted
    if audit is not None:
        for row,(country,element,unit) in enumerate(parents.index):
            for col,year in enumerate(ycols):
                audit.append(dict(country=country,element=element,year=int(year[1:]),unit=unit,
                    parent=total[row,col],excluded_children=children[row,col],residual=adjusted[row,col],
                    rounding_adjustment=adjusted[row,col]-result[row,col],
                    invalid_parent_control=bool(bad[row,col]),
                    zero_parent_inference=bool(zero_parent[row,col]),scope_version=VERSION))
    return pd.concat([d,new.reset_index()],ignore_index=True)


def residual_area(area_long, *, countries=None, fao_items=None):
    """Derive ha, never subtract raw tonnes from oil-equivalent tonnes."""
    # columns country,year,item_raw,element,value,unit
    if fao_items is None:raise ValueError('Other-oilcrop area requires dict_v3/FAO_Item members')
    members=set(fao_items.loc[fao_items['Item Group'].eq('Oilcrops Primary'),'Item'].astype(str))
    if not members:raise ValueError('FAO_Item has no Oilcrops Primary members')
    excluded={'Soya beans','Groundnuts, excluding shelled','Rape or colza seed','Mustard seed','Sunflower seed'}
    selected=area_long[area_long.item_raw.isin(members|{AREA_PARENT})&
                       area_long.element.astype(str).str.lower().eq('area harvested')].copy()
    if countries is not None:selected=selected[selected.country.isin(countries)]
    factor=selected.unit.astype(str).str.lower().str.strip().map({'ha':1.,'1000 ha':1000.})
    if factor.isna().any():raise ValueError('Unsupported oilcrop harvested area unit')
    selected['ha']=selected.value*factor
    selected=selected.drop_duplicates(['country','year','item_raw','ha'])
    if selected.duplicated(['country','year','item_raw']).any():raise ValueError('Duplicate oilcrop harvested area')
    rows=[]
    for (country,year),g in selected.groupby(['country','year']):
        p=g[g.item_raw.eq(AREA_PARENT)]
        parent=float(p.ha.iloc[0]) if len(p) else np.nan
        children=float(g[g.item_raw.isin(excluded)].ha.sum())
        area=float(g[g.item_raw.isin(members-excluded)].ha.sum())
        rape_area=float(g[g.item_raw.isin({'Rape or colza seed','Mustard seed'})].ha.sum())
        for commodity,value in [(MODEL_ITEM,area),('Rapeseed',rape_area)]:
            rows.append(dict(country=country,year=int(year),commodity=commodity,area_ha=value,
                parent_area_ha=parent,excluded_area_ha=children,
                member_area_ha=area+children,parent_minus_member_area_ha=parent-area-children,
                scope_version=VERSION))
    return pd.DataFrame(rows)
