"""Product-resolved feed intensities, with explicit source and unit records."""
from __future__ import annotations
from typing import Any
import math
import pandas as pd


def intensity_multiplier(intake_multiplier: float, productivity_multiplier: float,
                         *, basis: str = 'per_head') -> float:
    if not math.isfinite(intake_multiplier) or intake_multiplier < 0:
        raise ValueError('Feed multiplier must be finite and nonnegative')
    if basis == 'per_output':
        return intake_multiplier
    if basis != 'per_head' or not math.isfinite(productivity_multiplier) or productivity_multiplier <= 0:
        raise ValueError('Per-head feed conversion requires positive productivity')
    return intake_multiplier / productivity_multiplier


def parameter_value(mapping: dict | None, country: str, commodity: str, year: int) -> float:
    aliases=[country, country.lstrip("'")]
    for c in aliases + ['All','all']:
        for j in [commodity,'All','all']:
            value=(mapping or {}).get((c,j,year))
            if value is not None:
                return float(value)
    return 1.0


def stock_feed_multipliers(scenario: dict, countries, commodities, years, *,
                          base_year: int = 2020, feed_efficiency: float = 1.) -> dict:
    """Translate output-based efficiency back to intake for stock postprocessing.

    Future stocks already include productivity. Thus an output-based feed
    multiplier must be multiplied by productivity before applying it per head.
    Independent background herds have no product denominator.
    """
    if feed_efficiency <= 0 or not math.isfinite(feed_efficiency):
        raise ValueError('Feed efficiency must be positive and finite')
    basis = scenario.get('feed_multiplier_basis', 'per_head')
    result = {}
    for country in countries:
        for commodity in commodities:
            for year in years:
                if int(year) <= base_year:
                    continue
                key = (str(country), str(commodity), int(year))
                intake = parameter_value(scenario.get('dm_conversion_multiplier'), *key)
                productivity = parameter_value(scenario.get('yield_multiplier'), *key)
                intensity_multiplier(intake, productivity, basis=basis)
                if basis == 'per_output':
                    intake = (1. if key[:2] in scenario.get('background_stock_reference', {})
                              else intake * productivity)
                result[key] = intake / feed_efficiency
    return result


def audit_pasture_reference(grass_detail, production, coefficients, background, *,
                           base_year=2020, land=None, region_by_country=None):
    """Reconstruct hectares from beta*Q, counting zero-output herds once.

    Inputs are annual kg DM, effective kg DM/ha/year and product tonnes.
    Effective pasture yield already includes utilization; do not multiply it
    by utilization a second time. Area excess is reported, never clipped.
    """
    detail=grass_detail.loc[grass_detail.year.eq(base_year)].copy()
    keys=['country','livestock_commodity']
    for column in ['dm_total_kg','grass_dm_kg']:
        v=pd.to_numeric(detail[column],errors='coerce')
        if (~v.map(math.isfinite)|v.lt(0)).any():raise ValueError(f'Invalid annual pasture account: {column}')
    if (detail.grass_dm_kg>detail.dm_total_kg+1e-6).any():
        raise ValueError('Pasture intake exceeds total annual DMI')
    if detail.groupby(keys).pasture_yield_kg_per_ha.nunique().gt(1).any():
        raise ValueError('Conflicting effective pasture yields within a product account')
    detail=detail.groupby(keys,as_index=False).agg(total_dm_kg=('dm_total_kg','sum'),
        pasture_dm_kg=('grass_dm_kg','sum'),stock_head=('stock_head',lambda v:v.sum(min_count=1)),
        effective_yield_kg_DM_ha=('pasture_yield_kg_per_ha','first'))
    prod=production[production.year.eq(base_year)].groupby(['country','commodity']).production_t.sum().to_dict()
    rows=[]
    for row in detail.itertuples(index=False):
        q=float(prod.get((row.country,row.livestock_commodity),0.))
        y=float(row.effective_yield_kg_DM_ha)
        if row.pasture_dm_kg>0 and (not math.isfinite(y) or y<=0):
            raise ValueError('Positive pasture DMI needs a positive effective yield')
        hectares=row.pasture_dm_kg/y if row.pasture_dm_kg>0 else 0.
        region=(region_by_country or {}).get(row.country,row.country)
        rows.append(dict(country=row.country,region=region,livestock_commodity=row.livestock_commodity,
            year=base_year,production_t=q,stock_head=row.stock_head,total_annual_dm_kg=row.total_dm_kg,
            pasture_dm_kg=row.pasture_dm_kg,effective_yield_kg_DM_ha=y,
            reference_area_ha=hectares,coefficient_ha_per_t=hectares/q if q>0 else math.nan,
            background_herd=q<=0))
    products=pd.DataFrame(rows)
    regions=[]
    land_map={} if land is None else land.loc[land.year.eq(base_year)].assign(
        region=lambda d:d.M49_Country_Code.map(lambda c:(region_by_country or {}).get(c,c))
    ).groupby('region').grassland_ha.sum().to_dict()
    for region,group in products.groupby('region'):
        quantities=group.loc[~group.background_herd].groupby('livestock_commodity').production_t.sum()
        variable=sum(float(coefficients.get((region,c,base_year),0.))*q for c,q in quantities.items())
        fixed=float(background.get('pasture',{}).get((region,base_year),0.))
        required=float(group.reference_area_ha.sum())
        gap=variable+fixed-required
        if abs(gap)>max(1e-6,required*1e-9):raise ValueError(f'Pasture coefficient reconstruction failed: {region}/{gap}')
        area=land_map.get(region,math.nan)
        regions.append(dict(region=region,year=base_year,product_area_ha=variable,background_area_ha=fixed,
            required_area_ha=required,reconstruction_gap_ha=gap,permanent_pasture_ha=area,
            area_excess_ha=max(required-area,0.) if math.isfinite(area) else math.nan,
            coverage_status='land_observed' if math.isfinite(area) else 'missing_land_reference'))
    return products,pd.DataFrame(regions)


def build_product_coefficients(crop_detail: pd.DataFrame, grass_detail: pd.DataFrame,
                               production: pd.DataFrame, *, base_year: int, years: list[int],
                               intake_multiplier: dict | None = None, yield_multiplier: dict | None = None,
                               multiplier_basis: str = 'per_head', region_by_country: dict | None = None,
                               feed_efficiency: float = 1.0, background: dict | None = None,
                               future_reference: tuple | None = None,
                               pasture_yield_multiplier: dict | None = None) -> tuple[dict, dict, pd.DataFrame]:
    """Return crop coefficients (r,feed,livestock,t), pasture (r,livestock,t).

    Regional aggregation weights each product by its own reference production,
    never by total livestock output. Missing base production is an explicit
    data issue in the ledger and is not silently assigned a zero coefficient.
    """
    if grass_detail.empty:
        raise ValueError('B04 requires product-resolved total intake source rows')
    from dmi_reference import assert_activity_contract
    assert_activity_contract(grass_detail, production, base_year)
    if feed_efficiency <= 0 or not math.isfinite(feed_efficiency):
        raise ValueError('Feed efficiency must be positive and finite')
    prod=production.loc[production.year.eq(base_year)].groupby(['country','commodity']).production_t.sum().to_dict()
    crop=crop_detail[crop_detail.year.eq(base_year)].copy()
    crop=crop.groupby(['country','livestock_commodity','feed_commodity'],as_index=False).agg(feed_t=('feed_t','sum'),crop_dm_kg=('crop_dm_kg','sum'))
    grass=grass_detail[grass_detail.year.eq(base_year)].copy()
    if 'simulated_feed_dm_kg' not in grass:grass['simulated_feed_dm_kg']=grass.dm_total_kg
    if 'industrial_reference_dm_kg' not in grass:grass['industrial_reference_dm_kg']=0.
    grass=grass.groupby(['country','livestock_commodity'],as_index=False).agg(
        dm_total_kg=('dm_total_kg','sum'),grass_dm_kg=('grass_dm_kg','sum'),stock_head=('stock_head',lambda v:v.sum(min_count=1)),
        simulated_feed_dm_kg=('simulated_feed_dm_kg','sum'),industrial_reference_dm_kg=('industrial_reference_dm_kg','sum'),
        pasture_yield_kg_per_ha=('pasture_yield_kg_per_ha','first'))
    grass_lookup=grass.set_index(['country','livestock_commodity']).to_dict('index')
    crop_dm_totals=crop.groupby(['country','livestock_commodity']).crop_dm_kg.sum().to_dict()
    rows=[]
    for rec in crop.itertuples(index=False):
        key=(rec.country,rec.livestock_commodity)
        q=float(prod.get(key,0.))
        g=grass_lookup.get(key,{})
        rows.append(dict(country=rec.country,livestock_commodity=rec.livestock_commodity,
                         feed_commodity=rec.feed_commodity,production_t=q,feed_t=rec.feed_t,
                         crop_dm_t=rec.crop_dm_kg/1000.,total_dm_t=g.get('dm_total_kg',0.)/1000.,
                         total_dm_coefficient=g.get('dm_total_kg',0.)/1000./q if q>0 else math.nan,
                         crop_dm_ratio=crop_dm_totals.get(key,0.)/g['dm_total_kg'] if g.get('dm_total_kg',0.)>0 else 0.,
                         grass_dm_ratio=g.get('grass_dm_kg',0.)/g['dm_total_kg'] if g.get('dm_total_kg',0.)>0 else 0.,
                         crop_dm_share=rec.crop_dm_kg/crop_dm_totals[key] if crop_dm_totals.get(key,0.)>0 else 0.,
                         crop_dry_matter_fraction=rec.crop_dm_kg/(rec.feed_t*1000.) if rec.feed_t>0 else math.nan,
                         crop_coefficient=rec.feed_t/q if q>0 else math.nan,
                         status='calibrated' if q>0 else 'positive_feed_zero_reference_production',
                         source='2020_product_stock_and_feed_parameters'))
    audit=pd.DataFrame(rows,columns=["country","livestock_commodity","feed_commodity","production_t","feed_t","crop_dm_t","total_dm_t","total_dm_coefficient","crop_dm_ratio","grass_dm_ratio","crop_dm_share","crop_dry_matter_fraction","crop_coefficient","status","source"])
    coefficients={};pasture={}
    background = background if background is not None else {}
    background.update(crop={},pasture={},stock={},dm={},reference_totals=grass.copy())
    background['reference_totals']['production_t']=[float(prod.get((r.country,r.livestock_commodity),0.)) for r in grass.itertuples(index=False)]
    background['reference_totals']['background_herd']=background['reference_totals'].production_t.le(0)
    if 'intake_source_id' in grass_detail:
        provenance=grass_detail.loc[grass_detail.year.eq(base_year),['country','livestock_commodity','intake_source_id']].drop_duplicates()
        background['reference_totals']=background['reference_totals'].merge(provenance,on=['country','livestock_commodity'],how='left',validate='one_to_one')
    future=[int(y) for y in years if int(y)>base_year]
    # User-authorized policy: zero-output positive herds are a separate fixed
    # background activity, never a fictitious finite feed/output coefficient.
    for row in audit.itertuples(index=False):
        region=(region_by_country or {}).get(row.country,row.country)
        key=(row.country,row.livestock_commodity)
        coef=row.crop_coefficient
        if not math.isfinite(coef):
            audit.loc[(audit.country==row.country)&(audit.livestock_commodity==row.livestock_commodity)&(audit.feed_commodity==row.feed_commodity),['status','source']]=['background_herd','observed_stock_feed_without_reference_output']
            for t in future:
                mult=parameter_value(intake_multiplier,*key,t) if multiplier_basis=='per_head' else 1.
                rkey=(region,row.feed_commodity,t)
                background['crop'][rkey]=background['crop'].get(rkey,0.)+row.feed_t*mult/feed_efficiency
            continue
        for t in future:
            multiplier=intensity_multiplier(parameter_value(intake_multiplier,*key,t),
                parameter_value(yield_multiplier,*key,t),basis=multiplier_basis)
            rkey=(region,row.feed_commodity,row.livestock_commodity,t)
            if region_by_country:
                denominator=sum(q for (country,livestock),q in prod.items() if livestock==row.livestock_commodity and region_by_country.get(country,country)==region)
                weight=row.production_t/denominator if denominator>0 else 0.
            else:
                weight=1.
            coefficients[rkey]=coefficients.get(rkey,0.)+float(coef)*multiplier*weight/feed_efficiency
    for row in grass.itertuples(index=False):
        key=(row.country,row.livestock_commodity)
        q=float(prod.get(key,0.))
        if row.grass_dm_kg > 0 and (not math.isfinite(row.pasture_yield_kg_per_ha) or row.pasture_yield_kg_per_ha<=0):
            raise ValueError(f'Missing pasture productivity for {key}')
        if q<=0:
            background['stock'][key]=float(row.stock_head)
            region=(region_by_country or {}).get(row.country,row.country)
            for t in [base_year]+future:
                mult=1. if t==base_year or multiplier_basis=='per_output' else parameter_value(intake_multiplier,*key,t)
                rkey=(region,t)
                area=row.grass_dm_kg/row.pasture_yield_kg_per_ha if row.grass_dm_kg>0 else 0.
                pasture_factor=1. if t==base_year else (pasture_yield_multiplier or {}).get((row.country,t),1.)
                background['pasture'][rkey]=background['pasture'].get(rkey,0.)+area*mult/(pasture_factor*(1. if t==base_year else feed_efficiency))
                base_dm=row.dm_total_kg if t==base_year else row.simulated_feed_dm_kg
                background['dm'][(row.country,row.livestock_commodity,t)]=base_dm/1000.*mult/(1. if t==base_year else feed_efficiency)
            continue
        base=row.grass_dm_kg/row.pasture_yield_kg_per_ha/q if row.grass_dm_kg>0 else 0.
        region=(region_by_country or {}).get(row.country,row.country)
        for t in [base_year]+future:
            multiplier=1. if t==base_year else intensity_multiplier(parameter_value(intake_multiplier,*key,t),parameter_value(yield_multiplier,*key,t),basis=multiplier_basis)
            if region_by_country:
                denominator=sum(v for (c,l),v in prod.items() if l==row.livestock_commodity and region_by_country.get(c,c)==region)
                weight=q/denominator if denominator>0 else 0.
            else:weight=1.
            rkey=(region,row.livestock_commodity,t)
            pasture_factor=1. if t==base_year else (pasture_yield_multiplier or {}).get((row.country,t),1.)
            pasture[rkey]=pasture.get(rkey,0.)+base*multiplier*weight/(pasture_factor*(1. if t==base_year else feed_efficiency))
    if future_reference is not None:
        target_year, future_crop, future_grass = future_reference
        if target_year in future:
            # Reuse the same product/background accounting at the unchanged
            # reference output, with explicitly supplied future fixed shares.
            future_background={}
            future_coefficients,future_pasture,_=build_product_coefficients(
                future_crop,future_grass,production,base_year=base_year,years=[target_year],
                intake_multiplier=intake_multiplier,yield_multiplier=yield_multiplier,
                multiplier_basis=multiplier_basis,region_by_country=region_by_country,
                feed_efficiency=feed_efficiency,background=future_background,
                pasture_yield_multiplier=pasture_yield_multiplier)
            background.setdefault('future_reference_totals', {})[target_year] = future_background['reference_totals']
            coefficients={k:v for k,v in coefficients.items() if k[-1]!=target_year}
            coefficients.update(future_coefficients)
            pasture={k:v for k,v in pasture.items() if k[-1]!=target_year}
            pasture.update({k:v for k,v in future_pasture.items() if k[-1]==target_year})
            for label in ('crop','pasture','dm'):
                background[label]={k:v for k,v in background[label].items() if k[-1]!=target_year}
                background[label].update({k:v for k,v in future_background[label].items() if k[-1]==target_year})
    return coefficients,pasture,audit


def product_feed_expression(coefficients: dict, supply: dict, region: str, feed_crop: str, year: int):
    import gurobipy as gp
    terms=[float(coef)*supply[(region,livestock,year)] for (r,c,livestock,t),coef in coefficients.items()
           if r==region and c==feed_crop and t==year and (region,livestock,year) in supply]
    return gp.quicksum(terms) if terms else gp.LinExpr(0.)


def bounded_feed_credit(model, gross_feed, potential: float, *, name: str, processing_supply=None):
    """Optional realized coproduct use, capped once after livestock aggregation."""
    if not math.isfinite(potential) or potential < 0:
        raise ValueError('Coproduct potential must be finite and nonnegative')
    credit=model.addVar(lb=0.,ub=potential,name=f'feed_credit[{name}]')
    model.addConstr(credit<=gross_feed,name=f'feed_credit_gross_cap[{name}]')
    if processing_supply is not None:
        model.addConstr(credit<=processing_supply, name=f'feed_credit_processing_cap[{name}]')
    return credit
