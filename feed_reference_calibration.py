"""Auditable source quantities and bounded reference-origin calibration.

The grass-origin optimization changes land of origin only. It preserves each
animal account's unidentified herbaceous DM, named forages, browse and all other
ingredients. Infeasible resource balances retain explicit residuals.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linprog

GRASS_ORIGINS={'permanent_meadow_grass':('pasture',0),
               'herbaceous_forage_outside_FAO_G':('nonpasture_grazing',1),
               'temporary_grass':('cultivated_forage',2)}


def allocate_grass_origins(prior_dm: np.ndarray, remaining_capacity_dm: np.ndarray):
    """Lexicographic LP: minimize remaining shortfall, then prior deviation."""
    prior=np.asarray(prior_dm,dtype=float);room=np.asarray(remaining_capacity_dm,dtype=float)
    if prior.shape!=(3,) or room.shape!=(3,) or not np.isfinite(prior).all() or not np.isfinite(room).all() or (prior<0).any():
        raise ValueError('Invalid grass-origin allocation inputs')
    total=float(prior.sum())
    if total==0:return prior.copy(),np.maximum(-room,0.)
    target=prior/total;available=room/total
    A=np.concatenate([np.eye(3),-np.eye(3)],axis=1)
    eq=np.array([[1.,1.,1.,0.,0.,0.]])
    first=linprog([0,0,0,1,1,1],A_ub=A,b_ub=available,A_eq=eq,b_eq=[1.],bounds=[(0,None)]*6,method='highs')
    if not first.success:raise ValueError('Grass calibration failed: '+first.message)
    # Weighted L1 is deterministic and keeps the reference whenever feasible.
    dev1=np.concatenate([np.eye(3),np.zeros((3,3)),-np.eye(3)],axis=1)
    dev2=np.concatenate([-np.eye(3),np.zeros((3,3)),-np.eye(3)],axis=1)
    constraints=np.vstack([np.pad(A,((0,0),(0,3))),dev1,dev2,np.array([0,0,0,1,1,1,0,0,0])])
    rhs=np.r_[available,target,-target,first.fun+1e-9]
    second=linprog(np.r_[np.zeros(6),1/np.maximum(target,.1)],A_ub=constraints,b_ub=rhs,
        A_eq=np.pad(eq,((0,0),(0,3))),b_eq=[1.],bounds=[(0,None)]*9,method='highs')
    if not second.success:raise ValueError('Grass calibration tie-break failed: '+second.message)
    allocation=second.x[:3]*total
    if not np.isclose(allocation.sum(),total,rtol=1e-9,atol=.001):raise ValueError('Grass allocation lost mass')
    return allocation,np.maximum(allocation-room,0.)


def calibrate_grass_sources(sources: pd.DataFrame, capacities: pd.DataFrame):
    """Only the three alternative origins of the same herbaceous feed move."""
    key=['M49_Country_Code','livestock_commodity']
    grass=sources[sources.source_item.isin(GRASS_ORIGINS)].copy()
    unchanged=sources[~sources.source_item.isin(GRASS_ORIGINS)].copy()
    cap=capacities.set_index('M49_Country_Code')
    rows=[];audit=[]
    for country,g in grass.groupby('M49_Country_Code',sort=True):
        if country not in cap.index:raise ValueError('Missing grass capacity for '+country)
        before=np.array([g.loc[g.source_item.eq(item),'annual_dm_kg'].sum() for item in GRASS_ORIGINS])
        room=cap.loc[country,['G_remaining_dm_kg','O_remaining_dm_kg','C_remaining_dm_kg']].to_numpy(dtype=float)
        try:after,residual=allocate_grass_origins(before,room)
        except ValueError as exc:raise ValueError(f'{country}: {exc}; prior={before}; capacity={room}') from exc
        if after.sum()==0:
            unchanged=pd.concat([unchanged,g],ignore_index=True)
            continue
        fraction=after/after.sum()
        for i,item in enumerate(GRASS_ORIGINS):
            audit.append(dict(M49_Country_Code=country,source_item=item,before_dm_kg=before[i],after_dm_kg=after[i],
                adjustment_dm_kg=after[i]-before[i],remaining_capacity_dm_kg=room[i],
                unavoidable_reference_excess_dm_kg=residual[i],country_fully_within_bounds=bool((residual<max(.001,after.sum()*1e-8)).all()),
                method='same_herbaceous_material_origin_LP_minimum_shortfall_then_prior_deviation'))
        for _,animal in g.groupby('livestock_commodity',sort=False):
            dm=float(animal.annual_dm_kg.sum());share=float(animal.dm_share.sum())
            original=animal.iloc[0].to_dict()
            ids=';'.join(sorted(set(animal.source_id.astype(str))))
            for i,(item,(kind,_)) in enumerate(GRASS_ORIGINS.items()):
                if fraction[i]<=0:continue
                row=dict(original);row.update(source_item=item,source_kind=kind,annual_dm_kg=dm*fraction[i],dm_share=share*fraction[i],
                    source_id=ids+';bounded_herbaceous_origin_calibration_20261022',
                    reference_note='Same unidentified herbaceous feed; only land origin changes. Original ingredient and animal total DM preserved; remaining capacity discrepancies retained.')
                rows.append(row)
    out=pd.concat([unchanged,pd.DataFrame(rows)],ignore_index=True)
    before=sources.groupby(key).annual_dm_kg.sum();after=out.groupby(key).annual_dm_kg.sum()
    if not np.allclose(before,after.reindex(before.index),rtol=1e-10,atol=.001):raise ValueError('Reference animal DM changed during calibration')
    return out,pd.DataFrame(audit)


def bounded_proxy_yields(forage: pd.DataFrame, area_budget: pd.Series,
                         ceiling_yield: pd.Series):
    """Smallest upward change of declared proxies that fits the area budget.

    Same-year crop-specific statistics stay unchanged. A proxy cannot exceed
    its explicitly supplied biomass ceiling, even when the reference is infeasible.
    """
    out=forage.copy();out['yield_before_kg_DM_ha']=out.yield_kg_DM_ha
    out['yield_ceiling_kg_DM_ha']=out.M49_Country_Code.map(ceiling_yield)
    trusted=out.source_id.astype(str).str.contains('Eurostat|USDA|same_year_crop_specific',case=False,regex=True)
    out['yield_adjustable_proxy']=~trusted
    out['yield_ceiling_kg_DM_ha']=np.maximum(out.yield_kg_DM_ha,out.yield_ceiling_kg_DM_ha)
    audit=[]
    for c,g in out.groupby('M49_Country_Code'):
        ceiling=g.yield_ceiling_kg_DM_ha.to_numpy(float);old=g.yield_kg_DM_ha.to_numpy(float)
        adjustable=g.yield_adjustable_proxy.to_numpy(bool)&np.isfinite(ceiling)&(ceiling>0)
        ceiling=np.where(adjustable,ceiling,old)
        dm=(g.annual_dm_kg*g.domestic_feed_fraction+g.exports_dm_kg).to_numpy(float)
        budget=float(area_budget.get(c,np.nan))
        if not np.isfinite(budget) or budget<0:raise ValueError('Missing forage area budget')
        def yields(mult):return np.where(adjustable,np.minimum(old*mult,ceiling),old)
        def area(mult):return float(np.sum(dm/yields(mult)))
        hi=max(1.,float(np.max(ceiling/old)))
        lo=1.
        if area(lo)>budget:
            for _ in range(70):
                mid=(lo+hi)/2
                if area(mid)>budget:lo=mid
                else:hi=mid
            multiplier=hi
        else:multiplier=1.
        chosen=yields(multiplier)
        out.loc[g.index,'yield_kg_DM_ha']=chosen
        out.loc[g.index,'domestic_reference_area_ha']=dm/chosen
        for j,idx in enumerate(g.index):
            audit.append(dict(M49_Country_Code=c,source_item=out.at[idx,'source_item'],before_yield_kg_DM_ha=old[j],
                after_yield_kg_DM_ha=chosen[j],ceiling_yield_kg_DM_ha=ceiling[j],
                observed_crop_specific_preserved=bool(trusted.loc[idx]),country_area_budget_ha=budget,
                country_area_after_ha=float(np.sum(dm/chosen)),
                country_area_remaining_excess_ha=max(0.,float(np.sum(dm/chosen))-budget),
                method='bounded_minimum_proxy_yield_adjustment_observed_yields_unchanged'))
    return out,pd.DataFrame(audit)


def processed_material_supply(balances: pd.DataFrame, crop: pd.DataFrame,
                              trade: pd.DataFrame, nutrients: pd.DataFrame,
                              dressing: pd.DataFrame, rendering: pd.DataFrame):
    """Source-based pulp, fermentation and non-bovine rendered-material bounds.

    Missing domestic production is distinguished from a documented import-only
    reference. Bounds are not called observed feed use or complete competing-use
    accounts. Fishmeal is prepared from the separate FishStat records.
    """
    dm=nutrients.drop_duplicates('feed_material').set_index('feed_material').dry_matter.to_dict()
    rows=[];detail=[]
    t=trade[trade.Unit.isin(['t','tonnes'])].copy()
    t['dm_fraction']=t['Item Code'].map({169:float(dm['pulp']),654:.89,1173:float(dm['meat_meal'])})
    t=t[t.dm_fraction.notna()&t.Y2020.notna()]
    t['dm_kg']=t.Y2020*t.dm_fraction*1000
    trade_pools={169:'pulp',654:'distillers_grains',1173:'meat_meal'}
    t['pool']=t['Item Code'].map(trade_pools)
    totals=t.groupby(['M49_Country_Code','pool','Element']).dm_kg.sum().unstack(fill_value=0)
    production={};basis={}
    for _,r in balances[balances['Item Code'].isin([157,51])].iterrows():
        c=r.M49_Country_Code
        if int(r['Item Code'])==157:
            value=float(r.Processed)*.07*float(dm['pulp'])*1000
            pool='pulp';source='Sandstrom_Byproducts_R_processed_beet_times_0.07;source_pulp_DM'
        else:
            # 0.208 t of FRESH brewery residue per t beer; do not apply a
            # dried-DDGS or wet-maize DM percentage to that mass.
            value=float(r.Production)*.208*.249*1000
            pool='distillers_grains';source='Sandstrom_beer_residue_0.208;Feedipedia11895_fresh_brewers_DM_0.249'
        if not np.isfinite(value) or value<0:continue
        production[c,pool]=production.get((c,pool),0.)+value
        basis[c,pool]=source
        detail.append(dict(M49_Country_Code=c,source_item=pool,domestic_generated_dm_kg=value,
            source_id=source,source_rows=r.source_rows,production_basis='documented_processed_throughput_bound'))
    d=dressing.set_index('Item Code').dress_perc.to_dict()
    rr=rendering[rendering.byprod.astype(str).str.strip().eq('meat_meal')].set_index('Item Code').ratio_rend_prod.to_dict()
    for _,r in crop[crop.Element.eq('Production')&crop.Unit.eq('t')&crop['Item Code'].isin(rr)].iterrows():
        code=int(r['Item Code'])
        if code not in d or not pd.notna(r.Value):continue
        value=float(r.Value)/float(d[code])*float(rr[code])*float(dm['meat_meal'])*1000
        c=r.M49_Country_Code;production[c,'meat_meal']=production.get((c,'meat_meal'),0.)+value
        basis[c,'meat_meal']='Sandstrom_non_bovine_meat_carcass_to_liveweight_rendering_yield'
        detail.append(dict(M49_Country_Code=c,source_item='meat_meal',domestic_generated_dm_kg=value,
            source_id=basis[c,'meat_meal'],source_rows=r.source_row,production_basis='rendering_potential_not_observed_recovered_output'))
    for key in sorted(set(production)|set(totals.index)):
        c,pool=key;g=totals.loc[key] if key in totals.index else pd.Series(dtype=float)
        imp=float(g.get('Import Quantity',0.));exp=float(g.get('Export Quantity',0.));p=production.get(key,np.nan)
        # Production lower/reference estimate plus reported trade. Retain export
        # excess, unknown production and remaining competing uses as separate gates.
        raw=(0. if not np.isfinite(p) else p)+imp-exp
        rows.append(dict(M49_Country_Code=c,source_kind='coproduct',source_item=pool,parent_commodity='__exogenous__',
            available_dm_kg_per_t_output=0.,exogenous_available_dm_kg=max(0.,raw),other_uses_dm_kg=0.,yield_kg_DM_ha=np.nan,
            reference_year=2020,source_id=basis.get(key,'reported_import_reference_domestic_production_unknown')+';FAOSTAT_TCL_2020_leaf',
            credit_boundary='excludes_bioenergy_feed_credit',capacity_basis='documented_upper_bound' if np.isfinite(p) else 'documented_import_reference',
            coefficient_basis='fixed_downstream_reference_balance',capacity_valid=True,
            domestic_generated_dm_kg=p,imports_dm_kg=imp,exports_dm_kg=exp,export_excess_dm_kg=max(0.,-raw),
            reference_production_known=bool(np.isfinite(p)),competing_uses_status='processing_recovery_and_nonmodel_uses_not_fully_resolved',
            availability_basis_note='Explicit 2020 processing/import reference; not observed total feed availability. Trade 654 is a declared dried-grade proxy; wet/dry sensitivity retained.'))
    return pd.DataFrame(rows),pd.DataFrame(detail),t


def fishmeal_supply(production, trade, commodity_lookup, *, dry_matter=.921, source_vintage='2023.1.0'):
    """2020 FishStat fishmeal leaves, in tonnes of product weight, net of trade.

    Human-food fish flour and aggregate nodes are excluded. Aquaculture and
    other competing uses remain an explicit release gate, never assumed zero.
    """
    from pasture_luc_accounts import normalize_m49
    import re
    if not re.fullmatch(r'[0-9]{4}\.[0-9]+\.[0-9]+', source_vintage):
        raise ValueError('FishStat source vintage must identify the actual archive')
    leaf=commodity_lookup.Code.astype(str).str.startswith('081.42.1') & commodity_lookup.Observations.astype(str).str.lower().eq('true')
    codes=set(commodity_lookup.loc[leaf,'Code'].astype(str))
    if not codes or not 0<dry_matter<=1:raise ValueError('Invalid fishmeal leaves or DM basis')
    records=[]
    for frame,country_col,flow_col in [(production,'COUNTRY.UN_CODE','PPRODUCTION_ELEMENT.ALPHA_CODE'),
                                     (trade,'COUNTRY_REPORTER.UN_CODE','TRADE_FLOW.ALPHA_CODE')]:
        part=frame[frame.PERIOD.eq(2020)&frame['COMMODITY.FAO_CODE'].astype(str).isin(codes)].copy()
        if not part.MEASURE.eq('Q_tpw').all():raise ValueError('Fishmeal requires product-weight tonnes')
        if part.duplicated([country_col,'COMMODITY.FAO_CODE',flow_col,'PERIOD']).any():raise ValueError('Duplicate FishStat leaves')
        part['M49_Country_Code']=part[country_col].map(normalize_m49)
        part['flow']=part[flow_col];part['dm_kg']=pd.to_numeric(part.VALUE,errors='raise')*1000*dry_matter
        if (~np.isfinite(part.dm_kg)|part.dm_kg.lt(0)).any():raise ValueError('Invalid FishStat quantity')
        records.append(part)
    detail=pd.concat(records,ignore_index=True)
    total=detail.groupby(['M49_Country_Code','flow']).dm_kg.sum().unstack()
    rows=[]
    for c,g in total.iterrows():
        p=g.get('P',np.nan);imp=g.get('I',np.nan);exp=g.get('E',np.nan)
        raw=float(np.nansum([p,imp,-exp]))
        rows.append(dict(M49_Country_Code=c,source_kind='coproduct',source_item='fishmeal',parent_commodity='__exogenous__',
            available_dm_kg_per_t_output=0.,exogenous_available_dm_kg=max(0.,raw),other_uses_dm_kg=0.,yield_kg_DM_ha=np.nan,
            reference_year=2020,source_id=f'FAO_FishStat_{source_vintage}_2020_ISSCFC_081.42.1_leaf_P_I_E;Sandstrom_fishmeal_DM_{dry_matter:g}',
            credit_boundary='excludes_bioenergy_feed_credit',capacity_basis='documented_upper_bound' if np.isfinite(p) else 'documented_import_reference',
            coefficient_basis='fixed_downstream_reference_balance',capacity_valid=True,
            domestic_generated_dm_kg=p,imports_dm_kg=imp,exports_dm_kg=exp,export_excess_dm_kg=max(0.,-raw),
            reference_production_known=bool(np.isfinite(p)),competing_uses_status='aquaculture_and_other_uses_not_yet_deducted',
            availability_basis_note='Reported P+I-E reference, missing flows retained as unknown; not total livestock-feed availability. No human-food fish flour or aggregate duplication.'))
    return pd.DataFrame(rows),detail
