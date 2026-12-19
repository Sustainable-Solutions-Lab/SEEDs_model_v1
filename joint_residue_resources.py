"""Separate feed suitability from source-specific total residue removal.

The input ledger supplies the gross mass and removal fraction explicitly.
This module never infers gross residue by maximizing incompatible estimates,
and never raises a removal fraction to obtain feasibility.
"""
from dataclasses import dataclass
import math
import pandas as pd
from pasture_luc_accounts import normalize_m49


@dataclass(frozen=True)
class ResidueLimit:
    gross_reference_kg: float
    reference_parent_t: float
    removal_fraction: float
    competing_kg: float
    source: str
    competing_fraction: float = 0.


def prepare_joint_residue_limits(frame, reference_production):
    """Validate a sourced country/crop/year ledger at its external entry."""
    required={'M49_Country_Code','year','parent_commodity','gross_reference_tdm',
              'sustainable_fraction','competing_use_tdm','source'}
    if not required.issubset(frame):
        raise ValueError('Joint residue ledger is missing '+str(sorted(required-set(frame))))
    limits={}
    for row in frame.itertuples(index=False):
        r=normalize_m49(row.M49_Country_Code);j=str(row.parent_commodity).strip()
        year=float(row.year);gross=float(row.gross_reference_tdm);fraction=float(row.sustainable_fraction)
        other=float(row.competing_use_tdm);reference=float(reference_production.get((r,j),0.))
        source=str(row.source).strip()
        competing_fraction=float(getattr(row,'competing_use_fraction',0.))
        if (not r or not j or not source or source.lower()=='nan'
                or not all(math.isfinite(x) for x in [year,gross,fraction,other,reference,competing_fraction])
                or year!=int(year) or min(gross,other,reference)<0. or other>gross or not 0.<=competing_fraction<=fraction<=1.):
            raise ValueError(f'Invalid joint residue ledger row: {r}/{j}/{row.year}')
        key=(r,int(year),j)
        if key in limits:raise ValueError(f'Duplicate joint residue ledger source: {key}')
        limits[key]=ResidueLimit(gross*1000.,reference,fraction,other*1000.,source,competing_fraction)
    return limits


def add_joint_residue_resources(model, qs, contract, expressions, *, qty_scale,
                                original_reference_tdm=None, reference_tdm=None):
    """Add source allocation only for feed groups affected by the joint ledger.

    Fixed nutritional recipes stay fixed. Quality-equivalent source origins
    may satisfy that fixed requirement. The legacy energy targets retain each
    parent crop. SCI procures energy by region across eligible origins.
    """
    import gurobipy as gp
    limits=contract.get('joint_residue_limits',{})
    contract['joint_residue_state']={}
    if not limits:return {},set()
    trade=contract.get('joint_residue_trade_mode','domestic_only')
    if trade not in {'domestic_only','pooled_trade'}:raise ValueError('Invalid joint residue trade mode')
    aliases=contract.get('nonmarket_quality_aliases',{});energy=contract.get('energy_withdrawals_kg',{})
    units=contract['solver_resource_row_units_tdm'];constraints={};handled=set();state={}
    kg_scale=1000.*qty_scale
    original_reference_tdm = original_reference_tdm or {}
    reference_tdm = reference_tdm or {}
    for key,need in expressions.items():
        r,t,kind,pool=key
        if kind!='crop_residue':continue
        records=[s for s in contract['supply'] if s['region']==r and s['kind']==kind
                 and aliases.get((r,kind,s['pool']),s['pool'])==pool]
        parents={s.get('resource_parent_commodity',s['parent_commodity']) for s in records}
        if not any((r,t,j) in limits for j in parents):continue
        by_pool={}
        for s in records:by_pool.setdefault(s['pool'],[]).append(s)
        allocation=gp.LinExpr(0.)
        for source_pool,sources in by_pool.items():
            parent_names={s.get('resource_parent_commodity',s['parent_commodity']) for s in sources}
            if len(parent_names)!=1:raise ValueError(f'Joint residue source has ambiguous parent: {r}/{source_pool}')
            j=next(iter(parent_names));source_key=(r,t,j)
            capacity=gp.LinExpr(0.)
            for s in sources:
                factor=contract.get('future_resource_supply_factors',{}).get((r,t,kind,source_pool),1.)
                capacity+=factor*s['exogenous_kg']-s['other_uses_kg']
                if s['parent_commodity']!='__exogenous__' and s['kg_dm_per_t']>0.:
                    capacity+=factor*s['kg_dm_per_t']*qty_scale*qs[r,s['parent_commodity'],t]
            eligible=any(s.get('feed_eligible',True) for s in sources)
            if not eligible:
                used=gp.LinExpr(0.)
            elif len(by_pool)==1:
                used=need
            else:
                used=model.addVar(lb=0.,name=f'residue_feed_origin[{r},{t},{source_pool}]')*kg_scale
            allocation+=used
            scale=min(qty_scale,max(1.,original_reference_tdm.get((r,kind,source_pool),0.),
                                    abs(capacity.getConstant())/1000.,abs(need.getConstant())/1000.))
            name=f'feed_source_available[{r},{t},{kind},feed_origin:{source_pool}]'
            units[name]=scale
            constraints[r,t,kind,'feed_origin:'+source_pool]=model.addConstr(used/(1000.*scale)<=capacity/(1000.*scale),name=name)
            removed=float(energy.get((r,t,kind,source_pool),0.))
            if source_key not in limits and removed:
                raise ValueError(f'Energy withdrawal has no joint gross-resource ledger: {source_key}')
            account=state.setdefault(source_key,dict(feed_kg=gp.LinExpr(0.),energy_demand_kg=0.,pools=[]))
            account['feed_kg']+=used;account['energy_demand_kg']+=removed;account['pools'].append(source_pool)
        if len(by_pool)!=1 or not any(s.get('feed_eligible',True) for s in records):
            scale=min(qty_scale,max(1.,reference_tdm.get((r,kind,pool),0.),abs(need.getConstant())/1000.))
            name=f'feed_source_available[{r},{t},{kind},origin_balance:{pool}]';units[name]=scale
            constraints[r,t,kind,'origin_balance:'+pool]=model.addConstr(allocation/(1000.*scale)==need/(1000.*scale),name=name)
        handled.add(key)
    if trade=='pooled_trade':
        # Include sourced producers even when they have no domestic energy use.
        for key in limits:
            state.setdefault(key,dict(feed_kg=gp.LinExpr(0.),energy_demand_kg=0.,pools=[]))
    trade_pools={}
    portfolio=contract.get('sci_portfolio',{})
    regional_pools={}
    demand_by_pool={}
    for (r,t,j),account in state.items():
        demand_by_pool[t,j]=demand_by_pool.get((t,j),0.)+account['energy_demand_kg']
    for key,account in state.items():
        if key not in limits:continue
        r,t,j=key
        region=portfolio.get('regions',{}).get(r)
        regional=(region,t) in portfolio.get('targets',{})
        if regional:
            heat, ceiling=portfolio['extra'].get(key,(17.,gp.GRB.INFINITY))
            # One original tonne of dry matter enters the regional energy balance once.
            var=model.addVar(lb=0.,ub=ceiling/qty_scale if heat and ceiling<gp.GRB.INFINITY else gp.GRB.INFINITY,
                             name=f'residue_energy_production[{r},{t},{j}]')
            account['energy_kg']=var*kg_scale
            account.update(portfolio_region=region,lhv_gj_per_tdm=heat,capacity_tdm=ceiling,
                           extra_field=key in portfolio['extra'])
            regional_pools.setdefault((region,t),[]).append(var*(heat/17.))
        elif trade=='pooled_trade':
            account['energy_kg']=model.addVar(lb=0.,ub=0. if demand_by_pool[t,j]==0. else gp.GRB.INFINITY,name=f'residue_energy_production[{r},{t},{j}]')*kg_scale
            trade_pools.setdefault((t,j),[]).append(account)
        else:
            account['energy_kg']=gp.LinExpr(account['energy_demand_kg'])
        account['trade_mode']=trade
        r,t,j=key;limit=limits[key]
        gross=(qs[r,j,t]*(qty_scale*limit.gross_reference_kg/limit.reference_parent_t)
               if limit.reference_parent_t>0. else gp.LinExpr(limit.gross_reference_kg))
        competing=gross*limit.competing_fraction+limit.competing_kg
        removable=gross*limit.removal_fraction-competing
        scale=min(qty_scale,max(1.,limit.gross_reference_kg/1000.,account['energy_demand_kg']/1000.))
        if account.get('extra_field'):
            # LUT's use factor applies to energy alone. Shared feed and energy
            # still cannot exceed the collected field biomass at current output.
            energy_cap=removable*portfolio['field_energy_use_fraction']
            account['energy_use_cap_kg']=energy_cap
            if account['feed_kg'].size() or account['feed_kg'].getConstant():
                label=f'feed_source_available[{r},{t},crop_residue,field_energy_use:{j}]'
                units[label]=scale
                constraints[r,t,'crop_residue','field_energy_use:'+j]=model.addConstr(
                    account['energy_kg']/(1000.*scale)<=energy_cap/(1000.*scale),name=label)
            else:
                removable=energy_cap
        name=f'feed_source_available[{r},{t},crop_residue,joint_total:{j}]';units[name]=scale
        constraints[r,t,'crop_residue','joint_total:'+j]=model.addConstr(
            (account['feed_kg']+account['energy_kg'])/(1000.*scale)<=removable/(1000.*scale),name=name)
        account.update(gross_kg=gross,competing_kg=competing,limit=limit)
    contract['sci_activity_state']={}
    for (r,t,source),restrictions in portfolio.get('activities',{}).items():
        region=portfolio['regions'][r]
        var=model.addVar(lb=0.,name=f'residue_energy_production[{r},{t},{source}]')
        regional_pools.setdefault((region,t),[]).append(var*(15./17.))
        caps=[]
        for n,(constant,coeffs) in enumerate(restrictions):
            available=gp.LinExpr(constant/qty_scale)
            for j,coefficient in coeffs.items():
                if coefficient:
                    available+=coefficient*qs[r,j,t]
            name=f'feed_source_available[{r},{t},crop_residue,sci_activity:{source}:{n}]'
            units[name]=qty_scale
            constraints[r,t,'crop_residue',f'sci_activity:{source}:{n}']=model.addConstr(var<=available,name=name)
            caps.append(available)
        contract['sci_activity_state'][r,t,source]=(region,var,caps)
    for t,ej in portfolio.get('variable_world_ej',{}).items():
        sources=gp.quicksum(v for (_,year),terms in regional_pools.items() if year==t for v in terms)
        name=f'feed_source_available[__world__,{t},crop_residue,energy_balance:portfolio]'
        units[name]=qty_scale
        constraints['__world__',t,'crop_residue','energy_balance:portfolio']=model.addConstr(
            sources==max(0.,ej)*1e9/(17.*qty_scale),name=name)
        farm_min,nonfarm_min=portfolio['source_minima'][t]
        nonfarm=gp.quicksum(var*(15./17.) for (_,year,_),(_,var,_) in contract['sci_activity_state'].items() if year==t)
        for group,expr,amount in [('farm',sources-nonfarm,farm_min),('nonfarm',nonfarm,nonfarm_min)]:
            if amount<=1e-9:
                continue
            name=f'feed_source_available[__world__,{t},crop_residue,reported_min:{group}]'
            units[name]=qty_scale
            constraints['__world__',t,'crop_residue','reported_min:'+group]=model.addConstr(
                expr>=amount*1e9/(17.*qty_scale),name=name)
    for (t,j),accounts in trade_pools.items():
        scale=min(qty_scale,max(1.,sum(a['energy_demand_kg'] for a in accounts)/1000.))
        name=f'feed_source_available[__world__,{t},crop_residue,energy_balance:{j}]';units[name]=scale
        constraints['__world__',t,'crop_residue','energy_balance:'+j]=model.addConstr(
            gp.quicksum(a['energy_kg'] for a in accounts)/(1000.*scale)
            ==sum(a['energy_demand_kg'] for a in accounts)/(1000.*scale),name=name)
    contract['joint_residue_state']={k:v for k,v in state.items() if k in limits}
    return constraints,handled


def joint_residue_audit(contract):
    """Report physical mass from the solved point; failure remains inspectable."""
    rows=[]
    for (r,t,j),state in contract.get('joint_residue_state',{}).items():
        limit=state['limit'];gross=float(state['gross_kg'].getValue());feed=float(state['feed_kg'].getValue())
        energy=float(state['energy_kg'].getValue());other=float(state['competing_kg'].getValue());removed=feed+energy+other
        tolerance=1e-4+1e-9*max(abs(gross),abs(removed))
        regional=state.get('portfolio_region')
        field=state.get('extra_field',False)
        energy_cap=(min(state['energy_use_cap_kg'].getValue()/1000.,state['capacity_tdm'])
                    if field else None)
        demand=energy if regional else state['energy_demand_kg']
        rows.append(dict(country=r,year=t,parent_commodity=j,gross_residue_tdm=gross/1000.,
            portfolio_region=regional,lhv_gj_per_tdm=state.get('lhv_gj_per_tdm',17.),
            extra_field=bool(field),field_energy_limit_tdm=energy_cap,reference_energy_demand_tdm=state['energy_demand_kg']/1000.,
            feed_tdm=feed/1000.,energy_tdm=energy/1000.,competing_tdm=other/1000.,
            energy_demand_tdm=demand/1000.,
            energy_net_import_tdm=(demand-energy)/1000.,trade_mode=state['trade_mode'],
            competing_fraction=limit.competing_fraction,competing_fixed_tdm=limit.competing_kg/1000.,
            returned_or_uncollected_tdm=(gross-removed)/1000.,removal_fraction=limit.removal_fraction,
            removable_tdm=gross*limit.removal_fraction/1000.,
            total_removal_tdm=removed/1000.,source=limit.source,
            parent_basis='actual_parent_output' if limit.reference_parent_t>0. else 'finite_external_resource',
            passed=removed<=gross*limit.removal_fraction+tolerance and min(gross,feed,energy,other)>=-tolerance
                   and (not field or energy/1000.<=energy_cap+tolerance/1000.)))
    result=pd.DataFrame(rows)
    if not result.empty:
        groups=result.groupby(['year','parent_commodity'])
        result['global_trade_residual_tdm']=groups.energy_net_import_tdm.transform('sum')
        tolerance=1e-7+1e-9*groups.energy_demand_tdm.transform('sum').abs()
        result['passed']=result.passed & result.global_trade_residual_tdm.abs().le(tolerance)
    return result


def finalize_joint_residue_bundle(bundle, solved_ledger):
    """Recompute residue removal effects from solved gross mass, not 2020 mass."""
    from S3_3_bioenergy import (_resource_balance,_target_feasibility,_residue_management_handoff,
                                _crop_residue_multiplier_map)
    actual=pd.DataFrame(solved_ledger)
    if actual.empty or not actual.passed.eq(True).all():
        raise ValueError('Joint residue postprocessing requires a passed physical ledger')
    keys=['country','year','parent_commodity']
    if actual.duplicated(keys).any():raise ValueError('Duplicate solved joint residue account')
    lookup=actual.set_index(keys)
    detail=bundle.scenario_detail.copy()
    mask=detail.solver_supply_control.eq('parent_output') | detail.feedstock_category.eq('agricultural_field_residue')
    controlled=detail[mask]
    required=set(zip(controlled.M49_Country_Code,controlled.year.astype(int),controlled.parent_commodity))
    if not required<=set(lookup.index):raise ValueError('Solved joint residue ledger does not cover all full energy targets')
    for key,rows in controlled.groupby(['M49_Country_Code','year','parent_commodity'],sort=False):
        account=lookup.loc[key];removed=float(rows.feasible_feedstock_demand_tdm.sum())
        if abs(removed-float(account.get('energy_demand_tdm',account.energy_tdm)))>1e-7+1e-9*abs(removed):
            raise ValueError(f'Postsolve residue removal differs from the complete energy target: {key}')
        gross=float(account.gross_residue_tdm)
        domestic_available=float(account.removable_tdm-account.feed_tdm-account.competing_tdm)
        if account.get('extra_field'):
            domestic_available=min(domestic_available,float(account.field_energy_limit_tdm))
        imports=float(account.get('energy_net_import_tdm',0.))
        available=domestic_available+imports
        detail.loc[rows.index,'domestic_energy_production_tdm']=float(account.energy_tdm)*rows.feasible_feedstock_demand_tdm/removed if removed else 0.
        detail.loc[rows.index,'energy_net_import_tdm']=imports*rows.feasible_feedstock_demand_tdm/removed if removed else 0.
        detail.loc[rows.index,'resource_available_tdm']=gross
        detail.loc[rows.index,'resource_available_t']=gross/rows.dry_matter_fraction
        detail.loc[rows.index,'sustainable_supply_tdm']=available
        detail.loc[rows.index,'resource_use_ratio']=removed/available if available>0. else 0.
        detail.loc[rows.index,'resource_status']='within_solved_joint_limit'
        detail.loc[rows.index,'solver_supply_control']='parent_output_verified'
    bundle.scenario_detail=detail
    bundle.resource_balance=_resource_balance(detail)
    bundle.target_feasibility=_target_feasibility(detail)
    origin=detail.copy()
    for key,account in lookup.iterrows():
        selected=(origin.M49_Country_Code.eq(key[0]) & origin.year.eq(key[1])
                  & origin.parent_commodity.eq(key[2]) & origin.solver_supply_control.eq('parent_output_verified'))
        if not selected.any():
            if float(account.energy_tdm)<=1e-7:continue
            prototype=detail[detail.parent_commodity.eq(key[2]) & detail.year.eq(key[1])
                             & detail.solver_supply_control.eq('parent_output_verified')].iloc[[0]].copy()
            prototype['M49_Country_Code']=key[0];prototype['country_name']=key[0]
            prototype['feasible_feedstock_demand_tdm']=1.
            origin=pd.concat([origin,prototype],ignore_index=True)
            selected=origin.index==len(origin)-1
        weights=origin.loc[selected,'feasible_feedstock_demand_tdm']
        weights=weights/weights.sum() if weights.sum()>0. else weights*0.+1./len(weights)
        origin.loc[selected,'feasible_feedstock_demand_tdm']=float(account.energy_tdm)*weights
        origin.loc[selected,'resource_available_tdm']=float(account.gross_residue_tdm)
        domestic_available=float(account.removable_tdm-account.feed_tdm-account.competing_tdm)
        if account.get('extra_field'):
            domestic_available=min(domestic_available,float(account.field_energy_limit_tdm))
        origin.loc[selected,'sustainable_supply_tdm']=domestic_available
        origin.loc[selected,'competing_use_tdm']=float(account.competing_tdm)
        origin.loc[selected,'resource_gap_tdm']=0.
    bundle.residue_management_handoff=_residue_management_handoff(origin)
    dynamic=bundle.residue_management_handoff
    dynamic=dynamic[dynamic.solver_supply_control.eq('parent_output_verified')]
    # These are only the newly verified effects. Other management factors
    # were already merged before solving and must not be multiplied twice.
    adjustment=_crop_residue_multiplier_map(dynamic)
    bundle.crop_residue_management_multiplier=_crop_residue_multiplier_map(bundle.residue_management_handoff)
    return adjustment
