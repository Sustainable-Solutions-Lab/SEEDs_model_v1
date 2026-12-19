"""Dedicated biomass production uses the producer's agricultural or forestry land account.

The global biomass market is homogeneous within a named energy crop. The
contract identifies physical supply and net trade, not a bilateral freight
schedule. Food trade retains its own source-CES equations. No land is added.
"""
import math
from collections import defaultdict
import numpy as np
import pandas as pd
import gurobipy as gp
from energy_plantations import WOODY

# 2010 ECB USD/EUR average, followed by the US BEA annual GDP deflator (2017=100).
# Land and afforestation expenditures use 2017 market-exchange-rate dollars.
EUR2010_TO_USD2017 = 1.3257 * 100. / 89.632


def prepare_land_trade_contract(detail, *, countries, national_land, sci_profile=None, forest_sites=None, domestic_only=False):
    required={'M49_Country_Code','year','feedstock','feedstock_demand_tdm','yield_tdm_per_ha','source'}
    if not required<=set(detail):raise ValueError('Incomplete dedicated biomass land/trade input')
    if sci_profile is not None and ('lhv_gj_per_tdm' not in detail or not detail.lhv_gj_per_tdm.eq(18.).all()):
        raise ValueError('The SCI generation-2 mass balance requires a common heat content of 18 GJ/tDM')
    if sci_profile is not None:
        forest_sites = getattr(sci_profile,'forest_sites',None)
    sites = {}
    if forest_sites is not None:
        for country, row in forest_sites.iterrows():
            sites[country] = {src:(row[src+'_ha'],row[src+'_yield_tdm_ha']) for src in 'CGOF' if row[src+'_ha']>0}
    known=set(countries);demand=defaultdict(float);suppliers={};sources={}
    for row in detail.itertuples(index=False):
        r=str(row.M49_Country_Code);t=int(row.year);f=str(row.feedstock)
        amount=float(row.feedstock_demand_tdm);crop_yield=float(row.yield_tdm_per_ha)
        if not math.isfinite(amount) or amount<0:raise ValueError('Invalid dedicated biomass demand')
        if not f or not str(row.source).strip():raise ValueError('Dedicated biomass source identity missing')
        demand[r,f,t]+=amount
        if sci_profile is not None:continue  # Importing a crop does not make a country a producer.
        if r not in known:continue # Explicit external consumers remain in the global balance.
        if forest_sites is not None and f in WOODY:
            if not sites.get(r):continue
            options=sites[r].values()
            crop_yield=sum(a*y for a,y in options)/sum(a for a,_ in options)
        if not math.isfinite(crop_yield) or crop_yield<=0:raise ValueError('Missing sourced dedicated biomass yield for '+r+'/'+f)
        if r not in national_land or not math.isfinite(national_land[r]) or national_land[r]<=0:
            raise ValueError('Dedicated crop trade requires the existing national land boundary for '+r)
        key=r,f,t
        if key in suppliers and suppliers[key]!=crop_yield:raise ValueError('Conflicting dedicated biomass yields')
        suppliers[key]=crop_yield;sources[key]=str(row.source)
    regions={};suitable={};joint_limits={}
    reference_area_ha = {}
    annual_cost_usd2017_ha = {}
    if sci_profile is not None:
        evidence=sci_profile.suppliers
        if not set(evidence.country)<=known or not set(evidence.country)<=set(national_land):
            raise ValueError("SCI regional production requires all modeled supply countries in the national land ledger")
        for row in evidence.itertuples(index=False):
            k=row.country,row.feedstock,int(row.year)
            suppliers[k]=float(row.yield_tdm_per_ha)
            if k[2]>2023:
                cost=float(row.annual_cost_eur2010_ha)
                if not math.isfinite(cost) or cost<=0.:
                    raise ValueError(f'Missing or nonpositive dedicated energy crop cost for {k}: {cost}')
                annual_cost_usd2017_ha[k]=cost*EUR2010_TO_USD2017
            regions[row.country]=row.region
            suitable[k]=float(row.suitable_ha)
            reference_area_ha[k] = float(row.production_reference_tdm) / suppliers[k]
            sources[k]="SCI "+sci_profile.selection["path_id"]+("; Li eucalyptus yield on screened source land" if forest_sites is not None and row.feedstock in WOODY else "; Li yield, LUH2 agricultural suitability")
        # Each set of crops can use only the union of its suitable cells. For
        # identical unions keep just the largest crop set, since areas are positive.
        for country,atoms in sci_profile.overlaps.groupby("country",sort=False):
            crops=evidence[evidence.country.eq(country)][["feedstock","bit","suitable_ha"]].drop_duplicates()
            if forest_sites is not None:
                crops=crops[~crops.feedstock.isin(WOODY)]
            union_sets={}
            for subset in range(1,32):
                subset_crops=crops[(crops.bit & subset)>0]
                if len(subset_crops)<2:continue
                occupied=atoms[(atoms["mask"] & subset)>0]
                a=float(occupied.area_ha.sum())
                if a>=float(subset_crops.suitable_ha.sum())-1e-7:continue
                key=tuple(occupied["mask"])
                names=frozenset(subset_crops.feedstock)
                existing=union_sets.get(key,(frozenset(),a))[0]
                union_sets[key]=(existing|names,a)
            joint_limits[country]=list(union_sets.values())
    processing_targets = defaultdict(float)
    processing_regions = {}
    if sci_profile is not None:
        processing_regions = sci_profile.country_regions.to_dict()
        for row in sci_profile.regional.itertuples(index=False):
            if row.year>2023:
                processing_targets[row.region,int(row.year)] = float(row.second_target_tdm)
    totals=defaultdict(float)
    for (_,f,t),amount in demand.items():totals[f,t]+=amount
    for key,amount in totals.items():
        if amount>0 and not any((f,t)==key for _,f,t in suppliers):raise ValueError('No sourced supplier for '+str(key))
    contract=dict(demand=dict(demand),suppliers=suppliers,sources=sources,totals=dict(totals),
        national_land={r:float(national_land[r]) for r,_,_ in suppliers},mode='cropland_trade',
        regions=regions,suitable=suitable,joint_limits=joint_limits, forest_sites=sites,
        production_forest=forest_sites is not None, domestic_only=domestic_only,
        reference_area_ha=reference_area_ha,annual_cost_usd2017_ha=annual_cost_usd2017_ha,
        processing_targets=dict(processing_targets),processing_regions=processing_regions)
    if reference_area_ha:
        by_country=defaultdict(dict)
        for (country,crop,year),area in reference_area_ha.items():
            by_country[country,year][crop]=area
        overlaps=any(
            sum(areas.values())>national_land[country]+1e-4
            or any(area>suitable[country,crop,year]+1e-4 for crop,area in areas.items())
            or any(sum(areas[crop] for crop in crops)>limit+1e-4 for crops,limit in joint_limits.get(country,()))
            for (country,year),areas in by_country.items())
        if overlaps:
            # The profile allocates crops separately. Project the starting areas
            # onto shared suitable cells, preserving global crop energy.
            with gp.Model('sci_dedicated_area_start') as initial:
                initial.Params.OutputFlag=0
                initial.Params.Threads=1
                initial.Params.FeasibilityTol=1e-9
                state=add_land_trade_network(initial,contract,land_scale=1e6,quantity_scale=1e6)
                for (country,_),area in state['land'].items():
                    initial.addConstr(area<=national_land[country]/1e6)
                deviations=[]
                for key,area in state['area'].items():
                    change=area-reference_area_ha[key]/1e6
                    deviation=initial.addVar()
                    initial.addConstr(deviation>=change)
                    initial.addConstr(deviation>=-change)
                    deviations.append(deviation)
                initial.setObjective(gp.quicksum(deviations))
                initial.optimize()
                if initial.Status!=gp.GRB.OPTIMAL:
                    raise ValueError(f'Global energy crop area initialization returned Gurobi status {initial.Status}')
                contract['starting_area_ha']={key:var.X*1e6 for key,var in state['area'].items()}
    return contract


def add_land_trade_network(model, contract, *, land_scale, quantity_scale):
    area={};land={};production={};cropland={};forest_sources={};source_uses=defaultdict(list)
    starting_area=contract.get("starting_area_ha",contract.get("reference_area_ha",{}))
    for (r,f,t),crop_yield in contract['suppliers'].items():
        cap=min(contract['national_land'][r],contract.get('suitable',{}).get((r,f,t),float('inf')))
        if contract['regions'] and t<=2023:
            cap = 0.  # Dedicated SCI supply begins after the historical carrier anchor.
        forest = contract.get('production_forest') and f in WOODY
        if forest:
            cap = min(cap,sum(a for a,_ in contract['forest_sites'].get(r,{}).values()))
        a=model.addVar(lb=0.,ub=cap/land_scale,name=f'bioenergy_crop_area[{r},{f},{t}]')
        if (r,f,t) in starting_area:
            a.Start = min(cap, starting_area[r,f,t]) / land_scale
        area[r,f,t]=a;production[r,f,t]=a*(crop_yield*land_scale/quantity_scale)
        if forest:
            sources = contract['forest_sites'].get(r,{})
            pieces=[]
            wood=gp.LinExpr()
            for src,(hectares,productivity) in sources.items():
                piece=model.addVar(lb=0.,ub=hectares/land_scale,name=f'bioenergy_plantation_source[{r},{f},{src},{t}]')
                forest_sources[r,f,src,t]=piece
                source_uses[r,src,t].append(piece)
                pieces.append(piece)
                wood+=piece*(productivity*land_scale/quantity_scale)
            model.addConstr(a==gp.quicksum(pieces),name=f'bioenergy_plantation_area[{r},{f},{t}]')
            production[r,f,t]=wood
        else:
            cropland[r,t]=cropland.get((r,t),gp.LinExpr())+a
        land[r,t]=land.get((r,t),gp.LinExpr(0.))+a
    for (country,src,year),pieces in source_uses.items():
        if len(pieces)>1:
            model.addConstr(gp.quicksum(pieces)<=contract['forest_sites'][country][src][0]/land_scale,
                            name=f'bioenergy_plantation_site_cap[{country},{src},{year}]')
    if contract.get('domestic_only'):
        for key,amount in contract['demand'].items():
            if amount>0 and key not in production:
                raise ValueError(f'No eligible domestic energy plantation for {key}')
        for (r,f,t),output in production.items():
            model.addConstr(output==contract['demand'].get((r,f,t),0.)/quantity_scale,
                            name=f'bioenergy_plantation_domestic[{r},{f},{t}]')
    elif contract.get('processing_targets'):
        # With free trade and a common heat content, this is the exact projection
        # of the R5 demand balances and origin-to-use shipment equations.
        by_year=defaultdict(list)
        for (_,_,year),amount in production.items():
            by_year[year].append(amount)
        for year,amounts in by_year.items():
            target=sum(v for (_,t),v in contract['processing_targets'].items() if t==year)
            model.addConstr(gp.quicksum(amounts)==target/quantity_scale,
                            name=f'bioenergy_crop_global_demand[{year}]')
    else:
        for (f,t),amount in contract['totals'].items():
            model.addConstr(gp.quicksum(v for (r,ff,tt),v in production.items() if (ff,tt)==(f,t))==amount/quantity_scale,
                name=f'bioenergy_crop_global_balance[{f},{t}]')
    for (r,t) in land:
        for index,(names,limit) in enumerate(contract['joint_limits'].get(r,())):
            model.addConstr(gp.quicksum(area[r,f,t] for f in sorted(names))<=limit/land_scale,
                            name=f'bioenergy_suitable_area[{r},{t},{index}]')
    # Account once per occupied producer hectare. Woody source flows split the same hectares.
    cultivation_cost=gp.quicksum(cost*land_scale*area[key] for key,cost in contract.get('annual_cost_usd2017_ha',{}).items())
    return dict(contract=contract,area=area,land=land,cropland=cropland,forest_sources=forest_sources,
        cultivation_cost=cultivation_cost,
        source_uses=source_uses,production=production,processing={},
        land_scale=land_scale,quantity_scale=quantity_scale)


def extract_land_trade(state):
    contract=state['contract'];rows=[];totals=defaultdict(lambda:[0.,0.]);areas={}
    regional_use=defaultdict(float)
    assigned={}
    deliveries=[]
    if contract.get('processing_targets'):
        from bioenergy_sci import regional_deliveries
        destinations=pd.Series(contract['demand'],dtype=float).rename_axis(['country','feedstock','year'])
        output=pd.Series({key:v.getValue()*state['quantity_scale'] for key,v in state['production'].items()},
                         dtype=float).rename_axis(['country','feedstock','year'])
        for year,targets in pd.Series(contract['processing_targets']).groupby(level=1):
            target=targets.droplevel(1)
            by_crop=output.xs(year,level='year').reset_index(name='tonnes')
            by_crop['region']=by_crop.country.map(contract['regions'])
            mix=by_crop.pivot_table(index='region',columns='feedstock',values='tonnes',aggfunc='sum',fill_value=0.).reindex(target.index,fill_value=0.)
            local=mix.sum(axis=1)
            flows=regional_deliveries(local,target,atol=.01)
            shares=mix.div(local.where(local.gt(0)),axis=0).fillna(0.)
            receipts=flows.T.dot(shares)
            for origin,dest in flows.stack().loc[lambda v:v>0.].index:
                for crop in mix.columns:
                    tonnes=flows.at[origin,dest]*shares.at[origin,crop]
                    if tonnes>0:
                        deliveries.append(dict(year=int(year),origin_region=origin,use_region=dest,feedstock=crop,tdm=tonnes))
            # This is a reporting split among observed energy users. It places no
            # restriction on the feasible plant species or land in any country.
            weights=destinations.xs(year,level='year').groupby(level='country').sum()
            country_regions=weights.index.map(contract['processing_regions'])
            weights=weights/weights.groupby(country_regions).transform('sum').where(lambda v:v.gt(0),1.)
            for country,weight in weights.items():
                region=contract['processing_regions'][country]
                for crop in receipts.columns:
                    assigned[country,crop,year]=weight*receipts.at[region,crop]
    for key in sorted(set(contract['demand'])|set(state['area'])):
        r,f,t=key;reference=contract['demand'].get(key,0.)
        amount=assigned.get(key,0.) if contract.get('processing_targets') and t>2023 else reference
        if contract.get('processing_targets') and t>2023:
            regional_use[contract['processing_regions'][r],t]+=amount
        area=state['area'][key].X*state['land_scale'] if key in state['area'] else 0.
        produced=state['production'][key].getValue()*state['quantity_scale'] if key in state['production'] else 0.
        crop_yield=produced/area if area>0 else contract['suppliers'].get(key,0.)
        forest=bool(contract.get('production_forest') and f in WOODY)
        net=amount-produced
        rows.append(dict(country=r,year=t,feedstock=f,consumption_tdm=amount,consumption_reference_tdm=reference,production_tdm=produced,
            area_ha=area,land_class='production_energy_forest' if forest else 'cropland',
            plant_group='woody' if f in WOODY else 'herbaceous',yield_tdm_per_ha=crop_yield,net_import_tdm=net,
            imports_tdm=max(net,0.),exports_tdm=max(-net,0.),source=contract['sources'].get(key,'external consumption endpoint')))
        if contract.get('annual_cost_usd2017_ha'):
            cost=contract['annual_cost_usd2017_ha'].get(key)
            rows[-1].update(cultivation_cost_usd2017_per_ha_year=cost,
                            cultivation_cost_usd2017_year=area*cost if cost is not None else 0.)
        totals[f,t][0]+=produced;totals[f,t][1]+=amount
        areas[r,t]=areas.get((r,t),0.)+area
    checks=[]
    for (f,t),(production,demand) in totals.items():
        error=production-demand;tol=max(1e-5,1e-9*max(production,demand))
        checks.append(dict(feedstock=f,year=t,production_tdm=production,demand_tdm=demand,residual_tdm=error,
            tolerance_tdm=tol,passed=bool(abs(error)<=tol)))
    # National land is also checked against food/pasture/forest by the original
    # country ledger. This extra check only guards the biomass extraction units.
    for (r,t),area in areas.items():
        if r in contract['national_land'] and area>contract['national_land'][r]+1e-6:
            raise ValueError('Extracted biomass area exceeds national land: '+r)
    processing_checks=[]
    for (region,t),target in contract.get('processing_targets',{}).items():
        used=regional_use[region,t]
        tol=max(.01,1e-9*target)
        processing_checks.append(dict(region=region,year=t,target_tdm=target,consumption_tdm=used,
                                      residual_tdm=used-target,tolerance_tdm=tol,passed=bool(abs(used-target)<=tol)))
    forest_rows=[]
    for (r,f,src,t),variable in state.get('forest_sources',{}).items():
        hectare=max(0.,variable.X*state['land_scale'])
        limit,y=contract['forest_sites'][r][src]
        forest_rows.append(dict(country=r,year=t,feedstock=f,source_class=src,area_ha=hectare,
                                production_tdm=hectare*y,yield_tdm_per_ha=y,site_cap_ha=limit,
                                new_forest_ha=hectare if src!='F' else 0.))
    if forest_rows:
        forest_frame=pd.DataFrame(forest_rows)
        occupied=forest_frame.groupby(['country','year','source_class']).agg(area=('area_ha','sum'),cap=('site_cap_ha','first'))
        if (occupied.area>occupied.cap+1e-4+occupied.cap*1e-9).any():
            raise ValueError('Energy forest exceeds its shared source suitability')
        actual=forest_frame.groupby(['country','year','feedstock'])[['area_ha','production_tdm']].sum()
        traded=pd.DataFrame(rows).set_index(['country','year','feedstock']).loc[actual.index,actual.columns]
        if not np.allclose(actual,traded,rtol=1e-9,atol=.01):
            raise ValueError('Producer plantation hectares/harvest do not reconcile to the dedicated wood market')
    validation=dict(plantation_sources=forest_rows,passed=all(row['passed'] for row in checks+processing_checks),checks=checks,
        regional_processing_checks=processing_checks,regional_deliveries=deliveries,
        scope='Global physical production and consumption by species; R5 total generation-2 demand; national origin land.')
    if contract.get('annual_cost_usd2017_ha'):
        realized=math.fsum(row['cultivation_cost_usd2017_year'] for row in rows)
        objective=float(state['cultivation_cost'].getValue())
        if not math.isclose(realized,objective,rel_tol=1e-10,abs_tol=1e-5):
            raise ValueError(f'Dedicated energy crop cost disagrees with producer hectares: {objective}, {realized}')
        validation['cultivation_cost_usd2017_year']=realized
    return rows,areas,validation


def production_land_handoff(original, rows):
    # Consumption-site area is a counterfactual once trade is endogenous.
    # Replace only the land handoff, retaining the original scenario demand table.
    frame=pd.DataFrame(rows);frame=frame[frame.area_ha.gt(0.)].copy()
    scenario=str(original.scenario.iloc[0]) if not original.empty else ''
    records=[]
    for row in frame.itertuples(index=False):
        records.append(dict(scenario=scenario,M49_Country_Code=row.country,country_name=row.country,year=row.year,
            feedstock=row.feedstock,feedstock_category='dedicated_energy_crop',activity_tdm=row.production_tdm,
            yield_tdm_per_ha=row.yield_tdm_per_ha,energy_crop_area_target_ha=row.area_ha,
            eligible_land_area_ha=float('nan'),land_requirement_ha=row.area_ha,
            cropland_reallocation_area_ha=0.,additional_land_expansion_ha=0.,
            feasible_additional_land_expansion_ha=0.,feasible_land_requirement_ha=row.area_ha,
            land_gap_ha=0.,land_class=row.land_class,
            handoff_status='verified_origin_'+row.land_class+'_in_shared_national_land',source=row.source,
            notes='Actual occupied area at production origin; conversion sources are in the full land ledger.'))
    return pd.DataFrame(records)
