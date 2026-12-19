"""Physical origin portfolios for SCI R5 broad residues, in primary energy."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from bioenergy_sci import SOLID, LIQUOR, PACKAGE, PHYSICAL
from bioenergy_wood_supply import wood_demand_partitions, audit_wood_supply, clear_physical_wood_supply
from joint_residue_resources import ResidueLimit

LOGGING = "harvest_logging_residue"
GAS = {"municipal_biowaste_biogas", "wastewater_biogas"}
BIOGAS = {"animal_waste_biogas", "biogas_waste_feedstock"}
FIELD_COLLECTION = .85
FIELD_ENERGY_USE = .29


def physical_offers(year):
    """Interpolate extensive masses and energy separately, including observed zeroes."""
    data = pd.read_csv(PACKAGE/"supplemental_residues.csv.gz")
    year = min(year,2050)
    lo=year//5*5
    hi=min(lo+5,2050)
    keys=["country","feedstock","parent_commodity"]
    data["parent_commodity"]=data.parent_commodity.fillna("")
    cols=["recoverable_tdm","energy_ej","parent_production_t"]
    a=data.loc[data.source_year.eq(lo)].set_index(keys)[cols]
    if year==lo:
        return a.reset_index()
    b=data.loc[data.source_year.eq(hi)].set_index(keys)[cols]
    # Interpolate only offers with observations at both endpoints.
    a,b=a.align(b,join="inner")
    return (a+(b-a)*((year-lo)/(hi-lo))).reset_index()


def set_tonnes(frame, mass):
    frame["feedstock_demand_tdm"]=mass
    frame["feedstock_demand_t"]=mass/frame.dry_matter_fraction
    frame["energy_target_tj"]=mass*frame.lhv_gj_per_tdm/1000.
    return frame


def prepare_dispatch(inputs):
    """Reserve physical nonfarm supply, and pass the remaining regional requirement to the crop market."""
    from S3_0_ds_linear_regional import _predict_excluded_commodities
    land=inputs["land_accounting_options"]
    profile=land["sci_residue_profile"]
    future=profile.regional[profile.regional.year.isin(inputs["years"]) & profile.regional.year.ge(2025)]
    if future.empty or not future.broad_residues_target_ej.gt(0.).any():
        return None
    wood=land["bioenergy_wood_supply"]
    detail=wood["detail"].copy()
    countries=profile.country_regions
    feed=land["nonmarket_feed"]
    existing_limits=feed.get("joint_residue_limits",{})
    eligible={n.country for n in inputs["nodes"] if int(n.year)==inputs["hist_end_year"]}
    q0={(n.country,n.commodity):float(n.Q0) for n in inputs["nodes"] if int(n.year)==inputs["hist_end_year"]}
    fields=("nodes","dict_v3_path","population_by_country_year","income_mult_by_country_year","hist_end_year",
        "demand_method","nutrition_profile_xlsx","nutrition_profile_sheet","nutrition_indicator","nutrition_use_baseyear_for_future",
        "tax_unit_adder","feed_reduction_by","waste_reduction_by","losses_ratio_by","use_relative_price","relative_price_bounds",
        "price_bounds","price_bounds_mode","price_bounds_p0_mult","response_options")
    params={k:inputs[k] for k in fields}
    harvest_share=pd.read_csv(PACKAGE/"industrial_harvest_share.csv").set_index("M49_Country_Code").industrial_harvest_fraction_2020
    demands, sources, offers, new_limits, energy_rows={}, {}, [], {}, []
    source_minima={}
    activity_offers={}
    yields={(n.country,n.commodity,int(n.year)):float(n.Ymult) for n in inputs["nodes"]}
    coproduct_feed={}
    for (country,commodity,t,kind,_),coef in feed.get("coefficients",{}).items():
        if kind=="coproduct" and feed.get("coproduct_policy")=="static_reference_shares":
            by_parent=coproduct_feed.setdefault((country,t),{})
            by_parent[commodity]=by_parent.get(commodity,0.)+coef/1000.
    static_feed={}
    for (country,t,kind,_),kg in feed.get("background",{}).items():
        if kind=="coproduct" and feed.get("coproduct_policy")=="static_reference_shares":
            static_feed[country,t]=static_feed.get((country,t),0.)+kg/1000.
    boundary=json.loads((PHYSICAL/"residue_boundary_v1.json").read_text())["rows"]
    for year in inputs["years"]:
        if year<2025 or year<=inputs["hist_end_year"]:
            continue
        regional=profile.regional.loc[profile.regional.year.eq(year)].set_index("region")
        broad=regional.broad_residues_target_ej
        declared=regional.ag_residue_mtdm.notna()
        nonfarm_budget=(broad-regional.ag_residue_target_ej.where(declared,0.)).clip(lower=0.)
        def predict(partitions):
            return _predict_excluded_commodities(**params,excluded_commodities=["Roundwood"],
                    years=[inputs["hist_end_year"],year],demand_partitions=partitions)
        contract=wood["contract"]
        partitions,target=wood_demand_partitions(detail,contract,year=year,material_replacement={})
        market=predict(partitions)
        upper=audit_wood_supply(target,contract,market["Qs"],market["Qd"],year=year).set_index("country")
        known={SOLID:"solid_residue_available_tdm", LIQUOR:"black_liquor_available_tds"}
        probe=detail.copy()
        for name,col in known.items():
            ix=probe.year.eq(year)&probe.feedstock.eq(name)
            mass=probe.loc[ix,"M49_Country_Code"].map(upper[col])
            if mass.isna().any():
                raise ValueError(f"Active mill source has no independent supply measurement: {name}")
            probe.loc[ix,["feedstock_demand_tdm","feedstock_demand_t","energy_target_tj"]]=set_tonnes(probe.loc[ix].copy(),mass)[["feedstock_demand_tdm","feedstock_demand_t","energy_target_tj"]]
        maximum=clear_physical_wood_supply(probe,contract,predict,year=year)["ledger"].set_index("country")
        # Existing sawdust/black liquor and activity-independent observed use take precedence.
        # Gross-dependent waste/stock routes are reserved for competing uses when no lower supply is known.
        existing=detail[detail.year.eq(year)&detail.feedstock.isin(set(known)|BIOGAS)].copy()
        amounts=[]
        for row in existing.itertuples(index=False):
            country,name=row.M49_Country_Code,row.feedstock
            if name in known:
                mass=maximum.at[country,known[name]]
            else:
                a=land["bioenergy_noncrop_activity"].rows[country,name]
                if a["basis"]=="observed_energy_fixed_no_gross_source":
                    mass=a["historical_energy_tdm"]
                elif name=="animal_waste_biogas":
                    independent=sum(c["gross_tdm"] for c in a["components"] if not c["activities"])
                    mass=independent*min(1.,a["historical_energy_tdm"]/a["reference_gross_tdm"]) if a["reference_gross_tdm"] else 0.
                else:
                    mass=0.
                if a["reference_gross_tdm"]>0 and a["historical_energy_tdm"]>0:
                    # Build the same stock/processing activity and feed reservation
                    # that the independent postsolve noncrop account will recompute.
                    fraction=min(1.,a["historical_energy_tdm"]/a["reference_gross_tdm"])
                    fixed=0.
                    coeff={}
                    for component in a["components"]:
                        if not component["activities"]:
                            fixed+=component["gross_tdm"]
                        for act in component["activities"]:
                            item=act["commodity"]
                            ratio=act["weight"]/act["reference_quantity_t"]
                            if component["stock_basis"]:
                                ratio/=yields[country,item,year]
                            coeff[item]=coeff.get(item,0.)+component["gross_tdm"]*ratio
                    constraints=[(fixed*fraction,{j:v*fraction for j,v in coeff.items()})]
                    if name=="biogas_waste_feedstock":
                        net=dict(coeff)
                        for item,v in coproduct_feed.get((country,year),{}).items():
                            net[item]=net.get(item,0.)-v
                        base=fixed-static_feed.get((country,year),0.)
                        # A signed leftover can be negative with zero energy use.
                        # Open this source only if the linear leftover is nonnegative
                        # over nonnegative output, to preserve incumbent animal feed.
                        if base>=0 and min(net.values(),default=0.)>=0:
                            constraints.append((base,net))
                        else:
                            constraints=[]
                    if constraints:
                        activity_offers[country,year,name]=constraints
                        mass=0.
            amounts.append(mass)
        existing=set_tonnes(existing,pd.Series(amounts,index=existing.index))
        existing["region"]=existing.M49_Country_Code.map(countries)
        existing["maximum_tdm"]=existing.feedstock_demand_tdm
        existing["maximum_ej"]=existing.energy_target_tj/1e6
        available=existing.maximum_ej.sum()
        share=min(1.,nonfarm_budget.sum()/available) if available>0 else 0.
        existing=set_tonnes(existing,existing.maximum_tdm*share)
        fields=["feedstock_demand_tdm","feedstock_demand_t","energy_target_tj"]
        detail.loc[existing.index,fields]=existing[fields]
        # A smaller mill order displaces less industrial material. Its final
        # roundwood market can support fewer harvest residues, even abroad.
        harvest_market=maximum
        mills=existing.feedstock.isin(known)
        if existing.loc[mills,"feedstock_demand_tdm"].lt(existing.loc[mills,"maximum_tdm"]).any():
            harvest_market=clear_physical_wood_supply(detail,contract,predict,year=year)["ledger"].set_index("country")
        annual=physical_offers(year)
        annual=annual[annual.country.isin(eligible)&annual.recoverable_tdm.gt(0)].copy()
        logging=annual.feedstock.eq(LOGGING)
        production=(annual.loc[logging,"country"].map(harvest_market.roundwood_production_tdm)
                    *annual.loc[logging,"country"].map(harvest_share)).dropna()
        annual=annual.loc[~logging | annual.index.isin(production.index)].copy()
        ratio=(production*.385*.375/annual.loc[production.index,"recoverable_tdm"]).clip(upper=1.)
        annual.loc[production.index,["energy_ej","recoverable_tdm"]]=annual.loc[production.index,["energy_ej","recoverable_tdm"]].mul(ratio,axis=0)
        extended=annual[annual.parent_commodity.eq("")].copy()
        remaining=max(0.,nonfarm_budget.sum()-existing.energy_target_tj.sum()/1e6)
        extended["region"]=extended.country.map(countries)
        available=extended.energy_ej.sum()
        share=min(1.,remaining/available) if available>0 else 0.
        extended["used_tdm"]=extended.recoverable_tdm*share
        extended["used_ej"]=extended.energy_ej*share
        firm=(existing.groupby("region").energy_target_tj.sum()/1e6).add(
            extended.groupby("region").used_ej.sum(),fill_value=0.).reindex(broad.index,fill_value=0.)
        farm_min=regional.ag_residue_target_ej.where(declared,0.)
        nonfarm_min=(broad-farm_min).where(declared,0.)
        source_minima[year]=(float(farm_min.sum()),max(0.,float(nonfarm_min.sum()-firm.sum())))
        for region in broad.index:
            demands[region,year]=float(broad[region])
            energy_rows.append(dict(region=region,year=year,broad_target_ej=broad[region],
                firm_nonfarm_origin_ej=firm[region],reported_ag_ej=regional.at[region,"ag_residue_target_ej"] if declared[region] else np.nan))
        for row in existing.itertuples():
            offers.append((row.M49_Country_Code,year,row.feedstock,"",row.maximum_tdm,row.maximum_ej,row.feedstock_demand_tdm,row.energy_target_tj/1e6))
        for row in extended.itertuples():
            offers.append((row.country,year,row.feedstock,"",row.recoverable_tdm,row.energy_ej,row.used_tdm,row.used_ej))
        # A zero 2020 energy surplus does not exclude a documented producer.
        # Retain its original retention and competing-use deductions at actual output.
        for row in boundary:
            country,parent=row["country"],row["parent_commodity"]
            key=(country,year,parent)
            if country not in eligible or country not in countries or key in existing_limits:
                continue
            reference=q0.get((country,parent),0.)
            if reference<=0. and not row["finite_external"]:
                continue
            new_limits[key]=ResidueLimit(row["gross_reference_tdm"]*1000.,reference,row["removal_fraction"],
                row["competing_fixed_tdm"]*1000.,row["source"],row["competing_fraction"])
        crop=annual[annual.parent_commodity.ne("")].groupby(["country","parent_commodity"])[
            ["recoverable_tdm","energy_ej","parent_production_t"]].sum(min_count=1)
        for (country,parent),rec in crop.iterrows():
            key=(country,year,parent)
            if q0.get((country,parent),0.)<=0 or rec.parent_production_t<=0:
                continue
            if key in existing_limits or key in new_limits:
                raise ValueError(f"Supplemental field offer overlaps an existing energy parent: {key}")
            heat=rec.energy_ej*1e9/rec.recoverable_tdm
            source="LUT-Bioenergy Towards Sustainability field only; doi:10.5281/zenodo.15273606"
            reference=q0[country,parent]
            gross=reference*rec.recoverable_tdm/rec.parent_production_t*1000./(FIELD_COLLECTION*FIELD_ENERGY_USE)
            new_limits[key]=ResidueLimit(gross,reference,FIELD_COLLECTION,0.,source)
            sources[key]=(heat,float(rec.recoverable_tdm))
    portfolio=dict(regions=countries.to_dict(),targets=demands,extra=sources,activities=activity_offers,
                   field_energy_use_fraction=FIELD_ENERGY_USE,source_minima=source_minima,
                   variable_world_ej={y:float(g.broad_target_ej.sum()-g.firm_nonfarm_origin_ej.sum())
                                      for y,g in pd.DataFrame(energy_rows).groupby("year")} if energy_rows else {})
    if not demands:
        return None
    feed["joint_residue_limits"]={**existing_limits,**new_limits}
    feed["sci_portfolio"]=portfolio
    wood["detail"]=detail
    cols=["country","year","feedstock","parent_commodity","capacity_tdm","capacity_ej","used_tdm","used_ej"]
    plan=dict(offers=pd.DataFrame(offers,columns=cols),regional=pd.DataFrame(energy_rows),portfolio=portfolio)
    if inputs.get("output_dir"):
        out=Path(inputs["output_dir"]);out.mkdir(parents=True,exist_ok=True)
        plan["offers"].to_csv(out/"sci_residue_source_offers.csv",index=False)
        plan["regional"].to_csv(out/"sci_residue_regional_requirements.csv",index=False)
    return plan


def verify_portfolio(plan, ledger, activity):
    selected=ledger.loc[ledger.portfolio_region.notna()].copy()
    selected["crop_ej"]=selected.energy_tdm*selected.lhv_gj_per_tdm/1e9
    account=plan["regional"].set_index(["region","year"]).copy()
    account["farm_origin_ej"]=selected.groupby(["portfolio_region","year"]).crop_ej.sum().reindex(account.index,fill_value=0.)
    variable=pd.DataFrame(activity)
    account["activity_origin_ej"]=(variable.groupby(["region","year"]).used_ej.sum().reindex(account.index,fill_value=0.)
                                   if activity else 0.)
    account["nonfarm_origin_ej"]=account.firm_nonfarm_origin_ej+account.activity_origin_ej
    transfers=[]
    for year,rows in account.reset_index().groupby("year"):
        delivered,flows=residue_deliveries(rows.set_index("region"))
        account.loc[(slice(None),year),"actual_broad_ej"]=delivered.reindex(account.xs(year,level="year").index).to_numpy()
        transfers.append(flows.assign(year=year))
    account["energy_gap_ej"]=account.broad_target_ej-account.actual_broad_ej
    plan["deliveries"]=pd.concat(transfers,ignore_index=True)
    return account.reset_index()


def residue_deliveries(regional):
    """Allocate verified farm and nonfarm origin energy to the five use regions."""
    from bioenergy_sci import regional_deliveries
    broad=regional.broad_target_ej
    declared=regional.reported_ag_ej.notna()
    farm=regional.reported_ag_ej.fillna(0.)
    flexible=broad.where(~declared,0.)
    remaining=regional.farm_origin_ej.sum()-farm.sum()
    if remaining < -1e-7 or remaining>flexible.sum()+1e-7:
        raise ValueError(f"Origin agriculture energy cannot serve the reported SCI demand split: {remaining} EJ unassigned")
    if flexible.sum()>0.:
        farm=farm+flexible*np.clip(remaining/flexible.sum(),0.,1.)
    flows=[]
    for name,origin,target in (("farm",regional.farm_origin_ej,farm),("nonfarm",regional.nonfarm_origin_ej,broad-farm)):
        matrix=regional_deliveries(origin,target,atol=1e-7)
        flows.append(matrix.stack().rename("energy_ej").reset_index().assign(source_group=name))
    flows=pd.concat(flows,ignore_index=True)
    return flows.groupby("use_region").energy_ej.sum(),flows


def solved_residue_profile(profile, result):
    """Install consumed mass at origin before physical accounting and lifecycle calculations."""
    frame=profile.copy()
    offers=pd.DataFrame(result["sci_residue_offer_rows"])
    ledger=pd.DataFrame(result["bioenergy_residue_joint_ledger"])
    ledger=ledger[ledger.portfolio_region.notna()].copy()
    years=set(offers.year)
    crops=frame.year.isin(years)&frame.feedstock_category.eq("crop_residue")
    fields=ledger.loc[ledger.extra_field & ledger.energy_tdm.gt(0)].copy()
    existing=ledger.loc[~ledger.extra_field].set_index(["country","year","parent_commodity"]).energy_tdm
    base=frame[crops].copy()
    keys=pd.MultiIndex.from_frame(base[["M49_Country_Code","year","parent_commodity"]])
    if keys.duplicated().any():
        raise ValueError("Solved residue origin has duplicate SCI input rows")
    entrants=existing.loc[existing.gt(0.)].index.difference(keys)
    new_origins=[]
    for country,year,parent in entrants:
        prototype=base[base.parent_commodity.eq(parent)&base.year.eq(year)].iloc[0].copy()
        prototype["M49_Country_Code"]=country
        prototype["country_name"]=frame.loc[frame.M49_Country_Code.eq(country),"country_name"].iloc[0]
        prototype["source"]="Source-pinned domestic crop-residue inventory; regional procurement"
        tonnes=existing[country,year,parent]
        prototype["feedstock_demand_tdm"]=tonnes
        prototype["feedstock_demand_t"]=tonnes/prototype.dry_matter_fraction
        prototype["energy_target_tj"]=tonnes*prototype.lhv_gj_per_tdm/1000.
        new_origins.append(prototype)
    frame.loc[crops,["feedstock_demand_tdm","feedstock_demand_t","energy_target_tj"]]=set_tonnes(
        base,pd.Series(existing.reindex(keys,fill_value=0.).to_numpy(),index=base.index))[["feedstock_demand_tdm","feedstock_demand_t","energy_target_tj"]]
    firm=offers[offers.feedstock.isin({SOLID,LIQUOR}|BIOGAS)].set_index(["country","year","feedstock"])
    mask=frame.year.isin(years)&frame.feedstock.isin({SOLID,LIQUOR}|BIOGAS)
    old=frame[mask].copy()
    k=pd.MultiIndex.from_frame(old[["M49_Country_Code","year","feedstock"]])
    actual=firm.used_tdm.reindex(k)
    if actual.isna().any():
        raise ValueError("Missing firm offer for an existing SCI residual source")
    frame.loc[mask,["feedstock_demand_tdm","feedstock_demand_t","energy_target_tj"]]=set_tonnes(
        old,pd.Series(actual.to_numpy(),index=old.index))[["feedstock_demand_tdm","feedstock_demand_t","energy_target_tj"]]
    country_names=frame.drop_duplicates("M49_Country_Code").set_index("M49_Country_Code").country_name
    extra=offers[offers.feedstock.isin(GAS|{LOGGING}) & offers.used_tdm.gt(0.)].copy()
    extra["lhv_gj_per_tdm"]=extra.capacity_ej*1e9/extra.capacity_tdm
    extra["resource_available_tdm"]=extra.capacity_tdm
    extra["sustainable_fraction"]=1.
    extra["competing_use_tdm"]=0.  # published energy-eligible supply already nets collection and use restrictions
    extra["feedstock_category"]=np.where(extra.feedstock.eq(LOGGING),"forest_harvest_residue","waste_biomass")
    fields["feedstock"]="lut_field_"+fields.parent_commodity.str.replace(" ","_",regex=False).str.lower()
    fields["resource_available_tdm"]=fields.gross_residue_tdm
    fields["sustainable_fraction"]=fields.removal_fraction
    fields["competing_use_tdm"]=fields.feed_tdm+fields.competing_tdm
    fields["used_tdm"]=fields.energy_tdm
    fields["feedstock_category"]="agricultural_field_residue"
    new=pd.concat([extra,fields],ignore_index=True)
    if not new.empty:
        new["feedstock_demand_tdm"]=new.used_tdm
        new["energy_target_tj"]=new.used_tdm*new.lhv_gj_per_tdm/1000.
        new["feedstock_demand_t"]=new.used_tdm
        new["M49_Country_Code"]=new.country
        new["country_name"]=new.country.map(country_names)
        new["scenario"]=frame.scenario.iloc[0]
        new["energy_basis"]="primary"
        new["carrier"]=np.where(new.feedstock.isin(GAS),"biogas","solid biomass")
        new["market_link"]=False
        new["conversion_efficiency"]=new["dry_matter_fraction"]=1.
        new["source"]="LUT Towards Sustainability; doi:10.5281/zenodo.15273606; solved SCI R5 portfolio"
        # The existing S4 marginal displacement convention uses natural gas for
        # recovered gas and coal for woody/agricultural solids. No extra soil,
        # methane-avoidance or BECCS credit is attributed to these new sources.
        for col in ["ghg_direct_kgco2e_per_tdm","ghg_soil_kgco2e_per_tdm","ghg_avoided_kgco2e_per_tdm","beccs_capture_kgco2_per_tdm"]:
            new[col]=0.
        new["fossil_displacement_kgco2e_per_tj"]=np.where(new.feedstock.isin(GAS),56100.,94600.)
        new["notes"]="Technology proxy from project biogas/solid-residue coefficients; source-specific lifecycle emissions unmeasured."
        frame=pd.concat([frame,new],ignore_index=True)
    if new_origins:
        frame=pd.concat([frame,pd.DataFrame(new_origins)],ignore_index=True)
    return frame


def final_energy_accounts(profile, detail, output):
    """Verify regional primary energy actually served after every source finalizer."""
    keys=["region","year"]
    ref=profile.regional.loc[profile.regional.year.ge(2025)].set_index(keys)
    active=detail[detail.year.isin(ref.index.get_level_values("year"))].copy()
    active["region"]=active.M49_Country_Code.map(profile.country_regions)
    if active.loc[active.energy_target_tj.gt(0),"region"].isna().any():
        raise ValueError("A positive final energy activity has no SCI region")
    categories=active.feedstock_category
    active["group"]=np.select([categories.eq("first_generation_crop"),categories.eq("dedicated_energy_crop"),
        categories.eq("forest_biomass")],["first","second","other_primary"],default="broad_residues")
    positive=active.energy_target_tj.gt(0.)
    if active.loc[positive,"feasible_energy_supplied_tj"].isna().any():
        raise ValueError("A positive final SCI target lacks verified physical energy supply")
    groups=active.groupby(keys+["group"]).feasible_energy_supplied_tj.sum(min_count=1).unstack()/1e6
    account=ref[["first_target_ej","second_target_ej","other_primary_target_ej","broad_residues_target_ej","total_target_ej"]].copy()
    for group in ("first","second","other_primary","broad_residues"):
        account[group+"_supplied_ej"]=groups.reindex(columns=[group],fill_value=0.)[group].reindex(ref.index,fill_value=0.).fillna(0.)
    from bioenergy_sci import first_generation_deliveries
    reference=profile.detail[profile.detail.year.isin(active.year.unique())]
    crop_flows=first_generation_deliveries(active,reference,profile.country_regions,energy_column="feasible_energy_supplied_tj")
    crop_flows.to_csv(Path(output)/"bioenergy_sci_first_generation_deliveries.csv",index=False)
    account["first_supplied_ej"]=crop_flows.groupby(["use_region","year"]).energy_ej.sum().reindex(ref.index)
    flows=[]
    for year in ref.index.get_level_values("year").unique():
        residual=active[(active.year==year)&active.group.eq("broad_residues")].copy()
        residual["farm"]=residual.feedstock_category.isin(["crop_residue","agricultural_field_residue"])
        origin=residual.groupby(["region","farm"]).feasible_energy_supplied_tj.sum().unstack(fill_value=0.)/1e6
        regional=ref.xs(year,level="year").copy()
        regional["farm_origin_ej"]=origin.reindex(index=regional.index,columns=[True],fill_value=0.).iloc[:,0]
        regional["nonfarm_origin_ej"]=origin.reindex(index=regional.index,columns=[False],fill_value=0.).iloc[:,0]
        regional["reported_ag_ej"]=regional.ag_residue_target_ej.where(regional.ag_residue_mtdm.notna())
        regional["broad_target_ej"]=regional.broad_residues_target_ej
        delivered,transfer=residue_deliveries(regional)
        account.loc[(slice(None),year),"broad_residues_supplied_ej"]=delivered.reindex(regional.index).to_numpy()
        flows.append(transfer.assign(year=year))
    pd.concat(flows,ignore_index=True).to_csv(Path(output)/"bioenergy_sci_residue_deliveries.csv",index=False)
    account["total_supplied_ej"]=account[[c for c in account if c.endswith("_supplied_ej")]].sum(axis=1)
    deviations=pd.DataFrame({g:account[g+"_supplied_ej"]-account[g+"_target_ej"] for g in ("first","second","other_primary","broad_residues","total")})
    account["largest_absolute_error_ej"]=deviations.abs().max(axis=1)
    account.to_csv(Path(output)/"bioenergy_sci_final_energy_by_region.csv")
    if not np.allclose(deviations,0.,atol=1e-7,rtol=0.):
        raise ValueError("Final SCI physical energy misses its regional target; see bioenergy_sci_final_energy_by_region.csv")
    return account
