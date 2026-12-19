"""Whole SCI pathways, crop-generation calibration and country biomass accounts."""
from __future__ import annotations
from config_paths import get_data_path

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from energy_plantations import GRASS, PROXY, SITES, plantation_sites
from S0_53_prepare_bioenergy_scenarios import TRAJECTORY_PERCENTILES, trajectory_value
from config_paths import get_input_base

BIOENERGY = Path(get_data_path('bioenergy'))
PACKAGE = BIOENERGY / "bioenergy_sci_v1"
PHYSICAL = BIOENERGY / "bioenergy_physical_v196"
WOOD = "fuelwood_forest_biomass"
SOLID = "solid_wood_processing_residue"
LIQUOR = "black_liquor_forest_industrial_residue"
CHAR = "charcoal_woody_biomass"
LHV = {SOLID:18., WOOD:18., LIQUOR:14., CHAR:29., "animal_waste_biogas":15., "biogas_waste_feedstock":15.}


def active(cfg):
    if cfg.get("bioenergy_enabled") and cfg.get("bioenergy_profile_source","legacy") not in {"sci","legacy"}:
        raise ValueError("bioenergy_profile_source must be sci or legacy")
    return (bool(cfg.get("bioenergy_enabled")) and cfg.get("bioenergy_profile_source")=="sci"
            and not cfg.get("bioenergy_scenario_path"))


def plantation_identity(cfg):
    management = cfg.get("bioenergy_woody_management","production_forest")
    if management not in {"production_forest","agricultural_coppice"}:
        raise ValueError("Unknown woody bioenergy land management: "+str(management))
    digest = hashlib.sha256((PACKAGE/"manifest.json").read_bytes())
    if management=="production_forest":
        digest.update(b"production_forest_v1")
        digest.update(SITES.read_bytes())
        if cfg.get("bioenergy_existing_plantation_available_path"):
            digest.update(Path(cfg["bioenergy_existing_plantation_available_path"]).read_bytes())
    return digest.hexdigest()


def physical_settings(cfg):
    """SCI needs origin land, parent-crop residues and independent physical wood accounts."""
    settings = dict(cfg)
    if cfg.get("bioenergy_enabled") and cfg.get("bioenergy_woody_management","production_forest")=="production_forest":
        digest=hashlib.sha256(SITES.read_bytes())
        if cfg.get("bioenergy_existing_plantation_available_path"):
            digest.update(Path(cfg["bioenergy_existing_plantation_available_path"]).read_bytes())
        settings["bioenergy_plantation_input_sha256"]=digest.hexdigest()
    if not active(cfg):
        return settings
    if settings.get("demand_method","nutrition")=="nutrition":
        # Resource-price feedback requires a market supply response. Preserve
        # the nutrition anchor and enable the existing compatible demand method.
        settings["demand_method"]="nutrition_anchor"
    settings["zero_price_shutdown_enabled"]=False
    bounds_name=("relative_price_bounds" if settings.get("use_relative_price") else
                 "price_bounds_p0_mult" if settings.get("price_bounds_mode","p0_mult")=="p0_mult" else "price_bounds")
    bounds=settings.get(bounds_name)
    if bounds is not None and bounds[0]==0:
        floor={"price_bounds_p0_mult":1e-4,"relative_price_bounds":1e-8,"price_bounds":1e-6}[bounds_name]
        settings[bounds_name]=(floor,bounds[1])
    return {**settings, "bioenergy_quantity_basis":"energy_target", "bioenergy_dedicated_crop_supply_mode":"cropland_trade",
            "bioenergy_residue_supply_mode":"parent_output", "bioenergy_residue_boundary_mode":"source_consistent",
            "bioenergy_residue_mix_mode":"input", "bioenergy_residue_trade_mode":"pooled_trade",
            "economic_price_feedback":"resource_trade_network", "bioenergy_wood_supply_mode":"physical_activity",
            "bioenergy_noncrop_supply_mode":"activity_scaled_historical_use",
            "bioenergy_residue_boundary_path":str(PHYSICAL/"residue_boundary_v1.json"),
            "bioenergy_historical_crop_reference_path":str(PHYSICAL/"historical_crop_reference_2020.csv"),
            "bioenergy_wood_supply_contract_path":str(PACKAGE/"wood_supply.json"),
            "bioenergy_noncrop_supply_contract_path":str(PHYSICAL/"activity_supply_v1.json"),
            "bioenergy_sci_package_sha256":plantation_identity(cfg)}


def select_path(cfg, label):
    tier = str(label).lower().strip().removesuffix("_bioenergy")
    temp = str(cfg.get("bioenergy_temperature","2d")).strip().upper()
    mode = cfg.get("bioenergy_pathway_mode","median")
    if tier not in {"low","medium","high"} or temp not in {"1.5D","2D"} or mode not in {"median","sample"}:
        raise ValueError(f"Unsupported SCI profile {tier=}, {temp=}, {mode=}")
    manifest_bytes = (PACKAGE/"manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    for name, expected in manifest["sha256"].items():
        with (PACKAGE/name).open("rb") as file:
            if hashlib.file_digest(file,"sha256").hexdigest()!=expected:
                raise ValueError("SCI input differs from its source manifest: "+name)
    candidates = pd.read_csv(PACKAGE/"candidates.csv")
    pool = candidates[(candidates.temperature==temp)&(candidates.tier==tier)&candidates.eligible_draw].sort_values("path_id")
    draw = {}
    if mode == "sample":
        seed = int(cfg.get("bioenergy_path_seed",42))
        sample = int(cfg.get("bioenergy_sample_id",0))
        if min(seed,sample)<0:
            raise ValueError("SCI seed and sample ID must be nonnegative integers")
        row = pool.iloc[np.random.default_rng(np.random.SeedSequence([seed,sample])).integers(len(pool))]
        draw = {"seed":seed,"sample_id":sample}
    else:
        row = candidates[(candidates.temperature==temp)&(candidates.tier==tier)&candidates.representative].iloc[0]
    return dict(temperature=temp,tier=tier,mode=mode,path_id=row.path_id,model=row.model,scenario=row.scenario,
                future_crop_alignment="IAMC R5", generation_basis="share of crop primary energy demand (EJ)",
                supply_geography="physical origin with interregional trade", historical_calibration="FAOSTAT country consumption",
                eligible_paths=len(pool),package_sha256=plantation_identity(cfg),
                woody_management=cfg.get("bioenergy_woody_management","production_forest"),
                existing_plantation_path=str(cfg["bioenergy_existing_plantation_available_path"]) if cfg.get("bioenergy_existing_plantation_available_path") else None,**draw)


@dataclass
class SCIProfile:
    detail: pd.DataFrame
    regional: pd.DataFrame
    suppliers: pd.DataFrame
    overlaps: pd.DataFrame
    selection: dict
    country_regions: pd.Series
    forest_sites: pd.DataFrame | None = None


def make_profile(selection, years):
    years = sorted(set(map(int,years)))
    if not years or min(years)<2021 or max(years)>2100:
        raise ValueError(f"SCI supports future model years from 2021 through 2100: {years}")
    countries = pd.read_csv(PACKAGE/"countries.csv").set_index("country")
    first = pd.read_csv(PACKAGE/"first_generation.csv")
    second = pd.read_csv(PACKAGE/"dedicated_crops.csv")
    sites = None
    if selection.get("woody_management","production_forest")=="production_forest":
        sites = plantation_sites(selection.get("existing_plantation_path"))
        # Markets use two representatives. Raw species observations remain in the source dataset.
        areas = sites[[s+"_ha" for s in "CGOF"]]
        available = areas.sum(axis=1)
        mass = sum((areas[s+"_ha"]*sites[s+"_yield_tdm_ha"]).where(areas[s+"_ha"]>0,0.) for s in "CGOF")
        forest = pd.DataFrame({"suitable_ha":available,"yield_tdm_per_ha":mass/available.where(available>0)})
        forest = forest.loc[available.gt(0)].reset_index()
        cost = second.loc[second.feedstock.eq(PROXY),"annual_cost_eur2010_ha"].unique().item()
        forest = forest.assign(feedstock=PROXY,bit=1,annual_cost_eur2010_ha=cost,
                               unit_cost_eur2010_tdm=cost/forest.yield_tdm_per_ha)
        second = pd.concat([second[second.feedstock.eq(GRASS)],forest],ignore_index=True)
    ag = pd.read_csv(PACKAGE/"agricultural_residues.csv")
    other = pd.read_csv(PACKAGE/"noncrop.csv")
    hist = pd.read_csv(PACKAGE/"historical_2023.csv").set_index("country")
    for frame in [first,second,ag,other]:
        frame["region"] = frame.country.map(countries.region)
    first["weight_e"] = first.weight_tdm * first.lhv_gj_per_tdm
    first["weight"] = first.weight_e / first.groupby("region").weight_e.transform("sum")
    first_heat = first.groupby("region").weight_e.sum() / first.groupby("region").weight_tdm.sum()
    crop_heats = first.drop_duplicates("feedstock").set_index("feedstock").lhv_gj_per_tdm
    second["potential"] = second.suitable_ha * second.yield_tdm_per_ha / second.unit_cost_eur2010_tdm
    second["weight"] = second.potential / second.potential.sum()
    ag["weight_e"] = ag.reference_tdm * 17.
    other["weight_e"] = other.reference_tdm * other.feedstock.map(LHV)
    primary = other[other.feedstock.eq(WOOD)].copy()
    other = other[~other.feedstock.eq(WOOD)].copy()
    for frame in [ag,other,primary]:
        frame["weight"] = frame.weight_e / frame.groupby("region").weight_e.transform("sum")
    ag_reference = ag.groupby("region").weight_e.sum()
    ag_fraction = ag_reference / (ag_reference+other.groupby("region").weight_e.sum())
    history = hist.sum(axis=1,min_count=1)
    # A missing carrier does not establish zero use. Use countries reporting
    # both carriers to estimate the regional split when a national split is unknown.
    paired_wood = hist[["Charcoal","Fuelwood"]].dropna()
    charcoal_share = paired_wood.Charcoal / paired_wood.sum(axis=1).replace(0,np.nan)
    regional_wood = paired_wood.groupby(countries.region).sum()
    regional_charcoal = regional_wood.Charcoal / regional_wood.sum(axis=1).replace(0,np.nan)
    primary["charcoal_share"] = primary.country.map(charcoal_share).fillna(primary.region.map(regional_charcoal))
    # SCI gives regional crop demand. Allocate the region's net imports to
    # observed energy users, including importers with no suitable domestic land.
    importers = history[history.gt(0)].rename("observed_tj").reset_index()
    importers["region"] = importers.country.map(countries.region)
    importers["weight"] = importers.observed_tj / importers.groupby("region").observed_tj.transform("sum")
    temp, tier = selection["temperature"],selection["tier"]
    raw = pd.read_csv(PACKAGE/"paths.csv.gz")
    raw = raw[raw.temperature.eq(temp)&raw.path_id.eq(selection["path_id"])].drop(columns=["temperature","path_id"])
    medians = pd.read_csv(PACKAGE/"crop_medians.csv").query("temperature==@temp")
    medians = medians.pivot(index="year",columns="region",values="second_energy_share")
    # Country carrier consumption calibrates the 2023 anchor. Preserve every leaf
    # country and carrier before transitioning to the first integrated SCI point.
    all_detail, all_regional, all_supply = [], [], []
    hist_detail = None
    if min(years)<2025:
        hist_detail = historical_targets(hist, first, ag, countries)
    for year in years:
        refyear = max(2025,year)
        lo, hi = refyear//5*5, min(2100,(refyear+4)//5*5)
        low = raw[raw.year.eq(lo)].set_index("region").drop(columns="year")
        high = raw[raw.year.eq(hi)].set_index("region").drop(columns="year")
        profile = low if lo==hi else low+(high-low)*((refyear-lo)/(hi-lo))
        r = profile.drop(index="World").copy()
        target = trajectory_value("primary_bioenergy_ej_yr",TRAJECTORY_PERCENTILES[tier+"_bioenergy"],refyear)
        if refyear<2030:
            target=np.interp(refyear,[2023,2030],[history.sum()/1e6,target])
        scale = target/r.total_ej.sum()
        r["total_target_ej"] = r.total_ej*scale
        # Remove only accepted source rounding before partitioning the regional total.
        crop = ((r.first_ej+r.second_ej)*scale).clip(upper=r.total_target_ej)
        broad = (r.residues_ej*scale).clip(upper=r.total_target_ej-crop)
        crop_native = r.first_ej + r.second_ej
        raw_share = r.second_ej / crop_native.where(crop_native.gt(0))
        median_share = medians.loc[lo] if lo==hi else medians.loc[lo]+(medians.loc[hi]-medians.loc[lo])*(refyear-lo)/(hi-lo)
        share = median_share if selection["mode"]=="median" else raw_share
        r["selected_second_energy_share"] = raw_share
        r["median_second_energy_share"] = median_share
        r["generation_calibration"] = ("regional ensemble median of paired primary-energy shares"
                                       if selection["mode"]=="median" else "selected whole-path regional primary-energy shares")
        r["second_target_ej"] = (crop*share).where(crop.gt(0),0.)
        r["first_target_ej"] = crop-r.second_target_ej
        r["first_target_tdm"] = r.first_target_ej/first_heat*1e9
        r["second_target_tdm"] = r.second_target_ej/18.*1e9
        r["broad_residues_target_ej"] = broad
        reported = r.ag_residue_mtdm
        r["ag_residue_basis"] = np.where(reported.notna(),"SCI agricultural dry mass","regional source-capacity mix")
        r["ag_residue_target_ej"] = (reported*.017*scale).where(reported.notna(),broad*ag_fraction).clip(upper=broad)
        r["forest_other_residue_target_ej"] = broad-r.ag_residue_target_ej
        remainder = (r.total_target_ej-crop-broad).clip(lower=0)
        # A closed source row can leave a few ULPs after scaling EJ. Those
        # bits must not create a new country-level fuelwood obligation.
        roundoff = 8*np.finfo(float).eps*r.total_target_ej
        r["other_primary_target_ej"] = remainder.where(remainder>roundoff,0.)
        r["native_energy_scale"] = scale
        first_rows = first.copy()
        first_rows["energy_target_tj"] = first_rows.weight*first_rows.region.map(r.first_target_ej)*1e6
        first_rows["coproduct_feed_credit_tdm"] = first_rows.energy_target_tj*1000/first_rows.lhv_gj_per_tdm*first_rows.coproduct_feed_credit_ratio
        # Observed physical yields and suitability provide a numerical start only.
        # Every generation-2 species has the same sourced 18 GJ/tDM heat value.
        # The land market can change the entire species and origin composition.
        supply = second.copy()
        consumption = r.second_target_tdm
        supply["production_reference_tdm"] = supply.weight * consumption.sum()
        production = supply.groupby("region").production_reference_tdm.sum()
        species_mix = supply.groupby("feedstock").weight.sum().rename("species_share")
        sc = importers[["country","region","weight"]].merge(species_mix.reset_index(),how="cross")
        sc["energy_target_tj"] = sc.weight * sc.species_share * sc.region.map(r.second_target_ej)*1e6
        sc = sc.merge(supply[["country","feedstock","yield_tdm_per_ha"]],how="left",on=["country","feedstock"])
        r["production_reference_tdm"] = production
        r["native_land_scaled_ha"] = r.crop_land_mha*1e6*scale
        r["native_land_at_model_production_ha"] = r.crop_land_mha*production/r.crop_production_mtdm.where(r.crop_production_mtdm.gt(0))
        for frame,col in [(ag,"ag_residue_target_ej"),(other,"forest_other_residue_target_ej"),
                          (primary,"other_primary_target_ej")]:
            frame["energy_target_tj"] = frame.weight * frame.region.map(r[col])*1e6
        logs = primary.copy()
        logs["energy_target_tj"] *= 1-logs.charcoal_share
        charcoal = primary.copy()
        charcoal["feedstock"] = CHAR
        charcoal["energy_target_tj"] *= charcoal.charcoal_share
        rows = pd.concat([first_rows,sc,ag,other,logs,charcoal],ignore_index=True)
        if rows.energy_target_tj.isna().any():
            raise ValueError("Missing country allocation weight for SCI regional demand")
        rows = rows[["country","feedstock","energy_target_tj","coproduct_feed_credit_tdm","coproduct_feed_commodity",
                     "yield_tdm_per_ha","parent_commodity"]].copy()
        alpha = np.clip((year-2023)/2.,0.,1.)
        if alpha<1:
            rows["energy_target_tj"] *= alpha
            rows["coproduct_feed_credit_tdm"] *= alpha
            anchor_history = hist
            if year<2023:
                earlier = pd.read_csv(PACKAGE/"historical_pre2023.csv")
                anchor_history = earlier[earlier.year.eq(year)].drop(columns="year").set_index("country")
            base = historical_targets(anchor_history,first,ag,countries) if year<2023 else hist_detail.copy()
            base["energy_target_tj"] *= 1-alpha
            # Historical carriers include first-generation crop fuels; the SCI
            # contribution to the dedicated crop market starts after 2023.
            crop_base = base[base.feedstock.isin(crop_heats.index)]
            by_region = crop_base.country.map(countries.region)
            anchor_ej = crop_base.energy_target_tj.groupby(by_region).sum()/1e6
            anchor_dm = (crop_base.energy_target_tj*1000/crop_base.feedstock.map(crop_heats)).groupby(by_region).sum()
            r["first_target_ej"] = r.first_target_ej*alpha + anchor_ej.reindex(r.index,fill_value=0.)
            r["first_target_tdm"] = r.first_target_tdm*alpha + anchor_dm.reindex(r.index,fill_value=0.)
            r[["second_target_ej","second_target_tdm","production_reference_tdm","native_land_at_model_production_ha"]] *= alpha
            # The country anchor already includes its (1 - alpha) transition weight.
            for target_column, feedstocks in (
                ("ag_residue_target_ej", ag.feedstock),
                ("forest_other_residue_target_ej", other.feedstock),
                ("other_primary_target_ej", [WOOD, CHAR]),
            ):
                observed = base.loc[base.feedstock.isin(feedstocks)]
                anchor_by_region = observed.groupby(observed.country.map(countries.region)).energy_target_tj.sum() / 1e6
                r[target_column] = r[target_column]*alpha + anchor_by_region.reindex(r.index, fill_value=0.)
            r["broad_residues_target_ej"] = r.ag_residue_target_ej + r.forest_other_residue_target_ej
            for label in ("ag_residue_basis", "generation_calibration"):
                r[label] = ("FAOSTAT historical carriers with regional feedstock mix" if alpha==0
                            else "FAOSTAT historical carriers blended with " + r[label])
            rows = pd.concat([rows,base]).groupby(["country","feedstock"],as_index=False).agg(
                energy_target_tj=("energy_target_tj","sum"),coproduct_feed_credit_tdm=("coproduct_feed_credit_tdm",lambda x:x.sum(min_count=1)),
                coproduct_feed_commodity=("coproduct_feed_commodity","first"),yield_tdm_per_ha=("yield_tdm_per_ha","first"),
                parent_commodity=("parent_commodity","first"))
        crop_energy = r.first_target_ej + r.second_target_ej
        r["target_second_energy_share"] = r.second_target_ej / crop_energy.where(crop_energy.gt(0))
        r["calibration_weight_2023"] = 1-alpha
        anchor = anchor_history.sum(axis=1,min_count=1) if alpha<1 else history
        r["actual_target_ej"] = r.total_target_ej*alpha+(1-alpha)*anchor.groupby(countries.region).sum().reindex(r.index)/1e6
        if alpha<1:
            r["total_target_ej"] = r.actual_target_ej
        realised = rows.energy_target_tj.groupby(rows.country.map(countries.region)).sum().reindex(r.index)/1e6
        if not np.allclose(realised,r.actual_target_ej,rtol=1e-10,atol=1e-8):
            raise ValueError(f"Country/R5 energy mismatch at {year}: {realised-r.actual_target_ej}")
        all_detail.append(rows.assign(year=year))
        all_regional.append(r.reset_index().assign(year=year))
        supply["production_reference_tdm"] *= alpha
        all_supply.append(supply.assign(year=year))
    rows = pd.concat(all_detail,ignore_index=True)
    solid = rows.feedstock.eq(SOLID)
    capacities = other[other.feedstock.eq(SOLID)].set_index("country").reference_tdm
    rows.loc[solid,"resource_available_tdm"] = rows.loc[solid,"country"].map(capacities)
    rows.loc[solid,"sustainable_fraction"] = 1.
    rows.loc[solid,"competing_use_tdm"] = 0.  # served tonnes are debited to the material replacement account
    wood_technology=pd.read_csv(PACKAGE/"solid_wood_parameters.csv").iloc[0]
    for field in wood_technology.index.difference(["source","feedstock"]):
        rows.loc[solid,field] = wood_technology[field]
    rows.loc[solid,"notes"]="Mill residues; reference gross screen, displaced material backfilled in roundwood; existing woody solid conversion coefficients."
    detail = format_rows(rows,countries,tier,selection["path_id"])
    regional = regional_crop_accounts(detail,pd.concat(all_regional,ignore_index=True),countries.region)
    return SCIProfile(detail,regional,pd.concat(all_supply,ignore_index=True),
                      pd.read_csv(PACKAGE/"suitability_overlap.csv"),selection,countries.region,sites)


def regional_deliveries(supply: pd.Series, demand: pd.Series, *, atol: float) -> pd.DataFrame:
    """Clear a fungible commodity. Keep local use first and distribute surpluses pro rata."""
    if not supply.index.is_unique or not demand.index.is_unique or not supply.index.isin(demand.index).all():
        raise ValueError("Physical transfers require unique SCI regions for every origin and destination")
    if not np.isfinite(supply).all() or not np.isfinite(demand).all() or (supply < 0).any() or (demand < 0).any():
        raise ValueError("Physical transfers require finite, nonnegative regional quantities")
    supply = supply.reindex(demand.index,fill_value=0.)
    if not np.isclose(supply.sum(), demand.sum(),rtol=1e-9,atol=atol):
        raise ValueError(f"Physical supply {supply.to_dict()} cannot clear demand {demand.to_dict()}")
    # Any within-tolerance arithmetic residual stays visible at the receiving end.
    destinations = demand * (supply.sum()/demand.sum()) if demand.sum()>0 else demand
    local = np.minimum(supply,destinations)
    surplus = (supply-local).clip(lower=0.)
    imports = (destinations-local).clip(lower=0.)
    flows = pd.DataFrame(np.diag(local),index=demand.index,columns=demand.index)
    if imports.sum()>0.:
        flows += np.outer(surplus,imports/imports.sum())
    return flows.rename_axis(index="origin_region",columns="use_region")


def first_generation_deliveries(detail, reference, country_regions, *, energy_column):
    """Trace actual primary-energy equivalents to R5 demand at the base-period crop mix."""
    keys=["feedstock","year","region"]
    sources=detail.loc[detail.feedstock_category.eq("first_generation_crop")].copy()
    sources["region"]=sources.M49_Country_Code.map(country_regions)
    origins=sources.groupby(keys)[energy_column].sum(min_count=1)/1e6
    crops=reference.loc[reference.feedstock_category.eq("first_generation_crop")].copy()
    crops["region"]=crops.M49_Country_Code.map(country_regions)
    demand=crops.groupby(keys).energy_target_tj.sum()/1e6
    heat=crops.groupby("feedstock").lhv_gj_per_tdm.first()
    regions=pd.Index(country_regions.unique(),name="region")
    transfers=[]
    for (feedstock,year),target in demand.groupby(level=["feedstock","year"]):
        key=(feedstock,year)
        source=origins.loc[key].reindex(regions,fill_value=0.)
        matrix=regional_deliveries(source,target.droplevel([0,1]).reindex(regions,fill_value=0.),atol=1e-8)
        flows=matrix.stack().rename("energy_ej").reset_index()
        flows["tdm"]=flows.energy_ej*1e9/heat[feedstock]
        transfers.append(flows.assign(feedstock=feedstock,year=year))
    return pd.concat(transfers,ignore_index=True)


def regional_crop_accounts(
    detail: pd.DataFrame, regional: pd.DataFrame, country_regions: pd.Series, *, demand_reference=None
) -> pd.DataFrame:
    """Compare crop energy and dry mass only after summing model uses within each IAMC R5."""
    accounts = regional.set_index(["region", "year"], verify_integrity=True).copy()
    for generation, category in (("first", "first_generation_crop"), ("second", "dedicated_energy_crop")):
        rows = detail.loc[detail.feedstock_category.eq(category)]
        regions = rows.M49_Country_Code.map(country_regions)
        if regions.isna().any():
            raise ValueError("Crop consumers missing an IAMC R5 assignment")
        amounts = rows[["energy_target_tj", "feedstock_demand_tdm"]]
        if amounts.isna().any().any():
            raise ValueError(f"Missing modeled {generation}-generation energy or dry mass for regional accounting")
        totals = amounts.groupby([regions.rename("region"), rows.year]).sum()
        if generation=="first" and demand_reference is not None:
            flows=first_generation_deliveries(detail,demand_reference,country_regions,energy_column="energy_target_tj")
            totals=flows.rename(columns={"use_region":"region","tdm":"feedstock_demand_tdm"}).groupby(["region","year"]).agg(
                energy_target_tj=("energy_ej","sum"),feedstock_demand_tdm=("feedstock_demand_tdm","sum"))
            totals["energy_target_tj"]*=1e6
        if not totals.index.difference(accounts.index).empty:
            raise ValueError("Crop use outside the selected SCI regions or years")
        totals = totals.reindex(accounts.index, fill_value=0.)
        for unit, actual in (("ej", totals.energy_target_tj / 1e6), ("tdm", totals.feedstock_demand_tdm)):
            target = accounts[f"{generation}_target_{unit}"]
            accounts[f"{generation}_allocated_{unit}"] = actual
            matches = np.isclose(actual, target, rtol=1e-9, atol=1e-8 if unit == "ej" else .01)
            if not matches.all():
                residual = (actual - target).loc[~matches].to_dict()
                raise ValueError(f"R5 {generation}-generation {unit} allocated minus target: {residual}")
    return accounts.reset_index()


def historical_targets(history, first, ag, countries):
    from S0_53_prepare_bioenergy_scenarios import CARRIER_TO_FEEDSTOCK
    rows = []
    for carrier,spec in CARRIER_TO_FEEDSTOCK.items():
        observed = history[carrier].dropna()
        observed = observed[observed>0].rename("energy_target_tj").rename_axis("country").reset_index()
        # Retain actual observed consuming countries, including net importers.
        if spec.feedstock_category=="first_generation_crop":
            mix = first[first["class"].eq("oil") if carrier in {"Biodiesel","Bio jet kerosene"} else first["class"].ne("oil")]
            mix = mix.groupby(["region","feedstock"],as_index=False).weight_e.sum()
        elif spec.feedstock_category=="crop_residue":
            mix = ag.groupby(["region","feedstock"],as_index=False).weight_e.sum()
        else:
            rows.append(observed.assign(feedstock=spec.feedstock))
            continue
        mix["weight"] = mix.weight_e / mix.groupby("region").weight_e.transform("sum")
        observed["region"] = observed.country.map(countries.region)
        allocated = observed.merge(mix,on="region",how="left")
        allocated["energy_target_tj"] *= allocated.weight
        rows.append(allocated)
    return pd.concat(rows).groupby(["country","feedstock"],as_index=False).energy_target_tj.sum()


def format_rows(rows,countries,tier,path_id):
    from S0_53_prepare_bioenergy_scenarios import FIRST_GENERATION_CROP_MIX
    first = {v["feedstock"]:v for v in FIRST_GENERATION_CROP_MIX}
    rows["scenario"] = tier+"_bioenergy"
    rows["country_name"] = rows.country.map(countries.country_name)
    rows["source"] = np.select(
        [rows.year.le(2023),rows.year.eq(2024)],
        ["FAOSTAT national carrier observations; modeled feedstock split",
         "FAOSTAT national anchor and SCI R5 transition / "+path_id],
        default="SCI 2025 v1.0 R5 / "+path_id+"; modeled country allocation")
    rows["energy_basis"] = "primary"
    rows["conversion_efficiency"] = 1.
    rows["dry_matter_fraction"] = rows.feedstock.map({k:v["dry_matter_fraction"] for k,v in first.items()}).fillna(1.)
    rows["lhv_gj_per_tdm"] = rows.feedstock.map({**LHV,**{k:v["lhv_gj_per_tdm"] for k,v in first.items()}})
    dedicated = rows.feedstock.str.endswith("_energy_crop")
    rows.loc[dedicated,"lhv_gj_per_tdm"] = 18.
    crop_residue = rows.lhv_gj_per_tdm.isna()
    rows.loc[crop_residue,"lhv_gj_per_tdm"] = 17.
    rows["market_link"] = rows.feedstock.isin(first)
    rows["model_commodity"] = rows.feedstock.map({k:v["model_commodity"] for k,v in first.items()})
    rows["feedstock_category"] = np.select([dedicated,crop_residue,rows.market_link,rows.feedstock.isin([SOLID,LIQUOR]),
        rows.feedstock.isin([WOOD,CHAR]),rows.feedstock.eq("animal_waste_biogas")],
        ["dedicated_energy_crop","crop_residue","first_generation_crop","forest_industrial_residue","forest_biomass","animal_waste"],
        default="waste_biomass")
    rows["carrier"] = np.select([rows.market_link,rows.feedstock_category.isin(["animal_waste","waste_biomass"])],
                                ["liquid biofuel","biogas"],default="solid biomass")
    rows["feedstock_demand_tdm"] = rows.energy_target_tj*1000/rows.lhv_gj_per_tdm
    rows["feedstock_demand_t"] = rows.feedstock_demand_tdm/rows.dry_matter_fraction
    # A processor may enter with zero reference throughput. Its physical
    # coproduct yield still applies to each tonne actually processed.
    rows["processing_credit_yield"] = rows.feedstock.map({k:v["coproduct_feed_credit_ratio"] for k,v in first.items()})
    future_first = rows.year.gt(2023) & rows.market_link
    crops = rows.loc[future_first]
    rows.loc[future_first,"coproduct_feed_credit_tdm"] = crops.feedstock_demand_tdm*crops.processing_credit_yield
    rows.loc[future_first,"coproduct_feed_commodity"] = crops.feedstock.map({k:v["coproduct_feed_commodity"] for k,v in first.items()})
    return rows.rename(columns={"country":"M49_Country_Code"})
