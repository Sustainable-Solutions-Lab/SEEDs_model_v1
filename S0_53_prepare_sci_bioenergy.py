"""Rebuild the compact SCI country and pathway inputs from the project source data."""
from __future__ import annotations
from config_paths import get_data_path

import argparse
import hashlib
import json
import re
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd

from S0_53_prepare_bioenergy_scenarios import TRAJECTORY_PERCENTILES, trajectory_value
from config_paths import get_feed_reference_base, get_input_base

BIO = Path(get_data_path('bioenergy'))
PACKAGE = BIO / "bioenergy_sci_v1"
SCI = BIO / "Raw" / "SCI_2025"
PHYSICAL = BIO / "bioenergy_physical_v196"
KEY = ["Model", "Scenario"]
R5 = ["Asia (R5)", "Latin America (R5)", "Middle East & Africa (R5)",
      "OECD & EU (R5)", "Reforming Economies (R5)"]
YEARS = list(range(2020, 2101, 5))
MATCH_YEARS = [2030, 2050, 2080]
PE = "Primary Energy|Biomass"
AG = "Agricultural Demand|Crops|Bioenergy"
VARIABLES = {
    PE: ("total_ej", "EJ/yr"), PE + "|1st Generation": ("first_ej", "EJ/yr"),
    PE + "|Energy Crops": ("second_ej", "EJ/yr"), PE + "|Residues": ("residues_ej", "EJ/yr"),
    AG: ("crop_mtdm", "million t DM/yr"), AG + "|1st Generation": ("first_mtdm", "million t DM/yr"),
    AG + "|2nd Generation": ("second_mtdm", "million t DM/yr"),
    "Agricultural Production|Crops|Energy Crops": ("crop_production_mtdm", "million t DM/yr"),
    "Land Cover|Cropland|Energy Crops": ("crop_land_mha", "million ha"),
    "Agricultural Demand|Residues|Bioenergy": ("ag_residue_mtdm", "million t DM/yr"),
}


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_sci(path, members):
    """Skip non-biomass rows before parsing cells in the three large SCI v1.0 workbooks."""
    fields = KEY + ["Region", "Variable", "Unit"] + list(map(str, YEARS))
    with ZipFile(path) as book:
        ss = ["".join(node.itertext()) for node in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        ids = {str(i).encode() for i, name in enumerate(ss) if name in VARIABLES}
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        sheet = next(s for s in workbook.findall(".//{*}sheet") if s.attrib["name"] == "data")
        rid = next(v for k, v in sheet.attrib.items() if k.endswith("}id"))
        rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        target = next(rel.attrib["Target"] for rel in rels if rel.attrib["Id"] == rid)
        records = []
        pattern = None
        with book.open(target.lstrip("/") if target.startswith("/") else "xl/" + target) as xml:
            tail = b""
            while block := xml.read(4 * 1024 * 1024):
                rows = (tail + block).split(b"</row>")
                tail = rows.pop()
                for raw in rows:
                    if pattern is not None and pattern.search(raw)[1] not in ids:
                        continue
                    start = raw.index(b">", raw.index(b"<row ")) + 1
                    node = ET.fromstring(b"<row>" + raw[start:] + b"</row>")
                    row = {}
                    for cell in node:
                        value = cell.findtext("v")
                        if value is not None:
                            col = re.match("[A-Z]+", cell.get("r"))[0]
                            row[col] = ss[int(value)] if cell.get("t") == "s" else value
                    if pattern is None:
                        header = {v: k for k, v in row.items()}
                        letters = [header[f] for f in fields]
                        pattern = re.compile(rb'<c r="' + header["Variable"].encode() + rb'\d+"[^>]*t="s"[^>]*><v>(\d+)</v>')
                    elif (row[letters[0]], row[letters[1]]) in members:
                        records.append([row.get(k) for k in letters])
    frame = pd.DataFrame(records, columns=fields).rename(columns={str(y): y for y in YEARS})
    if not frame.Unit.eq(frame.Variable.map(lambda v: VARIABLES[v][1])).all():
        raise ValueError(f"Unexpected native units in {path}")
    frame["Variable"] = frame.Variable.map(lambda v: VARIABLES[v][0])
    frame[YEARS] = frame[YEARS].apply(pd.to_numeric, errors="raise")
    return frame


def screen_demand_path(native: pd.DataFrame) -> tuple[pd.DataFrame | None, str]:
    """Check whether one reported demand pathway can supply the regional scenario inputs."""
    required = ["total_ej", "first_ej", "second_ej", "residues_ej"]
    regions = ["World", *R5]
    index = pd.MultiIndex.from_product([regions, required], names=native.index.names)
    energy = native.reindex(index)
    if energy[[2030, 2050, 2080, 2100]].isna().any().any():
        return None, "missing common regional energy demand anchors"
    energy = energy.interpolate(axis=1, limit_area="inside").loc[:, 2025:2100]
    if energy.isna().any().any() or (energy < -1e-6).any().any():
        return None, "missing or negative energy demand"

    world = energy.xs("World")
    regional = energy.loc[R5].groupby(level="Variable").sum().reindex(world.index)
    other_index = pd.MultiIndex.from_product([["Other (R5)"], required], names=index.names)
    other = native.reindex(other_index).interpolate(axis=1, limit_area="inside").loc[:, 2025:2100].droplevel(0)
    tolerance = .001 * world.abs() + 1e-6
    if ((regional-world).abs() > tolerance).any().any() or (other.abs() > tolerance).any().any():
        return None, "five energy demand regions do not close to World"

    table = energy.clip(lower=0).stack().unstack("Variable").rename_axis(index=["region", "year"])
    excess = table.first_ej + table.second_ej + table.residues_ej - table.total_ej
    if (excess > .001*table.total_ej + 1e-6).any() or table.loc["World"].total_ej.le(0).any():
        return None, "components exceed total energy or world total is zero"

    optional = [field for field, _ in VARIABLES.values() if field not in required]
    other_data = native.reindex(pd.MultiIndex.from_product([regions, optional], names=index.names))
    other_data = other_data.interpolate(axis=1, limit_area="inside").loc[:, 2025:2100]
    for name in optional:
        table[name] = other_data.xs(name, level="Variable").rename_axis("region").rename_axis(columns="year").stack()
    farm_excess = table.ag_residue_mtdm * .017 - table.residues_ej
    if (table.ag_residue_mtdm < 0).any() or (farm_excess > .001*table.residues_ej + 1e-6).any():
        return None, "reported agricultural residue demand exceeds broad residue energy"
    return table, "eligible"


def build_paths(data, out):
    files = {suffix: data / f"SCI-2025_v1.0_pathways_ensemble_{suffix}.xlsx"
             for suffix in ["global", "R5_energy", "R5_other"]}
    members = {t: set(pd.read_excel(files["global"], sheet_name=t, usecols=KEY)
                      .drop_duplicates().itertuples(index=False, name=None)) for t in ["1.5D", "2D"]}
    raw = pd.concat([read_sci(f, set.union(*members.values())) for f in files.values()])
    raw = raw.set_index(KEY + ["Region", "Variable"])[YEARS].sort_index()
    if not raw.index.is_unique:
        raise ValueError("Duplicate SCI model/scenario/region/variable identity")
    medians, catalog, paths, screens = [], [], [], []
    for temp, keys in members.items():
        # Each observed Model x Scenario votes once at each region and year.
        # Zeros in either generation are valid. An absent value or 0/0 has no vote.
        subset = raw.loc[raw.index.droplevel(["Region", "Variable"]).isin(keys)]
        first = subset.xs("first_ej", level="Variable")
        second = subset.xs("second_ej", level="Variable")
        energy = first + second
        shares = (second / energy).where(first.ge(0) & second.ge(0) & energy.gt(0))
        shares = shares.loc[shares.index.get_level_values("Region").isin(R5), 2025:2100]
        region_medians = shares.groupby(level="Region").median().reindex(R5)
        count = shares.groupby(level="Region").count().reindex(R5)
        if region_medians.isna().any().any():
            raise ValueError(f"Missing observed SCI regional generation median for {temp}")
        for region in R5:
            for year, fraction in region_medians.loc[region].items():
                medians.append((temp, region, year, int(count.at[region,year]), 1-fraction, fraction))
        available = set(subset.index.droplevel(["Region", "Variable"]))
        for key in sorted(keys):
            table, reason = screen_demand_path(subset.loc[key]) if key in available else (None, "missing regional energy demand")
            screens.append([temp, *key, reason])
            if table is None:
                continue
            pathid = hashlib.sha256(json.dumps(key,ensure_ascii=False).encode()).hexdigest()[:16]
            paths.append(table.reset_index().assign(temperature=temp,path_id=pathid))
            q = table.second_ej/(table.first_ej+table.second_ej).where((table.first_ej+table.second_ej).gt(0))
            differences = q.loc[R5].unstack().loc[:,MATCH_YEARS] - region_medians[MATCH_YEARS]
            distance = differences.abs().stack().mean()
            for tier, pct in TRAJECTORY_PERCENTILES.items():
                target = [trajectory_value("primary_bioenergy_ej_yr",pct,y) for y in MATCH_YEARS]
                logdist = np.sqrt(np.mean(np.log(table.loc["World"].loc[MATCH_YEARS,"total_ej"]/target)**2))
                catalog.append(dict(temperature=temp,tier=tier.split("_")[0],path_id=pathid,
                    model=key[0],scenario=key[1],demand_distance=logdist,crop_share_mae=distance))
    candidates = pd.DataFrame(catalog).sort_values(["temperature","tier","demand_distance","path_id"])
    group = candidates.groupby(["temperature","tier"])
    candidates["eligible_draw"] = group.cumcount() < np.ceil(group.path_id.transform("size")/3)
    pool = candidates[candidates.eligible_draw].sort_values(["crop_share_mae","demand_distance","path_id"])
    winners = pool.groupby(["temperature","tier"]).head(1)
    if len(winners)!=6:
        raise ValueError("Missing representative demand pathways: "+str(pd.DataFrame(screens).groupby([0,3]).size().to_dict()))
    candidates["representative"] = candidates.index.isin(winners.index)
    candidates.to_csv(out/"candidates.csv",index=False)
    pd.DataFrame(medians,columns=["temperature","region","year","paths","first_energy_share","second_energy_share"]).to_csv(out/"crop_medians.csv",index=False)
    pd.concat(paths).to_csv(out/"paths.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    pd.DataFrame(screens,columns=["temperature","model","scenario","screen"]).to_csv(out/"path_screen.csv",index=False)
    return list(files.values())


# IAMC common-definitions, R5 membership. Official ISO3 crosswalk for the five lists.
ISO_GROUPS = [
    "AFG BGD BTN BRN KHM CHN COK FJI PYF HKG IND IDN KIR LAO MAC MYS MDV MHL FSM MNG MMR NRU NPL NIU NCL PRK PAK PNG PLW PHL KOR WSM SGP SLB LKA TWN THA TLS TON TUV VUT VNM",
    "ATG ARG ABW BHS BRB BLZ BOL BRA CHL COL CRI CUB CUW DMA DOM ECU SLV GUF GRD GLP GTM GUY HTI HND JAM MTQ MEX NIC PAN PRY PER KNA LCA VCT SXM SUR TTO VIR URY VEN",
    "DZA AGO BHR BEN BWA BFA BDI CMR CPV CAF TCD COM COG CIV COD DJI EGY GNQ ERI ETH GAB GMB GHA GIN GNB IRN IRQ ISR JOR KEN KWT LBN LSO LBR LBY MDG MWI MLI MRT MUS MYT MAR MOZ NAM NER NGA PSE OMN QAT RWA REU STP SAU SEN SYC SLE SOM ZAF SSD SDN SWZ SYR TZA TGO TUN UGA ARE YEM ZMB ZWE",
    "ALB AUS AUT BEL BIH BGR CAN HRV CYP CZE DNK EST FIN FRA DEU GRC GUM HUN ISL IRL ITA JPN XKX LVA LTU LUX MLT MNE NLD NZL MKD NOR POL PRT PRI ROU SRB SVK SVN ESP SWE CHE TUR GBR USA",
    "ARM AZE BLR GEO KAZ KGZ MDA RUS TJK TKM UKR UZB",
]
# Ustaoglu et al. 2016, Table 7, capital and labour costs in 2010 EUR/ha/year.
COST = {"Eucalypt": (172.8,44.5), "Miscanthus": (679.3,20.1), "Poplar": (139.6,48.3),
        "Switchgrass": (123.8,23.7), "Willow": (152.9,52.4)}


def build_country(out):
    import xarray as xr
    from S0_53_prepare_bioenergy_scenarios import load_country_map, DEFAULT_DICT_XLSX, FIRST_GENERATION_CROP_MIX
    from S0_52_prepare_bioenergy_resource_constraints import _mask_id_to_m49

    data_root = BIO.parent
    trade = data_root/"Production_Trade/SC0_4_Demand_Supply_Trade_2010_2020.xlsx"
    li = BIO/"raw_li2020/Bioenergy_crop_yields.nc"
    lu = data_root/"Land/LUH2_GCB2019/data"
    cropland = lu/"LUH2_GCB2019_states_2010_2020.nc4"
    mask = lu/"mask_LUH2_025d.nc"
    forest = data_root/"Production_Trade/Forestry_E_All_Data_NOFLAG.csv"
    cf = Path(get_data_path('land_csv'))
    countries = load_country_map(DEFAULT_DICT_XLSX)
    cross = {iso:reg for reg, group in zip(R5, ISO_GROUPS) for iso in group.split()}
    countries["region_basis"] = np.where(countries.iso3.isin(cross),"IAMC R5","territory geographic crosswalk")
    countries["region"] = countries.iso3.map(cross).fillna(countries.r5_region)
    countries = countries.rename(columns={"M49_Country_Code":"country"})[["country","country_name","iso3","region","region_basis"]]
    land = pd.read_csv(cf)[["M49_Country_Code","land_area_ha","cropland_ha","grassland_ha"]].rename(columns={"M49_Country_Code":"country"})
    countries = countries.merge(land, how="left", validate="1:1")
    national_ag_area = countries.set_index("country")[["cropland_ha","grassland_ha"]].sum(axis=1,min_count=2)
    area_scale = {}
    known = set(countries.loc[countries.land_area_ha.gt(0),"country"])
    with xr.open_dataset(li) as yds, xr.open_dataset(mask) as mds, xr.open_dataset(cropland) as lu:
        # Last available LUH2 GCB2019 land state is 2019, despite the local filename.
        crop = sum(lu[v].isel(time=-1) for v in ["c3ann","c4ann","c3per","c4per","c3nfx"])
        # Dedicated production remains cropland inside S4. Managed pasture is
        # spatially available only through the ordinary grazing-to-crop land ledger.
        candidate_land = crop + lu["pastr"].isel(time=-1)
        lat, lon = crop.lat, crop.lon
        cell_ha = (6371008.8**2/10000)*np.deg2rad(.25)*(np.sin(np.deg2rad(lat+.125))-np.sin(np.deg2rad(lat-.125)))
        ha = (candidate_land * cell_ha).values
        ids = mds["id1" if "id1" in mds else "Band1"].sel(lat=lat,lon=lon).values
        # Li's half-degree cell is the parent of four LUH2 quarter-degree cells.
        maps = {k:yds[k].sel(lat=lat,lon=lon,method="nearest").values for k in COST}
        ids_to_country = _mask_id_to_m49(str(DEFAULT_DICT_XLSX))
        idnums = np.where(np.isfinite(ids),ids,0).astype(int)
        area_by_species, hectares = [], []
        valid_land = np.isfinite(ha) & (ha>0) & (idnums>0)
        # Disjoint masks retain the joint area of overlapping crop suitability.
        bits = sum((np.isfinite(v) & (v>0)).astype(int)*(1<<i) for i,v in enumerate(maps.values()))
        for land_id,country in ids_to_country.items():
            if country not in known:
                continue
            inside = valid_land & (idnums==land_id) & (bits>0)
            if not inside.any():
                continue
            scale = min(1.,national_ag_area[country]/ha[inside].sum())
            if scale<=0:
                continue
            area_scale[country]=scale
            combos = np.bincount(bits[inside], weights=ha[inside]*scale, minlength=32)
            for mask_id in np.flatnonzero(combos):
                hectares.append([country,mask_id,combos[mask_id]])
            for i,(name,vals) in enumerate(maps.items()):
                selected = inside & ((bits & (1<<i))>0)
                if selected.any():
                    area = ha[selected].sum()*scale
                    avg = np.average(vals[selected],weights=ha[selected])
                    cost = sum(COST[name])
                    area_by_species.append([country,name.lower()+"_energy_crop",1<<i,area,avg,cost,cost/avg])
        second = pd.DataFrame(area_by_species,columns=["country","feedstock","bit","suitable_ha","yield_tdm_per_ha",
                                                     "annual_cost_eur2010_ha","unit_cost_eur2010_tdm"])
        second.to_csv(out/"dedicated_crops.csv",index=False)
        pd.DataFrame(hectares,columns=["country","mask","area_ha"]).to_csv(out/"suitability_overlap.csv",index=False)

    countries["raster_area_scale"] = countries.country.map(area_scale)
    countries.to_csv(out/"countries.csv",index=False)
    params = pd.read_csv(BIO/"bioenergy_feedstock_parameters.csv")
    woody=params.loc[params.feedstock.eq("fuelwood_forest_biomass"),
        ["ghg_direct_kgco2e_per_tdm","ghg_soil_kgco2e_per_tdm","ghg_avoided_kgco2e_per_tdm",
         "fossil_displacement_kgco2e_per_tj","beccs_capture_kgco2_per_tdm","source"]].copy()
    if len(woody)!=1:
        raise ValueError("Missing unique woody-solid technology parameter reference")
    woody.assign(feedstock="solid_wood_processing_residue").to_csv(out/"solid_wood_parameters.csv",index=False)
    p1 = pd.DataFrame(FIRST_GENERATION_CROP_MIX).rename(columns={"model_commodity":"commodity"})
    p1["class"] = np.where(p1.feedstock.str.startswith("biodiesel"),"oil",
                           np.where(p1.commodity.eq("Sugar cane"),"sugar","starch"))
    supply = pd.read_excel(trade,sheet_name="yearly",usecols=["M49_Country_Code","Item","year","supply_t","import_t","export_t"])
    supply = supply[supply.year.eq(2020)].rename(columns={"M49_Country_Code":"country","Item":"commodity"})
    proc = pd.read_csv(PHYSICAL/"historical_crop_reference_2020.csv").rename(columns={"quantity_t":"processing_t"})
    first = proc.merge(supply,validate="1:1",on=["country","commodity"]).merge(p1,on="commodity",validate="m:1")
    first = first[first.country.isin(known)].copy()
    # Realised raw material throughput is a processing-capacity proxy. Require observed
    # domestic availability too. Convert both stages to dry mass before comparing crops.
    first["net_available_t"] = (first.supply_t+first.import_t-first.export_t).clip(lower=0)
    first = first.dropna(subset=["processing_t","net_available_t"])
    first["weight_tdm"] = (first.processing_t * first.net_available_t / (first.processing_t + first.net_available_t).replace(0,np.nan)) * first.dry_matter_fraction
    first[first.weight_tdm.gt(0)][["country","feedstock","commodity","class","basis","processing_t","supply_t",
        "import_t","export_t","net_available_t","weight_tdm","dry_matter_fraction","lhv_gj_per_tdm",
        "coproduct_feed_credit_ratio","coproduct_feed_commodity"]].to_csv(out/"first_generation.csv",index=False)

    rr = pd.DataFrame(json.loads((PHYSICAL/"residue_boundary_v1.json").read_text())["rows"])
    p = params[params.feedstock_category.eq("crop_residue") & params.parent_commodity.notna()].copy()
    p["parent_commodity"] = p.parent_commodity.replace({"Beans dry":"Beans, dry"})
    rr = rr.merge(p[["parent_commodity","feedstock"]],on="parent_commodity",validate="m:1")
    rr["reference_tdm"] = (rr.gross_reference_tdm*(rr.removal_fraction-rr.competing_fraction)
                          - rr.competing_fixed_tdm - rr.feed_source_capacity_future_tdm).clip(lower=0)
    residue = rr.loc[rr.country.isin(known)&rr.reference_tdm.gt(0),["country","feedstock","parent_commodity","reference_tdm"]]
    residue.to_csv(out/"agricultural_residues.csv",index=False)

    wood = json.loads((PHYSICAL/"wood_supply_v2.json").read_text())
    fore = pd.read_csv(forest,usecols=["M49_Country_Code","Item","Element","Unit","Y2020"])
    industrial = fore[fore.Item.isin(["Industrial roundwood","Roundwood"]) & fore.Element.eq("Production") & fore.Unit.eq("m3")]
    harvest = industrial.pivot(index="M49_Country_Code",columns="Item",values="Y2020")
    share = harvest["Industrial roundwood"] / harvest.Roundwood.where(harvest.Roundwood.gt(0))
    if not share.dropna().between(0,1).all():
        raise ValueError("Industrial roundwood production exceeds total domestic harvest")
    share.dropna().rename("industrial_harvest_fraction_2020").to_csv(out/"industrial_harvest_share.csv")
    solid = fore[fore.Item.eq("Wood residues") & fore.Element.eq("Production") & fore.Unit.eq("m3")].set_index("M49_Country_Code").Y2020
    activity = pd.DataFrame(json.loads((PHYSICAL/"activity_supply_v1.json").read_text())["rows"])
    aw = activity[activity.historical_energy_tdm.gt(0)][["country","feedstock","historical_energy_tdm"]].rename(columns={"historical_energy_tdm":"reference_tdm"})
    noncrop = []
    for row in wood["rows"]:
        c = row["country"]
        if "reference_industrial_tdm" not in row:
            row["solid_residue_tdm_per_industrial_tdm"] = None
            continue
        industrial = row["reference_industrial_tdm"]
        ref = solid.get(c,np.nan) * wood["wood_density_tdm_per_m3"]
        liquor_rate = row["chemical_pulp_t_per_industrial_tdm"] * wood["black_liquor_tds_per_t_pulp"]
        rate = min(ref/industrial,max(0.,1-liquor_rate)) if industrial and pd.notna(ref) else None
        row["solid_residue_tdm_per_industrial_tdm"] = rate
        if rate is not None and rate>0:
            noncrop.append([c,"solid_wood_processing_residue",industrial*rate])
        if industrial*liquor_rate>0:
            noncrop.append([c,"black_liquor_forest_industrial_residue",industrial*liquor_rate])
        primary = row["reference_total_demand_tdm"]*(1-row["ordinary_demand_fraction"])
        if primary>0:
            noncrop.append([c,"fuelwood_forest_biomass",primary])
    wood["schema"] = "bioenergy_wood_supply_sci_v1"
    wood["parent_contract_sha256"] = digest(PHYSICAL/"wood_supply_v2.json")
    wood["solid_residue_source"] = "FAOSTAT 2020 Wood residues production, m3; 0.5 tDM/m3. Conservative material displacement 1:1; combined liquor and solid co-product gross capped by industrial feedstock."
    (out/"wood_supply.json").write_text(json.dumps(wood,indent=2,allow_nan=False)+"\n")
    pd.concat([pd.DataFrame(noncrop,columns=aw.columns),aw]).to_csv(out/"noncrop.csv",index=False)

    from S0_53_prepare_bioenergy_scenarios import BIOENERGY_CARRIERS
    history_source=data_root/"Production_Trade/Environment_Bioenergy_E_All_Data_NOFLAG.csv"
    raw=pd.read_csv(history_source,usecols=["M49_Country_Code","Element","Item","Unit","Y2021","Y2022","Y2023"])
    raw=raw[raw.Element.eq("Energy consumption")&raw.Item.isin(BIOENERGY_CARRIERS)&raw.M49_Country_Code.isin(countries.country)]
    if not raw.Unit.eq("TJ").all() or raw.duplicated(["M49_Country_Code","Item"]).any():
        raise ValueError("Ambiguous unit or duplicate FAOSTAT country/carrier energy consumption")
    hist=raw.melt(id_vars=["M49_Country_Code","Item"],value_vars=["Y2021","Y2022","Y2023"],
                  var_name="year",value_name="tj").pivot(index=["M49_Country_Code","year"],columns="Item",values="tj")
    hist=hist.reindex(columns=BIOENERGY_CARRIERS).dropna(how="all").reset_index().rename(columns={"M49_Country_Code":"country"})
    hist["year"]=hist.year.str[1:].astype(int)
    hist[hist.year.eq(2023)].drop(columns="year").to_csv(out/"historical_2023.csv",index=False)
    hist[hist.year.isin([2021,2022])].to_csv(out/"historical_pre2023.csv",index=False)
    return [DEFAULT_DICT_XLSX,cf,trade,li,cropland,mask,forest,history_source,
            BIO/"bioenergy_feedstock_parameters.csv",*[PHYSICAL/f for f in ["historical_crop_reference_2020.csv",
            "residue_boundary_v1.json","wood_supply_v2.json","activity_supply_v1.json"]]]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sci-dir",type=Path,default=SCI)
    parser.add_argument("--output",type=Path,default=PACKAGE)
    parser.add_argument("--lut-dir",type=Path,default=BIO/"raw_lut_towards_sustainability")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True,exist_ok=True)
    sources = build_country(args.output) + build_paths(args.sci_dir,args.output)
    from S0_57_prepare_sci_residue_supply import FILES, extract
    sources += extract({k:args.lut_dir/name for k,(name,_) in FILES.items()},args.output)
    manifest = {"version":3,"source_sha256":{p.name:digest(p) for p in sources},
                "sha256":{p.name:digest(p) for p in sorted(args.output.glob("*"))
                          if p.suffix in {".gz",".csv",".json"} and p.name!="manifest.json"},
                "sci":"https://doi.org/10.5281/zenodo.18598251",
                "r5":"https://github.com/IAMconsortium/common-definitions/blob/main/definitions/region/common.yaml",
                "yield":"https://doi.org/10.5194/essd-12-789-2020",
                "cost":"https://doi.org/10.1016/j.landusepol.2016.04.020",
                "forestry":"https://www.fao.org/statistics/methods-and-standards/forestry/en"}
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    main()
