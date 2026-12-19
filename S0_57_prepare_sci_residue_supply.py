"""Extract independently identifiable feedstock offers from the LUT Towards Sustainability workbooks."""
from __future__ import annotations
from config_paths import get_data_path

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from openpyxl import load_workbook
from openpyxl.utils import column_index_from_string
import pandas as pd
from config_paths import get_input_base

PACKAGE = Path(get_data_path('bioenergy_sci_v1'))
DOI = "https://zenodo.org/records/15273606"
FILES = {
    "forest": ("GlobalForestResidueBioenergyPotential_TowardsSustainabilityScenario.xlsx", "8118fd799175aa3c754e5aa7fec690f2"),
    "biogas": ("GlobalBiogasPotential_TowardsSustainabilityScenario.xlsx", "a1b688781b33bdd953f29be7fea9dded"),
    "crop": ("GlobalCropResidueBioenergyPotential_TowardsSustainabilityScenario.xlsx", "89ce4c951b07adbf89d4a5afe9d6c345"),
}
# Use ISO where the project has a short name or no printable country name.
ISO = {
    "United Kingdom":"GBR", "Czech Republic":"CZE", "Bosnia and Herzegovina":"BIH",
    "Republic of Moldova":"MDA", "Russian Federation":"RUS", "Iran (Islamic Republic of)":"IRN",
    "Quatar":"QAT", "WB&GS and P":"PSE", "United Republic of Tanzania":"TZA", "Central African Republic":"CAF",
    "Democratic People's Republic of Korea":"PRK", "Republic of Korea":"KOR", "Taiwan":"TWN",
    "Lao People's Democratic Republic":"LAO", "Brunei":"BRN", "Timor Latse":"TLS", "Dominican Republic":"DOM",
    "Guadeloupe":"GLP", "Martinique":"MTQ", "Saint Kitts and Nevis":"KNA", "Saint Lucia":"LCA",
    "Saint Vincent and the Grenadines":"VCT", "United States of America":"USA",
    "Bolivia (Plurinational State of)":"BOL", "French Guiana":"GUF", "Venezuela (Bolivarian Republic of)":"VEN",
    "Cook Islands":"COK", "Niue":"NIU", "Tokelau":"TKL", "Marshall Islands":"MHL",
    "Micronesia (Fed. States of)":"FSM", "Solomon Islands":"SLB", "Congo":"COG",
}
# Do not assign the publisher's second ambiguous Congo row. Only one row can be used per model country.
# The field block excludes all mill/processing byproducts, including bagasse. Only modeled parents are included.
FIELD_PARENTS = {"Cassava":"Cassava", "Oil palm fruit":"Oilpalm", "Rape and mustardseed":"Rapeseed",
    "Sunflower seed":"sunflower", "Sugar beet":"Sugarbeet", "Sugar cane":"Sugar cane",
    "Other vegetables":"Vegetables", "Bananas":"Fruits", "Plantains":"Fruits", "Citrus fruits":"Fruits", "Other fruits":"Fruits"}
YEARS = range(2015,2051,5)


def extract(files, out):
    countries = pd.read_csv(out/"countries.csv").set_index("iso3")
    def normalize(name):
        return re.sub("[^a-z0-9]", "", unicodedata.normalize("NFKD",str(name)).encode("ascii","ignore").decode().lower())
    lookup = {normalize(row.country_name):row.country for row in countries.itertuples() if row.country_name!="no"}
    lookup.update({normalize(n):countries.at[iso,"country"] for n,iso in ISO.items() if iso in countries.index})
    for ambiguous in ("Congo","Republic of the Congo"):
        lookup.pop(normalize(ambiguous),None)
    hashes, rows, coverage = {}, [], []
    def put(country,year,feedstock,parent,mass,twh,production=None):
        if pd.isna(mass) or pd.isna(twh) or parent and pd.isna(production):
            return
        if min(mass,twh)<0 or (mass==0)!=(twh==0):
            raise ValueError(f"Invalid LUT mass and energy for {country} {year} {feedstock}")
        rows.append((country,year,feedstock,parent,mass,twh*.0036,production))
    for kind,path in files.items():
        name, expected = FILES[kind]
        with path.open("rb") as f:
            if hashlib.file_digest(f,"md5").hexdigest()!=expected:
                raise ValueError(f"Workbook differs from the publisher checksum: {path}")
        with path.open("rb") as f:
            hashes[kind] = dict(filename=name,md5=expected,sha256=hashlib.file_digest(f,"sha256").hexdigest())
        book = load_workbook(path,read_only=True,data_only=True)
        c = lambda name: column_index_from_string(name)-1
        for yi,year in enumerate(YEARS):
            sheet = {"crop":f"BioPot_{year}", "biogas":f"BioGasPot_{year}", "forest":"Global_BioPot_Forestry"}[kind]
            tab = list(book[sheet].values)
            seen=set()
            for row in tab[22:]:
                if not isinstance(row[1],str) or not isinstance(row[0],str):
                    continue
                country=lookup.get(normalize(row[1]))
                if year==2050:
                    coverage.append((kind,row[1],country))
                if country is None:
                    continue
                if country in seen:
                    raise ValueError(f"Duplicate LUT country in {sheet}: {row[1]}")
                seen.add(country)
                if kind=="forest":
                    twh=row[c("BK")+yi]
                    put(country,year,"harvest_logging_residue","",twh*.0036*1e9/15 if pd.notna(twh) else None,twh)
                elif kind=="biogas":
                    for name,dm,e in [("municipal_biowaste_biogas","AU","DG"),("wastewater_biogas","AT","DF")]:
                        put(country,year,name,"",row[c(dm)],row[c(e)])
                else:
                    for j in range(35):
                        crop=tab[21][c("C")+j]
                        if crop not in FIELD_PARENTS:
                            continue
                        mass,heat=row[c("AR")+j],tab[20][c("FK")+j]
                        twh=mass*heat/3.6e6 if pd.notna(mass) and pd.notna(heat) else None
                        put(country,year,"lut_field_"+normalize(crop),FIELD_PARENTS[crop],mass,twh,row[c("C")+j])
        book.close()
    df=pd.DataFrame(rows,columns=["country","source_year","feedstock","parent_commodity","recoverable_tdm","energy_ej","parent_production_t"])
    if df.duplicated(["country","source_year","feedstock"]).any() or not np.isfinite(df[["recoverable_tdm","energy_ej"]]).all().all():
        raise ValueError("Duplicate or nonfinite LUT supply")
    df.sort_values(["country","source_year","feedstock"]).to_csv(out/"supplemental_residues.csv.gz",index=False,
                    compression={"method":"gzip","mtime":0})
    pd.DataFrame(coverage,columns=["workbook","source_country","country"]).to_csv(out/"supplemental_country_coverage.csv",index=False)
    provenance={"doi":DOI,"scenario":"Towards Sustainability","source_files":hashes,
        "projection":"Linear interpolation on the published five-year grids. Hold the 2050 sustainable offer after 2050.",
        "logging":"Global_BioPot_Forestry BK:BR, TWh, 15 GJ/tDM. Harvest residues only. No sawmill, plywood, or extra roundwood.",
        "methane":"BioGasPot AT/AU tonnes total solids, DF/DG TWh recovered methane. Municipal source-separated biowaste and wastewater only.",
        "field":"BioPot AR:BZ field tonnes already include collection and use factors. FK:GS row 21 MJ/kg. Excludes the processing block and the existing 12 energy parents.",
        "coverage":"Missing cells and unmapped countries give no offer. Documented zero is distinct from missing in original workbooks."}
    (out/"supplemental_residues_sources.json").write_text(json.dumps(provenance,indent=2)+"\n")
    return list(files.values())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in FILES:parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--output",type=Path,default=PACKAGE)
    a=parser.parse_args()
    extract({k:getattr(a,k) for k in FILES},a.output)
