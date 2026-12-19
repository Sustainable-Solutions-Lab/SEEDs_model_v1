"""Traceable FCR parameters for the SEEDS 2020 feed preparation.

This module returns parameters, not livestock DMI.  It never treats an FCR
allocated to a product as a physiological intake measurement for an animal.
The caller must conserve each GLEAM species-system total when allocating it,
and must keep carcass/live-weight and product/herd distinctions explicit.

Dependencies: pandas, numpy (already used by the project preprocessing).
"""
from __future__ import annotations

from pathlib import Path
import math
import zipfile

import numpy as np
import pandas as pd


S03_ARCHIVE = "S03_Sandstrom/Data.zip"
FCR_MEMBER = "Data/Livestock_FCR_2.csv"
COUNTRY_MEMBER = "Data/countries.csv"
S08_MEMBER = "S08_Mekonnen/Appendices_I_to_V.doc"

# Verified against Appendix I in the local .doc and the authors' published PDF:
# https://ayhoekstra.nl/pubs/Mekonnen-Hoekstra-2012a.pdf, PDF page 16.
# Values are kg feed DM / kg carcass, not kg live weight.
S08_REGIONS = (
    "Central and South America", "East Asia", "East Europe and CIS",
    "North America", "Oceania", "South Asia", "Southeast Asia",
    "Sub-Saharan Africa", "West Asia and North Africa", "West Europe", "World",
)
S08_SHEEP_GOAT = {
    "Grazing": (113.8, 49.2, 95.8, 33.0, 40.3, 53.5, 36.4, 44.3, 33.0, 0.0, 49.6),
    "Mixed": (73.5, 21.1, 46.6, 27.1, 27.1, 20.3, 20.9, 26.9, 16.7, 33.1, 25.8),
    "Industrial": (29.7, 13.6, 23.3, 0.0, 0.0, 10.6, 8.3, 9.7, 7.3, 0.0, 13.3),
    "Overall": (72.5, 24.8, 62.1, 30.3, 34.2, 21.8, 18.4, 30.2, 21.2, 33.1, 30.2),
}
S08_TABLE_ROW = {"Grazing": 22, "Mixed": 23, "Industrial": 24, "Overall": 25}
S03_TO_S08 = {
    "Caribbean": "Central and South America",
    "Central America": "Central and South America",
    "South America": "Central and South America",
    "Eastern Asia": "East Asia",
    "Central Asia": "East Europe and CIS",
    "Eastern Europe": "East Europe and CIS",
    "Northern America": "North America",
    "Oceania": "Oceania",
    "Southern Asia": "South Asia",
    "South-Eastern Asia": "Southeast Asia",
    "Eastern Africa": "Sub-Saharan Africa",
    "Middle Africa": "Sub-Saharan Africa",
    "Southern Africa": "Sub-Saharan Africa",
    "Western Africa": "Sub-Saharan Africa",
    "Northern Africa": "West Asia and North Africa",
    "Western Asia": "West Asia and North Africa",
    "Northern Europe": "West Europe",
    "Southern Europe": "West Europe",
    "Western Europe": "West Europe",
}
# Country assignments missing from the source country file. Nauru is in
# Micronesia; Oceania is the actual, coarser region available in the FCR table.
COUNTRY_REGION_ADDITIONS = {
    "520": ("Oceania", "Nauru; Micronesia mapped to the source's Oceania FCR region"),
    "807": ("Southern Europe", "North Macedonia; Southern Europe"),
    "630": ("Caribbean", "Puerto Rico; Caribbean"),
    "748": ("Southern Africa", "Eswatini (source/model may use Swaziland); Southern Africa"),
}


def normalize_m49(value) -> str:
    """Return an unquoted three-digit country key; reject absent/invalid keys."""
    if value is None or pd.isna(value):
        raise ValueError("Missing M49 country code")
    text = str(value).strip().lstrip("'")
    try:
        number = float(text)
    except ValueError as exc:
        raise ValueError(f"Invalid M49 country code: {value!r}") from exc
    if not math.isfinite(number) or number != int(number) or not 0 < number < 1000:
        raise ValueError(f"Invalid M49 country code: {value!r}")
    return f"{int(number):03d}"


class FCRLookup:
    """Country/product/system FCR lookup with explicit proxies and provenance.

    ``model_region`` may supply extra country mappings only if it contains both
    ``M49_Country_Code`` and ``RegionName`` and the latter is an exact source
    FCR region. Country display names are never interpreted as FCR regions.
    An unknown country/species/system raises rather than taking a global mean.
    """

    def __init__(self, raw: Path, model_region: pd.DataFrame | None = None):
        self.raw = Path(raw)
        with zipfile.ZipFile(self.raw / S03_ARCHIVE) as archive:
            self.fcr = pd.read_csv(archive.open(FCR_MEMBER))
            countries = pd.read_csv(archive.open(COUNTRY_MEMBER), encoding="latin1")
        self.fcr["source_row"] = np.arange(len(self.fcr), dtype=int) + 2
        keys = ["RegionName", "Animal category", "Production system"]
        if self.fcr.duplicated(keys).any():
            raise ValueError("Duplicate S03 FCR lookup keys")
        self.fcr["fill_rule"] = "source_truncated_median"
        for column in ["fcr_truncated_median", "fcr_min", "fcr_max", "fcr_sd"]:
            self.fcr[column] = pd.to_numeric(self.fcr[column], errors="raise")
        degenerate = (
            self.fcr.fcr_truncated_median.isna()
            & self.fcr.fcr_sd.eq(0)
            & self.fcr.fcr_min.eq(self.fcr.fcr_max)
            & self.fcr.fcr_min.gt(0)
        )
        self.fcr.loc[degenerate, "fcr_truncated_median"] = self.fcr.loc[degenerate, "fcr_min"]
        self.fcr.loc[degenerate, "fill_rule"] = "deterministic_value_from_equal_positive_min_max_and_zero_sd"
        self.degenerate_fcr_rows_filled = int(degenerate.sum())
        if not np.isfinite(self.fcr.fcr_truncated_median).all() or self.fcr.fcr_truncated_median.le(0).any():
            raise ValueError("S03 has unresolved or nonpositive FCR values")
        self._parameters = self.fcr.set_index(keys)
        self.available_regions = set(self.fcr.RegionName)

        countries["m49"] = countries.D.map(normalize_m49)
        countries["source_row"] = np.arange(len(countries), dtype=int) + 2
        self.country_regions = {}
        self.country_region_provenance = {}
        for key, group in countries.groupby("m49", sort=False):
            regions = group.RegionName.dropna().unique()
            if len(regions) != 1:
                raise ValueError(f"Conflicting or missing S03 country regions for M49 {key}")
            region = regions[0]
            if region not in self.available_regions:
                raise ValueError(f"Unknown source FCR region {region!r}")
            self.country_regions[key] = region
            rows = ",".join(str(int(x)) for x in group.source_row)
            self.country_region_provenance[key] = f"{S03_ARCHIVE}!{COUNTRY_MEMBER}; rows {rows}"

        if model_region is not None and {"M49_Country_Code", "RegionName"}.issubset(model_region.columns):
            for _, rec in model_region.iterrows():
                key = normalize_m49(rec.M49_Country_Code)
                if key not in self.country_regions and rec.RegionName in self.available_regions:
                    self.country_regions[key] = rec.RegionName
                    self.country_region_provenance[key] = "Explicit exact FCR region supplied in model_region"
        for key, (region, note) in COUNTRY_REGION_ADDITIONS.items():
            if key in self.country_regions and self.country_regions[key] != region:
                raise ValueError(f"Country region correction conflicts for M49 {key}")
            self.country_regions[key] = region
            self.country_region_provenance[key] = f"Explicit geographic mapping: {note}"

    def get(self, m49, animal: str, LPS: str, product: str) -> dict:
        """Return a positive coefficient with source row, mapping and proxy notes.

        Supported GLEAM animals: Cattle, Buffalo, Sheep, Goats, Chicken, Pigs.
        Product is Meat, Milk, or Eggs. Camelids/equids/other poultry do not
        silently inherit cattle/chicken parameters.
        """
        country = normalize_m49(m49)
        if country not in self.country_regions:
            raise KeyError(f"No explicit FCR region for M49 {country}")
        region = self.country_regions[country]
        animal = {"Buffaloes": "Buffalo", "Goat": "Goats", "Pig": "Pigs", "Chickens": "Chicken"}.get(animal, animal)
        product = {"meat": "Meat", "milk": "Milk", "eggs": "Eggs", "Egg": "Eggs"}.get(product, product)
        system = {"Grassland": "Grazing", "Broiler": "Broilers", "Layer": "Layers", "Feedlots": "Feedlot"}.get(LPS, LPS)
        notes = []
        result = {
            "country_m49": country, "region": region, "animal": animal,
            "production_system": LPS, "product": product, "unit": "kg DM/kg product",
            "region_note": self.country_region_provenance[country],
            "output_basis": {"Meat": "carcass weight", "Milk": "milk weight", "Eggs": "egg weight"}.get(product),
        }
        if animal in {"Sheep", "Goats"} and product == "Meat":
            use_system = "Industrial" if system == "Feedlot" else system
            if use_system not in S08_SHEEP_GOAT:
                raise KeyError(f"No S08 sheep/goat meat system {LPS!r}")
            s08_region = S03_TO_S08[region]
            col = S08_REGIONS.index(s08_region)
            value = S08_SHEEP_GOAT[use_system][col]
            fill_rule = "source_value"
            if value == 0:
                notes.append(f"Zero FCR for {use_system} interpreted as unavailable, not zero feed; used the same region Overall value")
                use_system = "Overall"
                value = S08_SHEEP_GOAT[use_system][col]
                fill_rule = "same_region_overall_for_zero_system_value"
            notes.append("Pooled sheep-and-goat coefficient; species-specific GLEAM total remains the allocation control")
            result.update(value=float(value), source="Mekonnen and Hoekstra (2012), Appendix I",
                          member=S08_MEMBER, row=S08_TABLE_ROW[use_system],
                          row_label=f"Sheep and goats / {use_system} / {s08_region}",
                          source_column=col + 3, parameter_category="Sheep and goats",
                          parameter_system=use_system, parameter_region=s08_region,
                          fill_rule=fill_rule,
                          reference_note="Published historical regional FCR; not a measured 2020 coefficient")
        else:
            if animal in {"Cattle", "Buffalo", "Sheep", "Goats"} and product == "Milk":
                category = "Dairy cattle"
                if animal != "Cattle":
                    notes.append(f"Dairy-cattle milk FCR is an explicit {animal} milk proxy for within-system allocation only; not an observed {animal} coefficient")
            elif animal in {"Cattle", "Buffalo"} and product == "Meat":
                category = "Beef cattle"
                if system == "Industrial":
                    system = "Feedlot"
                if animal == "Buffalo":
                    notes.append("Beef-cattle parameter used for buffalo; Mekonnen and Hoekstra (2012) include buffalo in the beef-cattle aggregate; no buffalo-specific FCR is claimed")
            elif animal == "Pigs" and product == "Meat":
                category = "Pigs"
            elif animal == "Chicken" and product in {"Meat", "Eggs"}:
                category = "Broiler chickens" if product == "Meat" else "Layer chickens"
                if product == "Meat":
                    notes.append("Source Item Code 1808 denotes poultry meat; applied to chicken meat as an explicit scope proxy")
            else:
                raise KeyError(f"No supported FCR for animal={animal!r}, product={product!r}")
            key = (region, category, system)
            if key not in self._parameters.index:
                raise KeyError(f"No exact source FCR for {key!r}")
            rec = self._parameters.loc[key]
            result.update(value=float(rec.fcr_truncated_median),
                          source="Sandstrom et al. (2022), livestock FCR compilation",
                          member=f"{S03_ARCHIVE}!{FCR_MEMBER}", row=int(rec.source_row),
                          row_label=f"{region} / {category} / {system}",
                          parameter_category=category, parameter_system=system,
                          parameter_region=region, source_item_code=int(rec["Item Code"]),
                          fill_rule=rec.fill_rule,
                          reference_note="Historical FCR compilation used by Sandstrom et al. (2022); not a measured 2020 coefficient")
        if not math.isfinite(result["value"]) or result["value"] <= 0:
            raise ValueError("FCR lookup returned a nonpositive or nonfinite value")
        result["proxy_note"] = "; ".join(notes)
        # With the meat weight fixed, these change the milk:meat allocation
        # ratio. They are arbitrary diagnostics selected for this study, not
        # empirical uncertainty bounds or probabilistic intervals.
        result["milk_ratio_sensitivity"] = (
            {"multipliers": [0.5, 2.0], "values": [result["value"] * 0.5, result["value"] * 2.0],
             "interpretation": "study-defined allocation sensitivity; not statistical uncertainty bounds"}
            if product == "Milk" else None
        )
        return result
