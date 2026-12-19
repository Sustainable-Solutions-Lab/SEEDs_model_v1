# -*- coding: utf-8 -*-
"""
Fill regional means using country-to-region and commodity-to-Crop/Meat/Dairy/Other mappings,
preserving all workbook sheets, with a final South Sudan <- Uganda country proxy.

(1) Read region_map.xlsx.
    - region sheet: Country or equivalent -> Region or equivalent.
    - item sheet: Commodity -> Commodity_agg in Crop/Meat/Dairy/Other.

(2) Four non-cross tables: Supply-Temperature, Supply-Own-Price, Demand-Own-Price, Demand-Income.
    - Fill Elasticity_mean/min/max with non-NaN Region-Commodity means first.
    - If unavailable, use Region-Commodity_agg means.
    - Leave remaining gaps as NaN.

(3) Two cross tables: Demand_Cross_mean and Supply_Cross_mean.
    - Regional filling only: zero -> NaN, join Region, fill each column with Region-Commodity means, then remaining NaN -> zero.
    - Do not use Commodity_agg-level filling.

(4) Supplement missing population, temperature, yield and authorized supply-own items from the old formal workbook.
    - Preserve current legacy means and their source statistics, with a separate reference ledger.
    - Apply South Sudan <- Uganda only after these supplements are complete.

(5) Negate positive Demand-Own-Price means after all fills and country proxies.
    - Preserve absolute magnitudes and upstream min/max/n; record final sign corrections separately.

Notes:
- Exclude source elasticities with absolute values greater than 10 in S0_01 before any aggregation.
- Regionally fill six tables, supplement authorized legacy parameters, then apply country proxies.
- Keep South Sudan's geographic identifiers and record borrowed values separately.
- Require the reviewed S0_01 configuration and validate every donor against its source ledger.
- Preserve review sheets; record fill dependencies and original mapping multiplicities separately.
"""

from __future__ import annotations
from config_paths import get_data_path
from pathlib import Path
import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from S0_01_elasticity_processor import (
    SCHEMA_VERSION, SUPPLY_RESPONSE_BASIS, SUPPLY_BASES, PRICE_UNIT,
    ACCEPTED_PARSE, MAX_ABS_ELASTICITY, OUTLIER_POLICY, parameter_id, sha256_file, write_tables,
)
import pandas as pd
import numpy as np
from config_paths import get_src_base, get_input_base


# Resolve defaults from the script location, independently of the working directory.

ELASTICITY_DIR = Path(get_data_path('retired_raw_unused'))
IN_ELA = ELASTICITY_DIR / "Elasticity_v3_processed_out3.1_20261017.xlsx"
IN_RMAP = Path(get_data_path('dict_v3_path'))
OUT_ELA = ELASTICITY_DIR / "Elasticity_v3_processed_filled_by_region_20261017.xlsx"
LEGACY_ELA = ELASTICITY_DIR.parent / "Elasticity_v3_processed_filled_by_region.xlsx"
LEGACY_SHEETS = ["Demand-Population", "Supply-Temperature", "Supply-Yield", "Supply-Own-Price"]
LEGACY_SUPPLY_ITEMS = {"Cutton", "Roundwood", "Fibre Crops, Fibre Equivalent", "Egg"}
DEMAND_OWN_SIGN_POLICY = "positive_mean_to_negative_same_magnitude"

# Target sheet names
NON_CROSS_SHEETS  = ["Supply-Temperature", "Supply-Own-Price", "Demand-Own-Price", "Demand-Income"]
CROSS_MEAN_SHEETS = ["Demand_Cross_mean", "Supply_Cross_mean"]
COUNTRY_PROXIES = {"South Sudan": "Uganda"}
PARAMETER_SHEETS = NON_CROSS_SHEETS + [
    f"{side}_Cross_{stat}" for side in ("Demand", "Supply") for stat in ("mean", "min", "max", "n")
] + ["Supply-Yield", "Demand-Population"]



# Helpers for string normalization and fuzzy column matching

def norm(s):
    """Trim, normalize dashes, and collapse spaces; preserve NaN."""
    if pd.isna(s):
        return np.nan
    s = str(s).strip().replace("–", "-").replace("—", "-")
    s = " ".join(s.split())
    return s

def canon(name: str) -> str:
    """Normalize column names for fuzzy matching."""
    return str(name).strip().lower().replace("_", " ").replace("-", " ")

def find_col(columns, candidates):
    """
    Find candidate columns, ignoring case, underscores, and hyphens.
    candidates: Alternative names, e.g. ['Country', 'Region_label_new'].
    Return the actual matching name, or None.
    """
    cmap = {canon(c): c for c in columns}
    for cand in candidates:
        key = canon(cand)
        if key in cmap:
            return cmap[key]
    return None



# Read Country-to-Region and Commodity-to-Commodity_agg mappings.

def load_mappings(xlsx_path: Path):
    xls = pd.ExcelFile(xlsx_path)
    sheets = set(xls.sheet_names)

    # 1) region sheet: Country -> Region
    reg = pd.read_excel(xls, sheet_name="region")
    reg.columns = [str(c).strip() for c in reg.columns]

    reg["Country"] = reg["Region_label_new"].map(norm)
    reg["Region"]  = reg["Region_agg4"].map(norm)
    reg = reg.dropna(subset=["Country", "Region"]).drop_duplicates(subset=["Country"])

    # 2) item sheet: Commodity -> Commodity_agg
    itm = pd.read_excel(xls, sheet_name="Emis_item")
    itm.columns = [str(c).strip() for c in itm.columns]

    itm["Commodity"]     = itm["Item_Elasticity_Map"].map(norm)
    itm["Commodity_agg"] = itm["Item_Cat2"].map(norm)

    # Allow only four categories; map blanks or unknown categories to Other.
    allowed = {"crop", "meat", "dairy", "other"}
    itm["Commodity_agg"] = itm["Commodity_agg"].apply(
        lambda x: "Other" if pd.isna(x) or str(x).strip().lower() not in allowed else str(x).strip().title()
    )

    return reg, itm



# Fill non-cross tables by Region-Commodity, then Region-Commodity_agg.

def fill_non_cross_with_region_and_cat(df: pd.DataFrame, reg: pd.DataFrame, itm: pd.DataFrame, *, audit=None, sheet: str = "") -> pd.DataFrame:
    """
    Fill non-cross sheets containing Elasticity_* columns in two stages:
      Stage 1: Region-Commodity means.
      Stage 2: Region-Commodity_agg means.
    """
    if df is None or df.empty:
        return df

    df = df.copy()
    # Normalize key columns.
    for c in ["Country", "Commodity"]:
        if c in df.columns:
            df[c] = df[c].map(norm)

    # Target columns to fill
    raw_target_cols = [c for c in ["Elasticity_mean", "Elasticity_min", "Elasticity_max"] if c in df.columns]
    numeric_targets = [c for c in raw_target_cols if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_targets:
        # Return directly if no target columns exist.
        return df

    # Join Region information.
    df = df.merge(reg, on="Country", how="left")

    # Stage 1: Region-Commodity means.
    # Group only rows with a Region.
    has_region = df["Region"].notna()

    if numeric_targets:
        grp1 = df.loc[has_region].groupby(["Region", "Commodity"])[numeric_targets]
        reg_comm_means = grp1.transform("mean").reindex(df.index)

        # Fill using stage-1 means.
        for col in numeric_targets:
            mask = df[col].isna() & df["Region"].notna() & reg_comm_means[col].notna()
            if audit is not None:
                audit.record(df, mask, col, ["Region", "Commodity"], sheet, "Region-Commodity", reg_comm_means[col])
            df.loc[mask, col] = reg_comm_means.loc[mask, col]

    # Stage 2: Region-Commodity_agg means.
    # Join Commodity_agg.
    df = df.merge(itm, on="Commodity", how="left")
    # Unmapped commodities were assigned Other by load_mappings.
    has_region_cat = df["Region"].notna() & df["Commodity_agg"].notna()
    if has_region_cat.any() and numeric_targets:
        grp2 = df.loc[has_region_cat].groupby(["Region", "Commodity_agg"])[numeric_targets]
        reg_cat_means = grp2.transform("mean").reindex(df.index)

        for col in numeric_targets:
            mask = df[col].isna() & has_region_cat & reg_cat_means[col].notna()
            if audit is not None:
                audit.record(df, mask, col, ["Region", "Commodity_agg"], sheet, "Region-Commodity_agg", reg_cat_means[col])
            df.loc[mask, col] = reg_cat_means.loc[mask, col]

    # Remove helper columns.
    return df.drop(columns=[c for c in ["Region", "Commodity_agg"] if c in df.columns])



# Cross tables: zero -> NaN -> Region-Commodity mean -> zero for remaining NaNs.

def fill_cross_mean_with_region(df: pd.DataFrame, reg: pd.DataFrame, *, audit=None, sheet: str = "") -> pd.DataFrame:
    """
    For wide cross-mean tables with Country, Commodity, and cross-item columns.
    Logic:
      - Treat every zero as missing (NaN).
      - Join Region and fill each cross column with Region-Commodity means.
      - Replace remaining NaNs with zero.
    """
    if df is None or df.empty:
        return df

    df = df.copy()
    for c in ["Country", "Commodity"]:
        if c in df.columns:
            df[c] = df[c].map(norm)

    # Cross columns are all columns except Country and Commodity.
    cross_cols_all = [c for c in df.columns if c not in ["Country", "Commodity"]]
    num_cols = [c for c in cross_cols_all if pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        return df

    # 0 -> NaN
    df[num_cols] = df[num_cols].replace(0, np.nan)

    # Join Region.
    df = df.merge(reg, on="Country", how="left")
    has_region = df["Region"].notna()

    if has_region.any():
     # Compute Region-Commodity means separately for numeric columns.
        grp = df.loc[has_region].groupby(["Region", "Commodity"])[num_cols]
        reg_comm_means = grp.transform("mean").reindex(df.index)
        for col in num_cols:
             mask = df[col].isna() & df["Region"].notna() & reg_comm_means[col].notna()
             if audit is not None:
                 audit.record(df, mask, col, ["Region", "Commodity"], sheet, "Region-Commodity", reg_comm_means[col])
             df.loc[mask, col] = reg_comm_means.loc[mask, col]
    # Remaining NaN -> zero.
    df[num_cols] = df[num_cols].fillna(0)

    return df.drop(columns=["Region"])



FILL_COLUMNS = ["Fill_id", "Sheet", "Country", "Commodity", "Column", "Stage", "Value", "Donor_set"]


class FillAudit:
    """Normalized dependency graph; repeated mapping donors retain their multiplicity."""

    def __init__(self) -> None:
        self.rows = []
        self.donor_sets = {}
        self.state = {}

    def record(self, frame: pd.DataFrame, mask: pd.Series, column: str,
               groups: list, sheet: str, stage: str, values: pd.Series) -> None:
        if not mask.any():
            return
        donors_by_group = {}
        needed = set(tuple(frame.loc[i, groups]) for i in frame.index[mask])
        for group, donors in frame.loc[frame[column].notna()].groupby(groups, sort=False):
            if group not in needed:
                continue
            counts = Counter()
            for _, donor in donors.iterrows():
                key = (sheet, donor.Country, donor.Commodity, column)
                source = self.state.get(key)
                if source is None:
                    cross = column if sheet in CROSS_MEAN_SHEETS else ""
                    source = "P:" + parameter_id(sheet, donor.Country, donor.Commodity, cross)
                counts[source] += 1
            payload = json.dumps(dict(sorted(counts.items())), separators=(",", ":"))
            set_id = hashlib.sha256(payload.encode()).hexdigest()[:24]
            self.donor_sets[set_id] = payload
            donors_by_group[group] = set_id
        # Snapshot all donors before changing any target state, as transform('mean') does.
        for i in frame.index[mask]:
            row = frame.loc[i]
            key = (sheet, row.Country, row.Commodity, column)
            fill_id = "F:" + hashlib.sha256(json.dumps([*key, stage]).encode()).hexdigest()[:24]
            set_id = donors_by_group[tuple(row[groups])]
            self.rows.append({"Fill_id": fill_id, "Sheet": sheet, "Country": row.Country,
                              "Commodity": row.Commodity, "Column": column, "Stage": stage,
                              "Value": values.loc[i], "Donor_set": set_id})
            self.state[key] = fill_id

    def tables(self) -> dict:
        return {
            "Fill_ledger": pd.DataFrame(self.rows, columns=FILL_COLUMNS).drop_duplicates(),
            "Fill_donor_sets": pd.DataFrame(self.donor_sets.items(), columns=["Donor_set", "Donor_parameter_counts"]),
        }


def validate_source_contract(sheets: dict, expected_basis: str) -> dict:
    required = {"Run_config", "Source_records", "Source_ledger", "Parse_review",
                "Energy_price_response", "Climate_parameter_review", "Transformation_review",
                "Global_source_reference", "Outlier_review", *NON_CROSS_SHEETS, *CROSS_MEAN_SHEETS}
    if not required.issubset(sheets):
        raise ValueError(f"Run S0_01 first; missing review sheets: {sorted(required - set(sheets))}")
    cfg = dict(sheets["Run_config"][["Key", "Value"]].itertuples(index=False, name=None))
    expected = {
        "Schema_version": SCHEMA_VERSION, "Stage": "S0_01", "Supply_response_basis": expected_basis,
        "Supply_response_variable": SUPPLY_BASES[expected_basis], "Supply_driver_role": "commodity_price",
        "Supply_parameter_unit": PRICE_UNIT, "Horizon_policy": "metadata_only_original_direct_average",
        "Climate_policy": "quarantined_pending_model_contract", "Global_policy": "archive_only_no_country_donors",
        "Outlier_policy": OUTLIER_POLICY,
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"Run S0_01 first; incompatible Run_config {key}: {cfg.get(key)!r}; expected {value!r}")
    if float(cfg.get("Max_abs_elasticity", np.nan)) != MAX_ABS_ELASTICITY:
        raise ValueError("Run S0_01 first; incompatible absolute-elasticity threshold")
    records = sheets["Source_records"]
    if records.Source_row.duplicated().any():
        raise ValueError("Duplicate Source_row in provenance")
    source_rows = records.set_index("Source_row")
    ledger = sheets["Source_ledger"].copy()
    ledger["Cross_item"] = ledger.Cross_item.fillna("")
    if ledger.Parameter_id.duplicated().any():
        raise ValueError("Duplicate Parameter_id in provenance")
    eligible = records.Eligible.eq(True)
    # Independently check donors; never trust an Eligible flag alone.
    invalid = records.Model_use.fillna("").str.startswith("hold_") | records.Selected.ne(1)
    invalid |= records.Effective_driver_role.eq("energy_input_price")
    invalid |= records.Revision_issue.fillna("").str.split(";").map(lambda issues: "E11" in issues)
    invalid |= records.Model_use.eq("global_demand_reference")
    invalid |= records.Element_Class.eq("Supply-Temperature")
    reviewed = records.Revision_issue.fillna("").ne("")
    invalid |= reviewed & ~records.Effective_parse_status.isin(ACCEPTED_PARSE)
    invalid |= ~np.isfinite(pd.to_numeric(records.Effective_value, errors="coerce"))
    invalid |= pd.to_numeric(records.Effective_value, errors="coerce").abs().gt(MAX_ABS_ELASTICITY)
    invalid |= reviewed & ~np.isclose(pd.to_numeric(records.Elasticity_clean, errors="coerce"),
                                    records.Effective_value, equal_nan=False)
    supply = records.DS_Class.eq("Supply")
    consistent = (records.Response_variable.eq(SUPPLY_BASES[expected_basis])
                  & records.Response_status.eq("verified") & records.Parameter_unit.eq(PRICE_UNIT)
                  & records.Effective_driver_role.eq("commodity_price") & records.Model_use.eq(expected_basis))
    invalid |= supply & ~consistent
    if (eligible & invalid).any():
        raise ValueError("Source_records contains ineligible donors marked Eligible")
    if records.Input_SHA256.ne(cfg["Input_SHA256"]).any():
        raise ValueError("Input hash mismatch between Run_config and Source_records")
    checked_sets = {}
    for row in ledger.itertuples(index=False):
        cross = row.Cross_item
        if row.Parameter_id != parameter_id(row.Sheet, row.Country, row.Commodity, cross):
            raise ValueError("Invalid parameter identity")
        if row.Supply_response_basis != expected_basis:
            raise ValueError("Mixed supply bases in Source_ledger")
        key = str(row.Source_rows)
        if key not in checked_sets:
            indices = [int(value) for value in key.split(";")]
            donors = source_rows.loc[indices]
            if not donors.Eligible.eq(True).all():
                raise ValueError("Source_ledger references an excluded donor")
            vals = donors.Effective_value.to_numpy(dtype=float)
            checked_sets[key] = (vals.mean(), vals.min(), vals.max(), len(vals))
        if not np.allclose([row.mean, row.min, row.max, row.n], checked_sets[key], rtol=1e-10, atol=1e-12):
            raise ValueError(f"Statistics do not match source records: {row.Parameter_id}")
    # Validate every numerical sheet against its source ledger, including zeros with n>0.
    for sheet in NON_CROSS_SHEETS + CROSS_MEAN_SHEETS:
        frame = sheets[sheet]
        if frame.duplicated(["Country", "Commodity"]).any():
            raise ValueError(f"Duplicate target keys before filling: {sheet}")
        scoped = ledger.loc[ledger.Sheet.eq(sheet)]
        lookup = {(r.Country, r.Commodity, r.Cross_item): r for r in scoped.itertuples(index=False)}
        if sheet in NON_CROSS_SHEETS:
            for r in frame.itertuples(index=False):
                source = lookup.get((r.Country, r.Commodity, ""))
                actual = [r.Elasticity_mean, r.Elasticity_min, r.Elasticity_max, r.n]
                target = [source.mean, source.min, source.max, source.n] if source else [np.nan, np.nan, np.nan, 0]
                if not np.allclose(actual, target, equal_nan=True, rtol=1e-10, atol=1e-12):
                    raise ValueError(f"Untraced numerical value: {sheet}/{r.Country}/{r.Commodity}")
        else:
            cross_columns = list(frame.columns[2:])
            allowed = set(sheets["Supply-Own-Price"].Commodity)
            if set(cross_columns) != allowed or list(frame.columns[:2]) != ["Country", "Commodity"]:
                raise ValueError(f"Unexpected cross columns (metadata must be separate): {sheet}")
            for stat in ["mean", "min", "max", "n"]:
                stat_name = sheet.removesuffix("mean") + stat
                values = sheets[stat_name]
                if not values[["Country", "Commodity"]].equals(frame[["Country", "Commodity"]]):
                    raise ValueError(f"Cross table key mismatch: {stat_name}")
                expected_values = np.zeros((len(frame), len(cross_columns)))
                row_positions = {(r.Country, r.Commodity): i for i, r in enumerate(frame.itertuples(index=False))}
                col_positions = {name: i for i, name in enumerate(cross_columns)}
                for (country, commodity, cross), source in lookup.items():
                    expected_values[row_positions[(country, commodity)], col_positions[cross]] = getattr(source, stat)
                if not np.allclose(values[cross_columns].to_numpy(dtype=float), expected_values, rtol=1e-10, atol=1e-12):
                    raise ValueError(f"Untraced numerical values: {stat_name}")
    return cfg


def active_country_proxies(reg: pd.DataFrame, sheets: dict) -> dict[str, str]:
    """Apply the project policy when the target is in this workbook's country universe."""
    countries = set(reg.Country)
    observed = set().union(*(set(sheets[name].Country.map(norm))
                            for name in PARAMETER_SHEETS if name in sheets))
    proxies = {target: donor for target, donor in COUNTRY_PROXIES.items()
               if target in countries or target in observed}
    for target, donor in proxies.items():
        if target not in countries or donor not in countries:
            raise ValueError(f"Country proxy needs dictionary entries for {target} and {donor}")
        for name in PARAMETER_SHEETS:
            if name in sheets and not sheets[name].Country.map(norm).eq(donor).any():
                raise ValueError(f"Country proxy donor {donor} missing from {name}")
    return proxies


def legacy_key(value: object) -> str:
    """Align established spellings, including the explicit Cotton -> Cutton alias."""
    if pd.isna(value):
        return ""
    key = re.sub(r"[\s_,]+", " ", str(value).strip()).casefold()
    return "cutton" if key == "cotton" else key


def legacy_m49(value: object) -> str:
    if pd.isna(value):
        return ""
    try:
        number = float(str(value).strip().strip("'\""))
        return f"{int(number):03d}" if np.isfinite(number) and number.is_integer() else ""
    except ValueError:
        return ""


def supplement_legacy_parameters(sheets: dict, reference: dict, reg: pd.DataFrame,
                                  audit: FillAudit, source_file: Path, source_hash: str) -> pd.DataFrame:
    """Fill missing means from the authorized formal workbook, retaining its statistics.

    Run after regional filling and before country proxies. Legacy values never become
    regional donors or eligible raw observations. Existing finite means, including zero,
    remain unchanged. Original (pre-adjustment) means stay in the reference ledger.
    """
    value_cols = ["Elasticity_mean", "Elasticity_min", "Elasticity_max", "n"]
    ledger_cols = ["Legacy_id", "Sheet", "Country", "Commodity", "Source_file", "Source_SHA256",
                   "Source_sheet", "Source_excel_row", "Source_country", "Source_commodity",
                   *value_cols, "Source_original_mean", "Source_level", "Policy"]
    ledger = {}
    rejected = []
    for name in ["Demand-Population", "Supply-Yield"]:
        if name in sheets:
            continue
        # Use the current country/commodity universe, not the old workbook's row order.
        population = sheets["Supply-Own-Price"][["Country", "Commodity"]].drop_duplicates().copy()
        population = population.merge(reg.drop(columns=["Region"], errors="ignore"), on="Country", how="left")
        for col in value_cols:
            population[col] = 0 if col == "n" else np.nan
        population["source_level"] = "missing"
        sheets[name] = population
    for name in LEGACY_SHEETS:
        if name not in reference:
            raise ValueError(f"Legacy reference missing sheet: {name}")
        source = reference[name]
        if not {"Commodity", "Elasticity_mean"}.issubset(source):
            raise ValueError(f"Legacy reference missing parameter columns: {name}")
        country_col = next((c for c in ["Country_label", "Country"] if c in source), None)
        if country_col is None and "M49_Country_Code" not in source:
            raise ValueError(f"Legacy reference missing country identifiers: {name}")
        by_code, by_name = {}, {}
        for i, row in source.reset_index(drop=True).iterrows():
            values = [pd.to_numeric(row.get(c, np.nan), errors="coerce") for c in value_cols]
            commodity = legacy_key(row.Commodity)
            if name == "Supply-Own-Price" and commodity not in {legacy_key(c) for c in LEGACY_SUPPLY_ITEMS}:
                continue
            if not commodity or not np.isfinite(values[0]):
                continue
            if any(abs(v) > MAX_ABS_ELASTICITY for v in values[:3] if pd.notna(v)):
                rejected.append({"Sheet": name, "Source_excel_row": i + 2, "Commodity": row.Commodity,
                                 **dict(zip(value_cols, values)), "Reason": "absolute_elasticity_gt_10"})
                continue
            country = row[country_col] if country_col else ""
            donor = {"row": i + 2, "country": country, "commodity": row.Commodity,
                     "values": values, "original_mean": row.get("Elasticity_mean_org", np.nan),
                     "source_level": row.get("source_level", "")}
            for lookup, identity in [(by_code, legacy_m49(row.get("M49_Country_Code", np.nan))),
                                     (by_name, legacy_key(country))]:
                if not identity:
                    continue
                key = (identity, commodity)
                if key in lookup and not np.allclose(lookup[key]["values"], values, equal_nan=True,
                                                     rtol=1e-10, atol=1e-12):
                    raise ValueError(f"Conflicting legacy references: {name}/{identity}/{commodity}")
                lookup.setdefault(key, donor)
        target = sheets[name].copy()
        indices, replacements = [], []
        for i, row in target.loc[target.Elasticity_mean.isna()].iterrows():
            commodity = legacy_key(row.Commodity)
            if name == "Supply-Own-Price" and commodity not in {legacy_key(c) for c in LEGACY_SUPPLY_ITEMS}:
                continue
            donor = by_code.get((legacy_m49(row.get("M49_Country_Code", np.nan)), commodity))
            if donor is None:
                donor = by_name.get((legacy_key(row.Country), commodity))
            if donor is None:
                continue
            indices.append(i)
            replacements.append(donor["values"])
            ref = "L:" + parameter_id(name, row.Country, row.Commodity)
            ledger[ref] = {"Legacy_id": ref, "Sheet": name, "Country": row.Country,
                           "Commodity": row.Commodity, "Source_file": str(source_file),
                           "Source_SHA256": source_hash, "Source_sheet": name,
                           "Source_excel_row": donor["row"], "Source_country": donor["country"],
                           "Source_commodity": donor["commodity"],
                           **dict(zip(value_cols, donor["values"])),
                           "Source_original_mean": donor["original_mean"],
                           "Source_level": donor["source_level"],
                           "Policy": ("legacy_egg_after_current_regional_dairy_exhausted"
                                      if name == "Supply-Own-Price" and commodity == "egg"
                                      else "user_authorized_legacy_current_mean_and_source_statistics")}
            for col in value_cols:
                audit.state[(name, row.Country, row.Commodity, col)] = ref
        if indices:
            target.loc[indices, value_cols] = np.asarray(replacements, dtype=float)
            target.loc[indices, "source_level"] = "legacy_formal"
        sheets[name] = target
    sheets["Legacy_outlier_review"] = pd.DataFrame(rejected, columns=[
        "Sheet", "Source_excel_row", "Commodity", *value_cols, "Reason"])
    return pd.DataFrame(ledger.values(), columns=ledger_cols)


def apply_country_proxies(sheets: dict, reg: pd.DataFrame, audit: FillAudit,
                          proxies: dict[str, str]) -> pd.DataFrame:
    """Copy final donor statistics, including missingness, without adding regional donors."""
    columns = ["Sheet", "Country", "Donor_country", "Commodity", "Column", "Value",
               "Status", "Donor_reference", "Donor_statistic"]
    rows = []
    source_ids = set(sheets["Source_ledger"].Parameter_id)
    for target, donor in proxies.items():
        metadata = reg.loc[reg.Country.eq(target)].iloc[0]
        for name in PARAMETER_SHEETS:
            if name not in sheets:
                continue
            frame = sheets[name]
            borrowed = frame.loc[frame.Country.map(norm).eq(donor)].copy()
            if "_Cross_" in name:
                source_sheet = name.rsplit("_", 1)[0] + "_mean"
                value_cols = list(sheets[source_sheet].columns[2:])
                # Cross means have geographic metadata after their price columns.
                value_cols = [c for c in value_cols if c in set(sheets["Supply-Own-Price"].Commodity)]
                statistic = name.rsplit("_", 1)[1]
            else:
                source_sheet = name
                value_cols = [c for c in frame if c.startswith("Elasticity_") or c == "n"]
                statistic = ""
            for _, record in borrowed[["Commodity", *value_cols]].drop_duplicates().iterrows():
                for col in value_cols:
                    value = record[col]
                    cross = col if "_Cross_" in name else ""
                    pid = parameter_id(source_sheet, donor, record.Commodity, cross)
                    reference = audit.state.get((name, donor, record.Commodity, col))
                    if reference is None:
                        reference = "P:" + pid if pid in source_ids else ""
                    rows.append({"Sheet": name, "Country": target, "Donor_country": donor,
                                 "Commodity": record.Commodity, "Column": col, "Value": value,
                                 "Status": "donor_missing" if pd.isna(value) else (
                                     "copied" if reference else "copied_no_source_observation"),
                                 "Donor_reference": reference,
                                 "Donor_statistic": statistic or col})
            # Replace every geographic field, including merge-suffixed fields such as Note_x.
            for col in reg.columns:
                output_col = col if col in borrowed else col + "_x"
                if output_col in borrowed:
                    borrowed[output_col] = metadata[col]
            borrowed["Country"] = target
            if "source_level" in borrowed:
                borrowed["source_level"] = f"country_proxy:{donor}"
            sheets[name] = pd.concat([frame.loc[~frame.Country.map(norm).eq(target)], borrowed],
                                     ignore_index=True)
    return pd.DataFrame(rows, columns=columns)


def correct_positive_demand_own_prices(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the final mean-only sign rule; keep source statistics and fill history intact.

    This runs after filling so the rule cannot change donor averages. Stored min/max
    remain upstream statistics, rather than bounds recalculated for the corrected mean.
    Excel row numbers refer to the final worksheet, including agreeing duplicate rows.
    """
    result = df.copy()
    values = pd.to_numeric(result["Elasticity_mean"], errors="coerce")
    positive = values.gt(0) & np.isfinite(values)
    columns = ["Sheet", "Country", "Commodity", "Column", "Value_before", "Value_after",
               "Output_excel_rows", "Affected_rows", "Stage", "Rule"]
    if not positive.any():
        return result, pd.DataFrame(columns=columns)

    changes = result.loc[positive, ["Country", "Commodity"]].copy()
    changes["Value_before"] = values.loc[positive].to_numpy()
    changes["Value_after"] = -changes["Value_before"]
    changes["Output_excel_row"] = np.flatnonzero(positive.to_numpy()) + 2
    result.loc[positive, "Elasticity_mean"] = -values.loc[positive]
    ledger = changes.groupby(["Country", "Commodity", "Value_before", "Value_after"],
                             sort=False, dropna=False).agg(
        Output_excel_rows=("Output_excel_row", lambda rows: ";".join(map(str, rows))),
        Affected_rows=("Output_excel_row", "size"),
    ).reset_index()
    ledger["Sheet"] = "Demand-Own-Price"
    ledger["Column"] = "Elasticity_mean"
    ledger["Stage"] = "after_fill_and_country_proxy"
    ledger["Rule"] = DEMAND_OWN_SIGN_POLICY
    return result, ledger[columns]


def fill_workbook(input_xlsx: Path, mapping_xlsx: Path, output_xlsx: Path,
                  supply_basis: str = SUPPLY_RESPONSE_BASIS, overwrite: bool = True, *,
                  legacy_xlsx: Path | None = LEGACY_ELA) -> Path:
    input_xlsx, mapping_xlsx, output_xlsx = map(lambda p: Path(p).resolve(), [input_xlsx, mapping_xlsx, output_xlsx])
    legacy_xlsx = Path(legacy_xlsx).resolve() if legacy_xlsx is not None else None
    if output_xlsx in {input_xlsx, mapping_xlsx, legacy_xlsx}:
        raise ValueError("Output cannot replace an input workbook")
    if output_xlsx.exists() and not overwrite:
        raise FileExistsError(f"Output exists (use --overwrite explicitly): {output_xlsx}")
    with pd.ExcelFile(input_xlsx) as xls:
        sheets = {name: pd.read_excel(xls, sheet_name=name) for name in xls.sheet_names}
    validate_source_contract(sheets, supply_basis)
    reg, itm = load_mappings(mapping_xlsx)
    proxies = active_country_proxies(reg, sheets)
    # Remove overridden target observations before computing any regional averages.
    for name in PARAMETER_SHEETS:
        if name in sheets and proxies:
            sheets[name] = sheets[name].loc[~sheets[name].Country.map(norm).isin(proxies)].copy()
    audit = FillAudit()
    for name in NON_CROSS_SHEETS:
        # All climate rows are missing under this contract; do not fabricate donors.
        sheets[name] = fill_non_cross_with_region_and_cat(sheets[name], reg, itm, audit=audit, sheet=name)
    for name in CROSS_MEAN_SHEETS:
        sheets[name] = fill_cross_mean_with_region(sheets[name], reg, audit=audit, sheet=name)
    sheets.update(audit.tables())
    legacy_hash = ""
    if legacy_xlsx is not None:
        legacy_hash = sha256_file(legacy_xlsx)
        with pd.ExcelFile(legacy_xlsx) as xls:
            reference = {name: pd.read_excel(xls, sheet_name=name) for name in LEGACY_SHEETS}
        sheets["Legacy_parameter_ledger"] = supplement_legacy_parameters(
            sheets, reference, reg, audit, legacy_xlsx, legacy_hash)
    sheets["Country_proxy_ledger"] = apply_country_proxies(sheets, reg, audit, proxies)
    sheets["Demand-Own-Price"], sign_ledger = correct_positive_demand_own_prices(
        sheets["Demand-Own-Price"])
    sheets["Demand_own_sign_ledger"] = sign_ledger
    gaps = []
    for name in NON_CROSS_SHEETS + [s for s in ["Demand-Population", "Supply-Yield"] if s in sheets]:
        for row in sheets[name].loc[sheets[name].Elasticity_mean.isna(), ["Country", "Commodity"]].drop_duplicates().itertuples(index=False):
            reason = "no_verified_climate_donors" if name == "Supply-Temperature" else "no_compatible_donor"
            if legacy_xlsx is not None and name in LEGACY_SHEETS:
                reason = "no_matching_legacy_reference"
            gaps.append({"Sheet": name, "Country": row.Country, "Commodity": row.Commodity,
                         "Reason": reason})
    sheets["Unfilled_review"] = pd.DataFrame(gaps, columns=["Sheet", "Country", "Commodity", "Reason"])
    cfg = {"Stage": "S0_02", "Input_file": str(input_xlsx), "Input_SHA256": sha256_file(input_xlsx),
           "Mapping_file": str(mapping_xlsx), "Mapping_SHA256": sha256_file(mapping_xlsx),
           "Supply_response_basis": supply_basis, "Created_UTC": datetime.now(timezone.utc).isoformat(),
           "Filler_SHA256": sha256_file(Path(__file__)), "Validation": "source_contract_passed",
           "Fill_weighting": "original_unweighted_means_mapping_multiplicity_preserved",
           "Cross_zero_policy": "original_zero_nan_regional_fill_zero_E26_unchanged",
           "Statistics_policy": "regional_fill_then_legacy_reference_then_country_proxy_then_demand_own_sign",
           "Demand_own_sign_policy": DEMAND_OWN_SIGN_POLICY,
           "Demand_own_sign_stage": "after_fill_and_country_proxy",
           "Demand_own_sign_corrected_parameters": len(sign_ledger[["Country", "Commodity"]].drop_duplicates()),
           "Demand_own_sign_corrected_rows": int(sign_ledger.Affected_rows.sum()),
           "Demand_own_sign_statistics": "mean_only_upstream_min_max_n_retained",
           "Country_proxies": json.dumps(proxies, sort_keys=True),
           "Country_proxy_policy": "replace_after_regional_fill_target_excluded_from_donors_keep_target_metadata",
           "Country_proxy_n_policy": "borrowed_donor_count_not_target_observation_count",
           "Legacy_reference_file": str(legacy_xlsx) if legacy_xlsx is not None else "disabled",
           "Legacy_reference_SHA256": legacy_hash,
           "Legacy_reference_sheets": ";".join(LEGACY_SHEETS) if legacy_xlsx is not None else "",
           "Legacy_supply_own_items": ";".join(sorted(LEGACY_SUPPLY_ITEMS)),
           "Egg_policy": "current_region_commodity_then_region_dairy_then_legacy_egg",
           "Outlier_policy": OUTLIER_POLICY, "Max_abs_elasticity": MAX_ABS_ELASTICITY,
           "Legacy_reference_policy": "missing_means_only_after_regional_fill_before_country_proxy",
           "Legacy_statistics_policy": "copy_current_mean_and_original_min_max_n_no_recalibration"}
    sheets["Fill_run_config"] = pd.DataFrame(cfg.items(), columns=["Key", "Value"])
    write_tables(sheets, output_xlsx)
    return output_xlsx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=IN_ELA)
    parser.add_argument("--mapping", type=Path, default=IN_RMAP)
    parser.add_argument("--output", type=Path, default=OUT_ELA)
    parser.add_argument("--legacy-reference", type=Path, default=LEGACY_ELA,
                        help="Formal workbook supplying missing population, temperature, yield and scoped supply-own parameters.")
    parser.add_argument("--supply-response-basis", choices=sorted(SUPPLY_BASES), default=SUPPLY_RESPONSE_BASIS)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=True,
                        help="Overwrite existing output files (default: enabled).")
    args = parser.parse_args()
    print("Done:", fill_workbook(args.input, args.mapping, args.output, args.supply_response_basis,
                                args.overwrite, legacy_xlsx=args.legacy_reference))


if __name__ == "__main__":
    main()
