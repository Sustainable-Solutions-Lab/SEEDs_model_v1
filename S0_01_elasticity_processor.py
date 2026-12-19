# -*- coding: utf-8 -*-
"""
S0.5 Elasticity Processor: many-to-many mapping, wide outputs only, fully documented.
================================================================
Objectives:
  Generate wide elasticity tables by country, target commodity (Commodity Map/All), and six Element categories.
  Cross-price columns are fixed to the Commodity All allowlist in Item map;
  initialize every country-commodity cross-price vector to zero, then overwrite with observations.

Sources in Elasticity_v3_20261017.xlsx:
  - raw_all: Original entries with Commodity, Cross_price_item, Element Map, D/S, Region, Selected, Elasticity.
  - Item map: Commodity Map, Commodity Raw, Commodity All; optional Cross_price_item Map/Raw.
  - Region map: Region_label_new, Region_Elasticity_v3, Region_Elasticity_keep.
  - Context map and raw_all review fields: isolate E01/E02/E11/E14/E16/E25.
    Default supply basis is verified output_price_response; horizon is metadata only.
    Review and source-ledger sheets accompany the unchanged numerical table layouts.

Core rules:
  1) Retain raw_all records with Selected==1 only.
  2) Use many-to-many Map-Raw mappings:
     - forward: map_token_lc -> {original raw strings, ...}.
     - reverse:  raw_lc        -> {map_token_lc, ...}
     Semicolon-separated Map tokens may share one Raw; a Map token may appear in several rows and map to multiple Raw values.
  3) Classify six Elements strictly by Element Map + D/S, without using Cross_price_item.
     Demand-Cross-Price / Demand-Income / Demand-Own-Price /
     Supply-Cross-Price / Supply-Own-Price / Supply-Temperature
  4) Three fallback levels:
     Country (Region_Elasticity_v3) -> region (Region_Elasticity_keep) -> countries in the same keep group (peers).
     - Non-cross-price: aggregate raw values/regions with n-weighted means, minimum min, maximum max, and summed n.
     - Cross-price: aggregate (main_raw, cross_raw) by country/region/peer, then reverse-map cross_raw to target tokens.
             Combine multiple sources per target token using the same n-weighting rules; output Commodity All columns with missing values zero.
  5) Outputs:
     - Demand/Supply Cross: four matrices each (mean/min/max/n), indexed by Country/Commodity, with Commodity All columns.
     - Four non-cross categories: one table each with Elasticity_mean/min/max/n and source_level.

"""

from __future__ import annotations
from config_paths import get_data_path
import pandas as pd
import numpy as np
import re
import argparse
import hashlib
import json
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from config_paths import get_input_base

ELASTICITY_DIR = Path(get_data_path('retired_raw_unused'))
INPUT_XLSX = ELASTICITY_DIR / "Elasticity_v3_20261017.xlsx"
OUTPUT_XLSX = ELASTICITY_DIR / "Elasticity_v3_processed_out3.1_20261017.xlsx"


# Text normalization helpers

def norm(s):
    """Trim edges, normalize dashes, and collapse repeated spaces; preserve display case."""
    if pd.isna(s):
        return np.nan
    s = str(s).strip().replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s)
    return s

def canon(s):
    """Apply norm, lowercase, replace underscores/hyphens with spaces, and trim.
    Use for matching independent of case, hyphens, and repeated spaces."""
    if pd.isna(s):
        return np.nan
    s0 = norm(s).lower().replace("_", " ").replace("-", " ").strip()
    return s0

def lc(x):
    """Lowercase and trim strings only; return other values unchanged."""
    return x.lower().strip() if isinstance(x, str) else x

def find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Find candidate columns ignoring case/hyphen/spacing differences; return the actual name."""
    cmap = {canon(c): c for c in df.columns}
    for cand in candidates:
        key = canon(cand)
        if key in cmap:
            return cmap[key]
    return None


# Many-to-many Map-Raw mappings

def build_maps_many_to_many(df_map: pd.DataFrame, map_col: str, raw_col: str):
    """Build from Item map:
       forward: {map_token_lc -> set(original raw strings)}.
       reverse: { raw_lc        -> set(map_token_lc) }
       - Map supports semicolon-separated values.
       - Lowercase keys enable case-insensitive matching.
       - Preserve Raw strings for review and export."""
    forward: Dict[str, Set[str]] = defaultdict(set)
    reverse: Dict[str, Set[str]] = defaultdict(set)
    # Read each mapping row; Commodity Map may contain 'a;b;c'.
    for _, r in df_map[[map_col, raw_col]].dropna(how="any").iterrows():
        raw_v = norm(r[raw_col])     # Clean without changing case.
        raw_lc = lc(raw_v)           # Lowercase key
        for tok in str(r[map_col]).split(";"):
            token = norm(tok)
            if not token:
                continue
            token_lc = lc(token)     # Target token as a lowercase key
            forward[token_lc].add(raw_v)
            reverse[raw_lc].add(token_lc)
    return forward, reverse


# Element classification strictly from Element Map + D/S

def classify_element_ds(element_text: Optional[str], ds_text: Optional[str]) -> Tuple[str, str]:
    """Assign one of six Element categories; Cross_price_item is used only later for cross mappings."""
    # Distinguish Demand/Supply, tolerating abbreviations, case, and spaces.
    ds = (str(ds_text).strip().title() if pd.notna(ds_text) else "Demand")
    ds = "Supply" if ds.lower().startswith("sup") else "Demand"
    # Normalize Element Map text.
    em = canon(element_text)
    # Prefer exact names, allowing case/hyphen differences.
    canonical = {
        "demand cross price":      ("Demand-Cross-Price", "Demand"),
        "demand income":           ("Demand-Income",      "Demand"),
        "demand own price":        ("Demand-Own-Price",   "Demand"),
        "supply cross price":      ("Supply-Cross-Price", "Supply"),
        "supply own price":        ("Supply-Own-Price",   "Supply"),
        "supply temperature":      ("Supply-Temperature", "Supply"),
    }
    if em in canonical:
        return canonical[em]
    # Keyword fallback for nonstandard Element Map values
    if isinstance(em, str):
        if "temperature" in em or "temp" in em:
            return ("Supply-Temperature", "Supply")
        if "income" in em:
            return ("Demand-Income", "Demand")
        if "cross" in em:
            return (f"{ds}-Cross-Price", ds)
        if "own" in em or "own price" in em or "price elasticity" in em or "price" in em:
            return (f"{ds}-Own-Price", ds)
    # Final fallback: classify as Own-Price using D/S.
    return (f"{ds}-Own-Price", ds)


# Reviewed input contract (E01/E02/E11/E14/E16/E25 only).
SUPPLY_RESPONSE_BASIS = "output_price_response"
SUPPLY_BASES = {"output_price_response": "output", "area_conditional_output": "area"}
PRICE_UNIT = "dimensionless_price_elasticity"
MAX_ABS_ELASTICITY = 10.0
OUTLIER_POLICY = "exclude_abs_gt_10_before_aggregation"
SCHEMA_VERSION = "elasticity_review_20261017_v1"
REVIEW_COLUMNS = [
    "Revision_issue", "Response_variable", "Response_status", "Adjustment_horizon",
    "Horizon_status", "Driver_role", "Parameter_unit", "Source_locator", "Source_check",
    "Elasticity_original", "Elasticity_clean", "Parse_status", "Pretransform_value",
    "Transformation_rule", "Transformation_status", "Model_use", "Review_note", "Source_URL",
]
ACCEPTED_PARSE = {
    "numeric_original", "numeric_source_verified", "source_corrected",
    "missing_recovered_from_source", "source_imposed_zero", "decimal_comma_verified",
}


def text_value(value: object) -> str:
    return "" if pd.isna(value) else str(value).strip()


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parameter_id(sheet: str, country: str, commodity: str, cross_item: str = "") -> str:
    payload = json.dumps([sheet, country, commodity, cross_item], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def prepare_records(raw: pd.DataFrame, context: pd.DataFrame, input_hash: str,
                    supply_basis: str = SUPPLY_RESPONSE_BASIS,
                    formula_cells: Optional[dict] = None) -> pd.DataFrame:
    """One numerical entrance per row; audit all rows before any selection or aggregation.

    Horizon metadata is deliberately never used in eligibility or grouping. Climate
    values remain quarantined until a separate model-variable/conversion contract exists.
    """
    if supply_basis not in SUPPLY_BASES:
        raise ValueError(f"Unsupported supply response basis: {supply_basis}")
    required = ["ID", "Selected", "Elasticity", "Commodity", "Region", "D/S",
                "Element", "Element Map", "Cross_price_item", "Reference"] + REVIEW_COLUMNS
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f"Revised raw_all fields missing: {sorted(missing)}")
    context_required = {"Reference", "D/S", "Element", "Match_value", "Canonical_value", "Driver_role"}
    if not context_required.issubset(context.columns):
        raise ValueError(f"Context map fields missing: {sorted(context_required - set(context.columns))}")
    lookup = {}
    for _, row in context.iterrows():
        key = tuple(canon(row[c]) for c in ["Reference", "D/S", "Element", "Match_value"])
        value = (norm(row["Canonical_value"]), text_value(row["Driver_role"]))
        if key in lookup and lookup[key] != value:
            raise ValueError(f"Conflicting Context map key: {key}")
        lookup[key] = value

    records = raw.copy().reset_index(drop=True)
    records["Source_row"] = np.arange(2, len(records) + 2)
    records["Input_SHA256"] = input_hash
    records["Input_value"] = records["Elasticity"].astype(object)
    for row_number, formula in (formula_cells or {}).items():
        records.loc[records.Source_row.eq(row_number), "Input_value"] = formula
    records["Selected"] = pd.to_numeric(records["Selected"], errors="coerce")
    for col in ["Commodity", "Region", "D/S", "Element", "Element Map", "Cross_price_item"]:
        records[col] = records[col].map(norm)
    result = []
    for _, row in records.iterrows():
        ec, ds = classify_element_ds(row["Element Map"], row["D/S"])
        reviewed = bool(text_value(row["Revision_issue"]))
        status = text_value(row["Parse_status"])
        entry = row["Elasticity_clean"] if reviewed else row["Elasticity"]
        numeric = pd.to_numeric(entry, errors="coerce")
        finite = pd.notna(numeric) and np.isfinite(numeric)
        parse_ok = finite and (not reviewed or status in ACCEPTED_PARSE)
        parse_reason = ""
        if not finite:
            parse_reason = "missing_value" if not text_value(entry) else "parse_error_or_nonfinite"
        elif reviewed and status not in ACCEPTED_PARSE:
            parse_reason = "parse_status_not_approved"
        if not reviewed:
            status = "legacy_numeric" if finite else ("legacy_missing" if not text_value(entry) else "legacy_parse_error")
        # Match reference and variable role BEFORE falling back to commodity mappings.
        context_key = tuple(canon(row[c]) for c in ["Reference", "D/S", "Element", "Cross_price_item"])
        mapped = lookup.get(context_key)
        driver = mapped[1] if mapped else text_value(row["Driver_role"])
        cross_item = mapped[0] if mapped else row["Cross_price_item"]
        transformation_check = "not_applicable"
        if "E14" in text_value(row["Revision_issue"]).split(";"):
            formula = text_value(row["Input_value"])
            match = re.fullmatch(r"=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*/\s*2\s*", formula)
            pre = pd.to_numeric(row["Pretransform_value"], errors="coerce")
            agrees = (match is not None and text_value(row["Transformation_rule"]) == "divide_by_2"
                      and pd.notna(pre) and finite and np.isclose(float(match[1]), pre)
                      and np.isclose(float(match[1]) / 2, numeric))
            transformation_check = "arithmetic_matches_not_scientifically_verified" if agrees else "arithmetic_mismatch"
            parse_ok = False  # Existing three formulas have unverified rationale; no automatic promotion.
        model_use = text_value(row["Model_use"])
        response = text_value(row["Response_variable"])
        unit = text_value(row["Parameter_unit"])
        reasons = [parse_reason] if parse_reason else []
        if row["Selected"] != 1:
            reasons.append("not_selected")
        if model_use.startswith("hold_"):
            reasons.append(model_use)
        if ec == "Supply-Temperature":
            reasons.append("climate_model_contract_unverified")
        if transformation_check != "not_applicable":
            reasons.append("hold_transformation")
        if driver == "energy_input_price":
            reasons.append("separate_energy_price_response")
        if "E11" in text_value(row["Revision_issue"]).split(";") or model_use == "global_demand_reference":
            reasons.append("global_reference_only")
        if ds == "Supply" and ec != "Supply-Temperature":
            if (response != SUPPLY_BASES[supply_basis] or text_value(row["Response_status"]) != "verified"
                    or unit != PRICE_UNIT or driver != "commodity_price" or model_use != supply_basis):
                reasons.append("supply_basis_or_definition_mismatch")
        eligible_before_outlier = bool(parse_ok and not reasons)
        outlier = bool(finite and abs(numeric) > MAX_ABS_ELASTICITY)
        if outlier:
            reasons.append("absolute_elasticity_gt_10")
        eligible = bool(parse_ok and not reasons)
        if eligible:
            destination = "model_parameter_candidate"
        elif driver == "energy_input_price":
            destination = "Energy_price_response"
        elif ec == "Supply-Temperature":
            destination = "Climate_parameter_review"
        elif transformation_check != "not_applicable":
            destination = "Transformation_review"
        elif "global_reference_only" in reasons:
            destination = "Global_source_reference"
        elif outlier:
            destination = "Outlier_review"
        else:
            destination = "Source_records_only"
        result.append({
            "Element_Class": ec, "DS_Class": ds, "Reviewed": reviewed,
            "Effective_value": float(numeric) if finite else np.nan,
            "Effective_parse_status": status, "Parse_problem": parse_reason,
            "Effective_driver_role": driver, "Cross_price_item": cross_item,
            "Context_matched": mapped is not None, "Transformation_check": transformation_check,
            "Eligible": eligible, "Disposition": destination,
            "Eligible_before_outlier": eligible_before_outlier, "Outlier_excluded": outlier,
            "Exclusion_reason": ";".join(dict.fromkeys(reasons)),
        })
    extra = pd.DataFrame(result, index=records.index)
    records["Cross_price_item_original"] = records["Cross_price_item"]
    for col in extra.columns:
        records[col] = extra[col]
    records["Elasticity"] = records["Effective_value"]
    return records


def process_workbook(input_xlsx: Path, output_xlsx: Path,
                     supply_basis: str = SUPPLY_RESPONSE_BASIS, overwrite: bool = True) -> Path:
    input_xlsx, output_xlsx = Path(input_xlsx).resolve(), Path(output_xlsx).resolve()
    if input_xlsx == output_xlsx:
        raise ValueError("Output cannot replace the raw input workbook")
    if output_xlsx.exists() and not overwrite:
        raise FileExistsError(f"Output exists (use --overwrite explicitly): {output_xlsx}")
    input_hash = sha256_file(input_xlsx)
    with pd.ExcelFile(input_xlsx) as xls:
        frames = {name: pd.read_excel(xls, sheet_name=name)
                  for name in ["raw_all", "Item map", "Region map", "Context map"]}
    for frame in frames.values():
        frame.columns = [str(c).strip() for c in frame.columns]
    from openpyxl import load_workbook
    workbook = load_workbook(input_xlsx, read_only=True, data_only=False)
    try:
        elasticity_col = frames["raw_all"].columns.get_loc("Elasticity") + 1
        formulas = {cell.row: cell.value
                    for row in workbook["raw_all"].iter_rows(min_row=2, min_col=elasticity_col, max_col=elasticity_col)
                    for cell in row if cell.data_type == "f"}
    finally:
        workbook.close()
    records = prepare_records(frames["raw_all"], frames["Context map"], input_hash, supply_basis, formulas)
    tables = build_tables(records.loc[records.Eligible].copy(), frames["Item map"], frames["Region map"])
    ledger = tables["Source_ledger"]
    ledger["Supply_response_basis"] = supply_basis
    tables["Source_records"] = records
    tables["Parse_review"] = records.loc[records.Reviewed | records.Parse_problem.ne("")].copy()
    for sheet in ["Energy_price_response", "Climate_parameter_review", "Transformation_review", "Global_source_reference"]:
        tables[sheet] = records.loc[records.Disposition.eq(sheet)].copy()
    tables["Supply_response_review"] = records.loc[records.DS_Class.eq("Supply") & ~records.Eligible].copy()
    tables["Outlier_review"] = records.loc[records.Outlier_excluded].copy()
    tables["Context map"] = frames["Context map"]
    config = {
        "Schema_version": SCHEMA_VERSION, "Stage": "S0_01", "Input_file": str(input_xlsx),
        "Input_SHA256": input_hash, "Created_UTC": datetime.now(timezone.utc).isoformat(),
        "Supply_response_basis": supply_basis, "Supply_response_variable": SUPPLY_BASES[supply_basis],
        "Supply_driver_role": "commodity_price", "Supply_parameter_unit": PRICE_UNIT,
        "Approved_issues": "E01;E02;E11;E14;E16;E25", "Horizon_policy": "metadata_only_original_direct_average",
        "Climate_policy": "quarantined_pending_model_contract", "Global_policy": "archive_only_no_country_donors",
        "Outlier_policy": OUTLIER_POLICY, "Max_abs_elasticity": MAX_ABS_ELASTICITY,
        "Outlier_rows": int(records.Outlier_excluded.sum()),
        "Outlier_previously_eligible_rows": int((records.Outlier_excluded & records.Eligible_before_outlier).sum()),
        "Item_alias_policy": "Cotton_and_Cutton_match_existing_Cutton_target",
        "Region_group_policy": "missing_keep_group_disables_region_and_peer_fallback",
        "Raw_rows": len(records), "Selected_rows": int(records.Selected.eq(1).sum()),
        "Eligible_rows": int(records.Eligible.sum()), "Processor_SHA256": sha256_file(Path(__file__)),
    }
    tables["Run_config"] = pd.DataFrame(config.items(), columns=["Key", "Value"])
    write_tables(tables, output_xlsx)
    return output_xlsx


def write_tables(tables: dict, path: Path) -> None:
    """Keep review text literal (including original Excel formulas); never execute it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="xlsxwriter", engine_kwargs={"options": {
        "strings_to_formulas": False, "strings_to_urls": False,
    }}) as writer:
        for name, frame in tables.items():
            for column in frame.select_dtypes(include=["object", "string"]):
                if frame[column].map(lambda value: isinstance(value, str) and len(value) > 32767).any():
                    raise ValueError(f"Excel text limit would truncate provenance: {name}.{column}")
            frame.to_excel(writer, sheet_name=name, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_XLSX)
    parser.add_argument("--output", type=Path, default=OUTPUT_XLSX)
    parser.add_argument("--supply-response-basis", choices=sorted(SUPPLY_BASES), default=SUPPLY_RESPONSE_BASIS)
    parser.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=True,
                        help="Overwrite existing output files (default: enabled).")
    args = parser.parse_args()
    print("Done:", process_workbook(args.input, args.output, args.supply_response_basis, args.overwrite))


def build_tables(raw_sel: pd.DataFrame, item_map: pd.DataFrame, region_map: pd.DataFrame) -> dict:

    ledger_rows = []

    def record_source(sheet: str, country: str, commodity: str, cross_item: str,
                      stats: tuple, level: str) -> None:
        ledger_rows.append({
            "Parameter_id": parameter_id(sheet, country, commodity, cross_item),
            "Sheet": sheet, "Country": country, "Commodity": commodity, "Cross_item": cross_item,
            "mean": stats[0], "min": stats[1], "max": stats[2], "n": stats[3],
            "Source_level": level, "Source_rows": ";".join(str(r) for r in stats[4]),
        })
    # Item map column identification and allowlist
    cm_map_col  = find_col(item_map, ["Commodity Map"])
    cm_raw_col  = find_col(item_map, ["Commodity Raw"])
    cm_all_col  = find_col(item_map, ["Commodity All"])
    if not (cm_map_col and cm_raw_col and cm_all_col):
        raise ValueError("Item map is missing Commodity Map/Raw/All columns")

    # Target commodity allowlist supplies column names and target tokens.
    target_all: List[str] = [norm(x) for x in item_map[cm_all_col].dropna().unique().tolist()]
    target_all_lc = set([x.lower() for x in target_all])

    # Build the main Commodity many-to-many mapping.
    commodity_fwd_m2m, commodity_rev_m2m = build_maps_many_to_many(item_map, cm_map_col, cm_raw_col)

    # Prefer dedicated Cross_price_item Map/Raw for cross mappings; otherwise use commodity_rev_m2m.
    cpi_map_col = find_col(item_map, ["Cross_price_item Map", "Cross item Map", "Cross-price item Map", "Cross price item Map"])
    cpi_raw_col = find_col(item_map, ["Cross_price_item Raw", "Cross item Raw", "Cross-price item Raw", "Cross price item Raw"])
    if cpi_map_col and cpi_raw_col:
        cross_fwd_m2m, cross_rev_m2m = build_maps_many_to_many(item_map, cpi_map_col, cpi_raw_col)
    else:
        cross_fwd_m2m, cross_rev_m2m = {}, {}

    # Cotton is the model spelling; Cutton remains the existing dictionary/output key.
    # Admit either spelling on both response and price axes without altering raw files.
    if "cutton" in target_all_lc:
        if "cotton" in target_all_lc:
            raise ValueError("Commodity All contains both Cotton and Cutton; use one elasticity target")
        for forward, reverse in [(commodity_fwd_m2m, commodity_rev_m2m), (cross_fwd_m2m, cross_rev_m2m)]:
            aliases = {"Cotton", "Cutton"} | forward.pop("cotton", set())
            forward.setdefault("cutton", set()).update(aliases)
            for raw_name in aliases:
                reverse.setdefault(lc(raw_name), set()).discard("cotton")
                reverse[lc(raw_name)].add("cutton")

    # Build the Region map fallback chain.
    rl_col   = find_col(region_map, ["Region_label_new"])
    v3_col   = find_col(region_map, ["Region_Elasticity_v3"])
    keep_col = find_col(region_map, ["Region_Elasticity_keep"])
    if not rl_col:
        raise ValueError("Region map is missing Region_label_new column")

    region_map[rl_col]   = region_map[rl_col].map(norm)
    if v3_col:
        region_map[v3_col]   = region_map[v3_col].map(norm)
    if keep_col:
        region_map[keep_col] = region_map[keep_col].map(norm)

    # Missing labels must never become a donor-group key: bool(np.nan) is True.
    def region_label(value) -> Optional[str]:
        return None if pd.isna(value) or value == "" else str(value)

    # Country -> v3 region; country -> keep group.
    country_to_region: Dict[str, str] = {}
    country_to_keep  : Dict[str, Optional[str]] = {}
    for _, r in region_map.iterrows():
        cty = region_label(r.get(rl_col))
        v3  = (region_label(r.get(v3_col)) if v3_col else None) or cty
        kp  = region_label(r.get(keep_col)) if keep_col else None
        if cty is not None:
            country_to_region[cty] = v3
            country_to_keep[cty]   = kp

    # Output countries are defined by Region map.
    target_countries = list(country_to_region)

    # keep group -> unique v3 regions for peer fallback across countries in the same group.
    group_to_regionlist: Dict[str, List[str]] = defaultdict(list)
    for cty, grp in country_to_keep.items():
        reg = country_to_region.get(cty)
        if grp is not None and reg is not None:
            group_to_regionlist[grp].append(reg)
    for grp in list(group_to_regionlist.keys()):
        group_to_regionlist[grp] = sorted(set(group_to_regionlist[grp]))

    # Preaggregate raw values by Element, main_raw, and Region.
    # Each statistic also carries raw Excel row numbers; they never affect weights.
    non_cross_by_key: Dict[Tuple[str, str, str], tuple] = {}
    for (ec, com, reg), grp in raw_sel.groupby(["Element_Class", "Commodity", "Region"]):
        vals = pd.to_numeric(grp["Elasticity"], errors="coerce").dropna()
        if len(vals):
            non_cross_by_key[(ec, lc(com), lc(reg))] = (float(vals.mean()), float(vals.min()), float(vals.max()), int(vals.shape[0]), tuple(grp.loc[vals.index, "Source_row"].astype(int)))

    # Cross: the same statistics and provenance, indexed additionally by cross item.
    cross_by_key: Dict[Tuple[str, str, str], Dict[str, tuple]] = defaultdict(dict)
    if "Cross_price_item" in raw_sel.columns:
        for (ec, com, reg, cp), grp in raw_sel.groupby(["Element_Class", "Commodity", "Region", "Cross_price_item"]):
            vals = pd.to_numeric(grp["Elasticity"], errors="coerce").dropna()
            if len(vals):
                cross_by_key[(ec, lc(com), lc(reg))][lc(cp)] = (float(vals.mean()), float(vals.min()), float(vals.max()), int(vals.shape[0]), tuple(grp.loc[vals.index, "Source_row"].astype(int)))

    # Aggregation and retrieval helpers
    def agg_stats(stats_list: list) -> Optional[tuple]:
        """Aggregate mean/min/max/n using n-weighted means, minimum min, maximum max, and summed n."""
        if not stats_list:
            return None
        m_sum = 0.0; n_sum = 0; mi = np.inf; ma = -np.inf
        source_rows = []
        for (mean_v, min_v, max_v, n_v, rows) in stats_list:
            source_rows.extend(rows)
            m_sum += mean_v * n_v
            n_sum += n_v
            mi = min(mi, min_v)
            ma = max(ma, max_v)
        if n_sum == 0:
            return None
        mean_w = m_sum / n_sum
        if mi == np.inf:    mi = mean_w
        if ma == -np.inf:   ma = mean_w
        return (mean_w, mi, ma, int(n_sum), tuple(source_rows))

    def fetch_non_cross(ec: str, main_raws: Set[str], region: Optional[str] = None,
                        keep_grp: Optional[str] = None, scope: str = "country"):
        """Aggregate non-cross main_raws entries within country/region/peer scope and return statistics."""
        if scope == "country" and region is not None:
            reg_candidates = [lc(region)]
        elif scope == "region" and keep_grp is not None:
            reg_candidates = [lc(keep_grp)]
        elif scope == "peer" and keep_grp is not None:
            reg_candidates = [lc(r) for r in group_to_regionlist.get(keep_grp, [])]
        else:
            reg_candidates = []
        stats = []
        for reg_lc in reg_candidates:
            for raw_name in main_raws:
                st = non_cross_by_key.get((ec, lc(raw_name), reg_lc))
                if st:
                    stats.append(st)
        return agg_stats(stats)

    def fetch_cross_dict(ec: str, main_raws: Set[str], region: Optional[str] = None,
                         keep_grp: Optional[str] = None, scope: str = "country"):
        """Collect main_raw/cross_raw pairs within country/region/peer scope and aggregate by cross_raw."""
        if scope == "country" and region is not None:
            reg_candidates = [lc(region)]
        elif scope == "region" and keep_grp is not None:
            reg_candidates = [lc(keep_grp)]
        elif scope == "peer" and keep_grp is not None:
            reg_candidates = [lc(r) for r in group_to_regionlist.get(keep_grp, [])]
        else:
            reg_candidates = []
        bucket: Dict[str, List[tuple]] = defaultdict(list)
        for reg_lc in reg_candidates:
            for raw_name in main_raws:
                dd = cross_by_key.get((ec, lc(raw_name), reg_lc), {})
                for cp_raw_lc, st in dd.items():
                    bucket[cp_raw_lc].append(st)
        # Return statistics and source rows already combined over main_raw.
        out: Dict[str, tuple] = {}
        for cp_raw_lc, lst in bucket.items():
            st = agg_stats(lst)
            if st:
                out[cp_raw_lc] = st
        return out

    # Output containers: cross matrices and non-cross tables
    # Collect wide rows for mean/min/max/n cross matrices before writing the workbook.
    cross_rows_by_stat: Dict[Tuple[str, str], List[Dict[str, object]]] = {
        ("Demand-Cross-Price", "mean"): [],
        ("Demand-Cross-Price", "min"):  [],
        ("Demand-Cross-Price", "max"):  [],
        ("Demand-Cross-Price", "n"):    [],
        ("Supply-Cross-Price", "mean"): [],
        ("Supply-Cross-Price", "min"):  [],
        ("Supply-Cross-Price", "max"):  [],
        ("Supply-Cross-Price", "n"):    [],
    }
    # One non-cross table per each of four Elements
    non_cross_rows: Dict[str, List[Dict[str, object]]] = {
        "Demand-Income": [],
        "Demand-Own-Price": [],
        "Supply-Own-Price": [],
        "Supply-Temperature": [],
    }

    # Main loop over Element, Country, and Commodity Map token
    for ec in ["Demand-Cross-Price", "Demand-Income", "Demand-Own-Price",
               "Supply-Cross-Price", "Supply-Own-Price", "Supply-Temperature"]:
        for country in target_countries:
            reg_name = country_to_region.get(country)     # Country's v3 region
            keep_grp = country_to_keep.get(country)       # Country's keep group for regional aggregation
            for tgt in target_all:
                # One target token may map to multiple raw values.
                main_raws = commodity_fwd_m2m.get(tgt.lower(), set())

                if ec in ["Demand-Cross-Price", "Supply-Cross-Price"]:
                    # Cross-price: retrieve cross_raw statistics, then map to target Cross tokens.
                    source_level = "country"
                    dd = fetch_cross_dict(ec, main_raws, region=reg_name, scope="country")
                    if not dd and keep_grp is not None:
                        source_level = "region"
                        dd = fetch_cross_dict(ec, main_raws, keep_grp=keep_grp, scope="region")
                    if not dd and keep_grp is not None:
                        source_level = "peer"
                        dd = fetch_cross_dict(ec, main_raws, keep_grp=keep_grp, scope="peer")

                    # present stores aggregates by target Cross token; initialize empty, then fill allowlisted gaps with zero.
                    present = defaultdict(lambda: {"m": 0.0, "mi": np.inf, "ma": -np.inf, "n": 0, "rows": []})
                    if dd:
                        for cp_raw_lc, st in dd.items():
                            # Map cross_raw_lc to target tokens, preferring dedicated Cross mappings over commodity_rev.
                            if cross_rev_m2m and (cp_raw_lc in cross_rev_m2m):
                                targets_lc = list(cross_rev_m2m[cp_raw_lc])
                            else:
                                targets_lc = list(commodity_rev_m2m.get(cp_raw_lc, []))
                            # Retain allowlisted Cross targets only.
                            targets_lc = [t for t in targets_lc if t in target_all_lc]
                            if not targets_lc:
                                continue
                            mean_i, min_i, max_i, n_i, source_rows = st
                            # Combine multiple cross_raw sources per target into present using n weights.
                            for cp_tgt_lc in targets_lc:
                                present[cp_tgt_lc]["rows"].extend(source_rows)
                                present[cp_tgt_lc]["m"]  += mean_i * n_i
                                present[cp_tgt_lc]["n"]  += n_i
                                present[cp_tgt_lc]["mi"]  = min(present[cp_tgt_lc]["mi"], min_i)
                                present[cp_tgt_lc]["ma"]  = max(present[cp_tgt_lc]["ma"], max_i)

                    # Build rows for four matrices: initialize all Commodity All columns to zero, then overwrite from present.
                    base_mean = {"Country": country, "Commodity": tgt}
                    base_min  = {"Country": country, "Commodity": tgt}
                    base_max  = {"Country": country, "Commodity": tgt}
                    base_n    = {"Country": country, "Commodity": tgt}
                    for cp_name in target_all:
                        key_lc = cp_name.lower()
                        d = present.get(key_lc, None)
                        if d and d["n"] > 0:
                            mean_w = d["m"] / d["n"]
                            base_mean[cp_name] = mean_w
                            base_min[cp_name]  = d["mi"] if d["mi"] != np.inf else mean_w
                            base_max[cp_name]  = d["ma"] if d["ma"] != -np.inf else mean_w
                            base_n[cp_name]    = int(d["n"])
                            record_source(f"{ec.split('-')[0]}_Cross_mean", country, tgt, cp_name,
                                          (mean_w, base_min[cp_name], base_max[cp_name], d["n"], d["rows"]), source_level)
                        else:
                            base_mean[cp_name] = 0.0
                            base_min[cp_name]  = 0.0
                            base_max[cp_name]  = 0.0
                            base_n[cp_name]    = 0
                    cross_rows_by_stat[(ec, "mean")].append(base_mean)
                    cross_rows_by_stat[(ec, "min")].append(base_min)
                    cross_rows_by_stat[(ec, "max")].append(base_max)
                    cross_rows_by_stat[(ec, "n")].append(base_n)

                else:
                    # Non-cross: aggregate main_raws using the three fallback levels.
                    source_level = "country"
                    st = fetch_non_cross(ec, main_raws, region=reg_name, scope="country")
                    if not st and keep_grp is not None:
                        source_level = "region"
                        st = fetch_non_cross(ec, main_raws, keep_grp=keep_grp, scope="region")
                    if not st and keep_grp is not None:
                        source_level = "peer"
                        st = fetch_non_cross(ec, main_raws, keep_grp=keep_grp, scope="peer")
                    if not st:
                        # If nothing is found, retain the row with NaN/zero placeholders.
                        non_cross_rows[ec].append({
                            "Country": country, "Commodity": tgt,
                            "Elasticity_mean": np.nan, "Elasticity_min": np.nan, "Elasticity_max": np.nan,
                            "n": 0, "source_level": "missing"
                        })
                    else:
                        non_cross_rows[ec].append({
                            "Country": country, "Commodity": tgt,
                            "Elasticity_mean": st[0], "Elasticity_min": st[1], "Elasticity_max": st[2],
                            "n": st[3], "source_level": source_level
                        })
                        record_source(ec, country, tgt, "", st, source_level)

    tables = {}
    for (ec, stat), rows in cross_rows_by_stat.items():
        name = f"{ec.split('-')[0]}_Cross_{stat}"
        tables[name] = pd.DataFrame(rows, columns=["Country", "Commodity"] + target_all)
    for ec, rows in non_cross_rows.items():
        tables[ec] = pd.DataFrame(rows, columns=["Country", "Commodity", "Elasticity_mean", "Elasticity_min", "Elasticity_max", "n", "source_level"])
    tables["commodity_forward_m2m"] = pd.DataFrame(
        [[token, ";".join(sorted(raws))] for token, raws in commodity_fwd_m2m.items()], columns=["Map_token(lc)", "Raw_list"])
    tables["commodity_reverse_m2m"] = pd.DataFrame(
        [[raw, ";".join(sorted(tokens))] for raw, tokens in commodity_rev_m2m.items()], columns=["Raw(lc)", "Map_tokens(lc)"])
    tables["Source_ledger"] = pd.DataFrame(ledger_rows, columns=[
        "Parameter_id", "Sheet", "Country", "Commodity", "Cross_item", "mean", "min", "max", "n", "Source_level", "Source_rows"])
    return tables


if __name__ == "__main__":
    main()
