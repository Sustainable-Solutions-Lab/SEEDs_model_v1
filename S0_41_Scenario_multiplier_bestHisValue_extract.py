from __future__ import annotations
from config_paths import get_data_path

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config_paths import get_input_base, get_src_base
from S2_0_load_data import DataPaths

BASE_YEAR = 2020
HIST_START = 2000
HIST_END = 2025
IQR_MULT = 2.5
FILTER_EXTREME_VALUES = False  # False to disable IQR-based outlier filtering


def _norm_m49(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    if s.startswith("'"):
        s = s[1:]
    s = s.strip()
    if not s:
        return ""
    if s.count(".") == 1:
        left, right = s.split(".", 1)
        if left.isdigit() and right.strip("0") == "":
            s = left
    if s.isdigit():
        return f"'{s.zfill(3)}"
    return f"'{s}"


def _safe_str(val: object) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return str(val).strip()


def _extract_year(col: str) -> Optional[int]:
    m = re.search(r"Y(\d{4})$", str(col))
    if not m:
        return None
    return int(m.group(1))


def _load_emis_item(dict_path: Path) -> pd.DataFrame:
    df = pd.read_excel(dict_path, sheet_name="Emis_item")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _build_item_maps(emis_df: pd.DataFrame) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str]]:
    map_exact: Dict[str, str] = {}
    map_lower: Dict[str, str] = {}
    feed_map: Dict[str, str] = {}

    cols = [
        "Item_Emis",
        "Item_Production_Map",
        "Item_Fertilizer_Map",
        "Item_Stock_Map",
        "Item_Yield_Map",
        "Item_Demand_Map",
        "Item_Slaughtered_Map",
    ]
    for _, row in emis_df.iterrows():
        item_emis = _safe_str(row.get("Item_Emis"))
        if not item_emis:
            continue
        for col in cols:
            raw = _safe_str(row.get(col))
            if not raw or raw.lower() in {"nan", "none", "no"}:
                continue
            map_exact.setdefault(raw, item_emis)
            map_lower.setdefault(raw.lower(), item_emis)
        feed_raw = _safe_str(row.get("Item_Feed_Map"))
        if feed_raw and feed_raw.lower() not in {"nan", "none", "no"}:
            feed_map.setdefault(feed_raw.lower(), item_emis)
    return map_exact, map_lower, feed_map


def _build_process_item_ghg_map(emis_df: pd.DataFrame) -> Dict[Tuple[str, str], List[str]]:
    if emis_df.empty or not {"Process", "Item_Emis", "GHG"}.issubset(set(emis_df.columns)):
        return {}
    tmp = emis_df[["Process", "Item_Emis", "GHG"]].copy()
    tmp["Process"] = tmp["Process"].apply(_safe_str)
    tmp["Item_Emis"] = tmp["Item_Emis"].apply(_safe_str)
    tmp["GHG"] = tmp["GHG"].apply(_safe_str)
    tmp = tmp[(tmp["Process"] != "") & (tmp["Item_Emis"] != "") & (tmp["GHG"] != "")]
    out: Dict[Tuple[str, str], List[str]] = {}
    for (proc, item), g in tmp.groupby(["Process", "Item_Emis"]):
        ghgs = sorted({_safe_str(x) for x in g["GHG"].tolist() if _safe_str(x)})
        if ghgs:
            out[(proc, item)] = ghgs
    return out


def _infer_ghg_from_text(text: object) -> Optional[str]:
    s = _safe_str(text).upper()
    if not s:
        return None
    if "CH4" in s:
        return "CH4"
    if "N2O" in s:
        return "N2O"
    if "CO2" in s:
        return "CO2"
    return None


def _resolve_ghg_list(process: str,
                      item_emis: str,
                      param_name: object,
                      units: object,
                      ghg_map: Dict[Tuple[str, str], List[str]]) -> List[str]:
    ghg = _infer_ghg_from_text(param_name) or _infer_ghg_from_text(units)
    if ghg:
        return [ghg]
    units_str = _safe_str(units).lower().replace(" ", "")
    if units_str:
        n_like = "kg/kgn" in units_str or units_str.endswith("/kgn") or ("kg/kg" in units_str and "n" in units_str)
        if n_like:
            return ["N2O"]
    key = (_safe_str(process), _safe_str(item_emis))
    ghgs = ghg_map.get(key, [])
    if len(ghgs) == 1:
        return ghgs
    if len(ghgs) > 1:
        return ghgs
    return ["Unknown"]


def _build_yield_unit_map(dict_path: Path, valid_items: set) -> Dict[str, str]:
    emis_df = _load_emis_item(dict_path)
    req = {"Item_Emis", "Item_Yield_Map", "Item_Yield_Unit"}
    if not req.issubset(set(emis_df.columns)):
        return {}
    df = emis_df[list(req)].dropna(subset=["Item_Yield_Map", "Item_Yield_Unit"]).copy()
    df["Item_Emis"] = df["Item_Emis"].astype(str).str.strip()
    if valid_items:
        df = df[df["Item_Emis"].isin(valid_items)]

    def _norm_unit(val: object) -> str:
        u = _safe_str(val).lower()
        if not u:
            return ""
        if "kg" in u and "ha" in u:
            return "t/ha"
        if "kg" in u and ("an" in u or "animal" in u):
            return "t/An"
        if "t" in u and "ha" in u:
            return "t/ha"
        if "t" in u and ("an" in u or "animal" in u):
            return "t/An"
        return _safe_str(val)

    df["unit_norm"] = df["Item_Yield_Unit"].apply(_norm_unit)
    unit_map: Dict[str, str] = {}
    for item, g in df.groupby("Item_Emis"):
        units = sorted({u for u in g["unit_norm"].tolist() if u})
        if not units:
            continue
        unit_map[item] = units[0] if len(units) == 1 else "|".join(units)
    return unit_map


def _map_item(
    raw: object,
    valid_items: set,
    map_exact: Dict[str, str],
    map_lower: Dict[str, str],
) -> Optional[str]:
    s = _safe_str(raw)
    if not s:
        return None
    if s in valid_items:
        return s
    if s in map_exact:
        return map_exact[s]
    s_lower = s.lower()
    if s_lower in map_lower:
        return map_lower[s_lower]
    return None


def _map_item_multi_base(raw: object, valid_items: set, map_exact: Dict[str, str], map_lower: Dict[str, str]) -> List[str]:
    s = _safe_str(raw)
    if not s:
        return []
    mapped = _map_item(s, valid_items, map_exact, map_lower)
    if mapped:
        return [mapped]
    # FAOSTAT's parent stock "Camels" corresponds to the two "Camel, ..." model items.
    base = "camel" if s.lower() == "camels" else s.lower()
    candidates = [item for item in valid_items if item.lower().startswith(base + ",")]
    return candidates


def _compute_stats(df, groups, geography, *, best_percentile=None, positive=False, fraction=False):
    """Pooled country-year statistics. Linear percentiles use rank (n-1) * p, as in Excel PERCENTILE.INC."""
    data = df.merge(geography, on="M49_Country_Code", how="inner", validate="many_to_one")
    data["value"] = pd.to_numeric(data["value"].replace(r"^\s*$", np.nan, regex=True), errors="raise")
    valid = np.isfinite(data["value"]) & data.year.between(HIST_START, HIST_END)
    valid &= data.value.gt(0) if positive else data.value.ge(0)
    if fraction:
        valid &= data.value.le(1)
    data = data.loc[valid].sort_values(["M49_Country_Code", "year"], kind="stable")
    country_keys = [*groups, "M49_Country_Code"]
    account_keys = [*country_keys, "year"]
    # Repeated source records may describe different routes. Only identical values
    # can stand for a single model parameter in the corresponding country-year.
    data = data.drop_duplicates(account_keys + ["value"])
    if data.duplicated(account_keys).any():
        example = data.loc[data.duplicated(account_keys, keep=False), account_keys + ["value"]].head()
        raise ValueError(f"Conflicting historical observations within one parameter: {example.to_dict('records')}")
    base = data.loc[data.year.eq(BASE_YEAR), country_keys + ["value"]].rename(columns={"value": "base_value_2020"})
    data = data.merge(base, on=country_keys, how="left", validate="many_to_one")
    data["mult"] = data.value.div(data.base_value_2020.where(data.base_value_2020.gt(0)))
    results = []
    for level, ids in (("global", "global"), ("regional", data.Region_agg2), ("country", data.M49_Country_Code)):
        work = data.assign(region=level, region_id=ids)
        keys = ["region", "region_id", *groups]
        by = work.groupby(keys, sort=True)
        if FILTER_EXTREME_VALUES:
            keep = pd.Series(True, index=work.index)
            for col in ("value", "mult"):
                lo = by[col].transform("quantile", q=0.25)
                hi = by[col].transform("quantile", q=0.75)
                width = hi - lo
                keep &= (width.isna() | width.eq(0) | work[col].isna() |
                         work[col].between(lo - IQR_MULT * width, hi + IQR_MULT * width))
            work = work.loc[keep]
            by = work.groupby(keys, sort=True)
        result = by.agg(n_obs=("value", "size"), n_countries=("M49_Country_Code", "nunique"),
                        first_year=("year", "min"), last_year=("year", "max"),
                        min_value=("value", "min"), max_value=("value", "max"), mean_value=("value", "mean"),
                        n_mult=("mult", "count"), min_mult=("mult", "min"), max_mult=("mult", "max"),
                        mean_mult=("mult", "mean"))
        for pct in (5, 95):
            quantiles = by[["value", "mult"]].quantile(pct / 100, interpolation="linear")
            result[[f"p{pct:02d}_value", f"p{pct:02d}_mult"]] = quantiles
        if best_percentile is not None:
            # A percentile between two distinct values cannot be attributed to a single country-year.
            ranked = work.sort_values(["value", "M49_Country_Code", "year"], kind="stable")
            ordered = ranked.groupby(keys, sort=False)
            pos = ordered.cumcount()
            rank = (ordered.value.transform("size") - 1) * best_percentile
            for side, index in (("lower", rank // 100), ("upper", (rank + 99) // 100)):
                witness = ranked.loc[pos.eq(index)].set_index(keys)
                result[f"best_{side}_value"] = witness.value
                result[f"best_{side}_country"] = witness.M49_Country_Code
                result[f"best_{side}_year"] = witness.year
            exact = result.best_lower_value.eq(result.best_upper_value)
            result["best_country"] = result.best_lower_country.where(exact)
            result["best_year"] = result.best_lower_year.where(exact)
        for kind, column in (("value", "value"), ("mult", "mult")):
            observed = work.loc[work[column].notna()]
            for bound, index in (("min", observed.groupby(keys)[column].idxmin()),
                                 ("max", observed.groupby(keys)[column].idxmax())):
                witness = observed.loc[index].set_index(keys)
                prefix = bound + ("_value" if kind == "value" else "")
                result[prefix + "_country"] = witness.M49_Country_Code
                result[prefix + "_year"] = witness.year
        if level == "country":
            result["base_value_2020"] = by.base_value_2020.first()
        results.append(result.reset_index())
    return pd.concat(results, ignore_index=True)


def _load_yield_data(paths: DataPaths, dict_path: Path, valid_items: set) -> pd.DataFrame:
    emis_df = _load_emis_item(dict_path)
    from broiler_annual_flows import RAW_FILE

    columns = ["Item_Emis", "Item_Yield_Map", "Item_Yield_Element", "Item_Yield_Unit"]
    mapping = emis_df[columns].dropna().drop_duplicates()
    mapping = mapping.loc[mapping.Item_Emis.isin(valid_items)] if valid_items else mapping
    mapping["item_key"] = mapping.Item_Yield_Map.str.strip().str.lower()
    years = [f"Y{y}" for y in range(HIST_START, HIST_END + 1)]
    source = Path(paths.production_faostat_csv).parent / RAW_FILE
    crops = mapping.Item_Yield_Unit.eq("kg/ha") & mapping.Item_Yield_Element.eq("Yield")
    animals = mapping.Item_Yield_Unit.eq("kg/An") & mapping.Item_Yield_Element.isin(["Yield", "Yield/Carcass Weight"])
    if not (crops | animals).all():
        raise ValueError(f"Unknown physical yield units or definition: {mapping.loc[~(crops | animals)].to_dict('records')}")
    records = []
    if crops.any():
        records.append(_crop_yield_observations(source, mapping.loc[crops], years))
    if animals.any():
        records.append(_animal_yield_observations(source, mapping.loc[animals], years))
    fields = ["M49_Country_Code", "year", "Item_Emis", "value"]
    if not records:
        return pd.DataFrame(columns=fields)
    observations = pd.concat([r[fields] for r in records], ignore_index=True)
    return observations.loc[observations.value.notna()]


def _animal_yield_observations(source, mapping, years):
    """Tonnes per slaughtered animal, milk animal or laying hen from original FAOSTAT accounts."""
    country = "Area Code (M49)"
    fields = [country, "Item", "Element", "Unit", *years]
    original = pd.read_csv(source, encoding="latin1", usecols=lambda c: c in fields)
    years = [y for y in years if y in original]
    source_items = mapping[["item_key", "Item_Emis", "Item_Yield_Element"]].copy()
    layers = source_items.Item_Emis.eq("Chickens, layers")
    # Resident egg production and physical laying inventory both use hen eggs (QCL item 1062).
    source_items.loc[layers, ["item_key", "Item_Yield_Element"]] = ["hen eggs in shell, fresh", "Yield"]
    source_items["flow_element"] = np.where(layers, "Laying", np.where(
        source_items.Item_Yield_Element.eq("Yield"), "Milk Animals", "Producing Animals/Slaughtered"))
    original["item_key"] = original.Item.str.strip().str.lower()
    data = original.merge(source_items, on="item_key", how="inner", validate="many_to_one")
    data["metric"] = np.select([data.Element.eq(data.Item_Yield_Element), data.Element.eq(data.flow_element),
                                data.Element.eq("Production")], ["reported", "heads", "output"], default="")
    # FAOSTAT publishes simultaneous egg numbers and mass. The model uses tonnes of eggs.
    count_units = data.Item_Emis.eq("Chickens, layers") & (
        (data.metric.eq("reported") & data.Unit.eq("No/An"))
        | (data.metric.eq("output") & data.Unit.eq("1000 No")))
    data = data.loc[data.metric.ne("") & ~count_units].copy()
    units = {"reported": {"100 g/An": .0001, "0.1 g/An": 1e-7, "100 mg/An": 1e-7, "kg/An": .001},
             "heads": {"An": 1., "1000 An": 1000.}, "output": {"t": 1.}}
    data["factor"] = [units[metric].get(unit, np.nan) for metric, unit in zip(data.metric, data.Unit)]
    if data.factor.isna().any():
        raise ValueError(f"Unexpected original animal yield or flow unit: {data.loc[data.factor.isna(), ['Item','Element','Unit']].drop_duplicates().to_dict('records')}")
    if data.duplicated([country, "Item_Emis", "metric"]).any():
        raise ValueError(f"Duplicate original animal indicator in {source}")
    data[years] = data[years].multiply(data.factor, axis=0)
    if data[years].lt(0).any().any():
        raise ValueError(f"Negative FAOSTAT animal flow or yield in {source}")
    panel = data.melt(id_vars=[country, "Item_Emis", "metric"], value_vars=years, var_name="year",
                      value_name="physical").pivot(index=[country, "Item_Emis", "year"], columns="metric",
                      values="physical").reindex(columns=["reported", "heads", "output"]).reset_index()
    derived = panel.output.div(panel.heads.where(panel.heads.gt(0)))
    panel["value"] = panel.reported.where(panel.reported.gt(0)).combine_first(derived)
    panel["observation"] = np.select([panel.reported.gt(0), derived.eq(0), derived.gt(0)],
        ["reported_yield", "confirmed_zero_output", "derived_from_output_and_producing_animals"], default="missing")
    panel["M49_Country_Code"] = panel[country].map(_norm_m49)
    panel["year"] = panel.year.str[1:].astype(int)
    return panel[["M49_Country_Code", "year", "Item_Emis", "value", "observation"]]


def _crop_yield_observations(source: Path, crops: pd.DataFrame, years: list[str]) -> pd.DataFrame:
    """Use the original FAOSTAT yield or recover it from this country's output and harvested area."""
    country = "Area Code (M49)"
    key = [country, "Item", "year"]
    fields = [country, "Item", "Element", "Unit", *years]
    raw = pd.read_csv(source, encoding="latin-1", usecols=lambda c: c in fields)
    years = [y for y in years if y in raw]
    raw["item_key"] = raw.Item.str.strip().str.lower()
    raw = raw.loc[raw.item_key.isin(crops.item_key) & raw.Element.isin(["Yield", "Area harvested", "Production"])]
    expected = {"Yield": "kg/ha", "Area harvested": "ha", "Production": "t"}
    if not raw.Unit.eq(raw.Element.map(expected)).all():
        raise ValueError(f"Unexpected unit in original crop accounts from {source}")
    data = (raw.melt(id_vars=[country, "Item", "Element"], value_vars=years, var_name="year")
            .pivot(index=key, columns="Element", values="value")
            .reindex(columns=list(expected)).reset_index())
    area = data["Area harvested"]
    production = data.Production
    reported = data.Yield
    if (data[list(expected)] < 0).any().any():
        raise ValueError(f"Negative quantity in original crop accounts from {source}")
    # Positive reported yields can accompany fractional harvested areas rounded to zero in the source.
    measured = reported.gt(0)
    derived = ~measured & area.gt(0) & production.notna()
    data["value"] = reported.where(measured).div(1000).where(~derived, production.div(area.where(derived)))
    data["observation"] = np.select(
        [measured, derived & production.eq(0), derived],
        ["reported_yield", "confirmed_zero_output", "derived_from_production_and_area"], default="missing")
    data["M49_Country_Code"] = data[country].map(_norm_m49)
    data["year"] = data.year.str[1:].astype(int)
    data["item_key"] = data.Item.str.strip().str.lower()
    return data.merge(crops, on="item_key", how="inner", validate="many_to_one")


def _load_fertilizer_data(paths: DataPaths, valid_items: set, map_exact: Dict[str, str], map_lower: Dict[str, str]) -> pd.DataFrame:
    df = pd.read_excel(paths.fertilizer_efficiency_xlsx, sheet_name="data")
    df.columns = [str(c).strip() for c in df.columns]
    year_cols = [c for c in df.columns if _extract_year(c) is not None and str(c).startswith("N_FertEffi_")]
    if not year_cols:
        return pd.DataFrame()
    records = []
    for col in year_cols:
        year = _extract_year(col)
        if year is None or year < HIST_START or year > HIST_END:
            continue
        area = pd.to_numeric(df[f"Area_Y{year}"], errors="raise")
        nitrogen = pd.to_numeric(df[f"N_contentModi_Y{year}"], errors="raise")
        # The source stores a zero rate even for country/crop rows with no harvested area.
        tmp = df.loc[area.gt(0) & nitrogen.notna(), ["M49_Country_Code", "Item", col]].rename(columns={col: "value"})
        tmp["year"] = year
        records.append(tmp)
    if not records:
        return pd.DataFrame()
    out = pd.concat(records, ignore_index=True)
    out["M49_Country_Code"] = out["M49_Country_Code"].apply(_norm_m49)
    out["Item_Emis"] = out["Item"].apply(lambda x: _map_item(x, valid_items, map_exact, map_lower))
    out = out.dropna(subset=["Item_Emis"])
    return out[["M49_Country_Code", "year", "Item_Emis", "value"]]


def _load_process_parameters(dict_path, valid_items, map_exact, map_lower, ghg_map):
    factors, activities = [], []
    activity_names = {"Crop residues": "Residue N content",
                      "Burning crop residues": "Biomass burning DM content",
                      "Drained organic soils": "Area correlation"}
    for filename, sheet in (("GCE_parameters.xlsx", "GCE_parameters"),
                            ("GLE_parameters.xlsx", "GLE_para"), ("Soil_parameters.xlsx", "Soil_parameter")):
        frame = pd.read_excel(dict_path.parent / filename, sheet_name=sheet)
        frame = frame.loc[frame.Select.eq(1)].copy()
        frame["Item_Emis"] = frame.Item.map(lambda x: _map_item(x, valid_items, map_exact, map_lower))
        frame["M49_Country_Code"] = frame.M49_Country_Code.map(_norm_m49)
        frame = frame.dropna(subset=["Item_Emis"])
        years = [c for c in frame if _extract_year(c) in range(HIST_START, HIST_END + 1)
                 and str(c).startswith("Y")]
        is_factor = frame.paramName.str.contains(r"emission factor|^EF(?:\b|_)", case=False, na=False)
        for is_ef, subset in ((True, frame.loc[is_factor].copy()),
                              (False, frame.loc[frame.paramName.eq(frame.Process.map(activity_names))].copy())):
            if subset.empty:
                continue
            fields = ["M49_Country_Code", "Item_Emis", "Process", "paramName", "units"]
            if is_ef:
                def gases(row):
                    tag = _safe_str(row.paramMMS).upper()
                    return [tag] if tag in {"CH4", "N2O", "CO2"} else _resolve_ghg_list(
                        row.Process, row.Item_Emis, row.paramName, row.units, ghg_map)
                subset["GHG"] = [gases(row) for row in subset.itertuples()]
                subset = subset.explode("GHG")
                fields.append("GHG")
            values = subset.melt(id_vars=fields, value_vars=years, var_name="year",
                                 value_name="value").dropna(subset=["value"])
            values["year"] = values.year.str[1:].astype(int)
            (factors if is_ef else activities).append(values)
    panel_path = Path(get_data_path('fish_panel'))
    panel = pd.read_excel(panel_path, sheet_name="country_year_panel").rename(columns={"Year": "year"})
    panel["M49_Country_Code"] = panel.M49_Country_Code.map(_norm_m49)
    panel["Item_Emis"] = "Fish, Seafood"
    panel["Process"] = "Fish farming"
    for gas, col, unit in (("CH4", "EF_aqua_CH4_kg_per_ha_yr_median", "kg CH4/ha/year"),
                           ("N2O", "EF_aqua_N2O_kg_per_kg_median", "kg N2O/kg")):
        fish = panel[["M49_Country_Code", "year", "Item_Emis", "Process", col]].rename(columns={col: "value"})
        factors.append(fish.assign(GHG=gas, paramName=col, units=unit))
    return pd.concat(factors, ignore_index=True), pd.concat(activities, ignore_index=True)


def _load_dm_conversion_data(paths: DataPaths,
                             valid_items: set,
                             feed_map: Dict[str, str],
                             *,
                             scheme: str) -> pd.DataFrame:
    path = Path(paths.feed_need_xlsx)
    if not path.exists():
        path = path.parent / "old_version_202609" / path.name
    xls = pd.ExcelFile(path)
    scheme_norm = str(scheme or "").strip().lower()
    if scheme_norm == "ipcc":
        sheet = "total_kgDM_per_head_IPCC"
    else:
        sheet = "total_kgDM_per_head_GLEAM"
    df = pd.read_excel(xls, sheet_name=sheet)
    xls.close()
    df.columns = [str(c).strip() for c in df.columns]
    records = []
    if "year" in df.columns and "total_kgDM_per_head" in df.columns:
        tmp = df.rename(columns={"total_kgDM_per_head": "value", "Species": "species"})
        tmp["year"] = pd.to_numeric(tmp["year"], errors="coerce").astype("Int64")
        tmp = tmp.dropna(subset=["year"])
        tmp = tmp[(tmp["year"] >= HIST_START) & (tmp["year"] <= HIST_END)]
        tmp["M49_Country_Code"] = tmp["M49_Country_Code"].apply(_norm_m49)
        tmp["Item_Emis"] = tmp["species"].apply(lambda x: feed_map.get(_safe_str(x).lower(), None))
        tmp = tmp.dropna(subset=["Item_Emis"])
        return tmp[["M49_Country_Code", "year", "Item_Emis", "value"]]

    year_cols = [c for c in df.columns if _extract_year(c) is not None and str(c).startswith("Y")]
    for col in year_cols:
        year = _extract_year(col)
        if year is None or year < HIST_START or year > HIST_END:
            continue
        tmp = df[["M49_Country_Code", "Species", col]].copy()
        tmp = tmp.rename(columns={"Species": "species", col: "value"})
        tmp["year"] = year
        records.append(tmp)
    if not records:
        return pd.DataFrame()
    out = pd.concat(records, ignore_index=True)
    out["M49_Country_Code"] = out["M49_Country_Code"].apply(_norm_m49)
    out["Item_Emis"] = out["species"].apply(lambda x: feed_map.get(_safe_str(x).lower(), None))
    out = out.dropna(subset=["Item_Emis"])
    out = out[out["Item_Emis"].isin(valid_items)]
    return out[["M49_Country_Code", "year", "Item_Emis", "value"]]


def _load_manure_ratio_data(paths: DataPaths, valid_items: set,
                            map_exact: Dict[str, str], map_lower: Dict[str, str]) -> pd.DataFrame:
    df = pd.read_csv(paths.manure_stock_with_ratio_csv)
    df.columns = [str(c).strip() for c in df.columns]
    if "Element" not in df.columns:
        return pd.DataFrame()
    df["Element"] = df.Element.str.strip()
    year_cols = [c for c in df.columns if str(c).startswith("Y") and _extract_year(c) in range(HIST_START, HIST_END + 1)]
    by_source = df.set_index(["Element", "M49_Country_Code", "Item"])[year_cols]
    reported = by_source.loc["Manure management (manure treated, N content)"].ge(0)
    excreted = by_source.loc["Amount excreted in manure (N content)"]
    # The prefilled ratio also contains regional estimates for missing species and years.
    ratios = by_source.loc["Manure management ratio"].where(reported & excreted.gt(0))
    # The prepared FAOSTAT shares use independently rounded N amounts. Apply
    # the same endpoint tolerance as the production loader to observed shares.
    ratios = ratios.mask(ratios.gt(1.) & ratios.le(1. + 1e-8), 1.)
    out = ratios.reset_index().melt(id_vars=["M49_Country_Code", "Item"], var_name="year", value_name="value")
    out["year"] = out.year.str[1:].astype(int)
    out["M49_Country_Code"] = out["M49_Country_Code"].apply(_norm_m49)
    item_map = {item: _map_item_multi_base(item, valid_items, map_exact, map_lower)
                for item in out.Item.dropna().unique()}
    out = out.assign(Item_Emis=out.Item.map(item_map)).explode("Item_Emis").dropna(subset=["Item_Emis", "value"])
    keys = ["M49_Country_Code", "year", "Item_Emis"]
    # FAOSTAT reports both parent stock and its dairy/non-dairy components.
    # A specific account takes precedence; use the parent only where that account is missing.
    out["specific"] = out.Item.str.strip().str.lower().eq(out.Item_Emis.str.lower())
    specific = out.groupby(keys).specific.transform("max")
    return out.loc[out.specific.eq(specific), keys + ["value"]]


def _load_aquaculture_share_data(dict_path: Path, valid_items: set) -> pd.DataFrame:
    panel_path = Path(get_data_path('fish_panel'))
    if not panel_path.exists():
        return pd.DataFrame()
    panel = pd.read_excel(panel_path, sheet_name="country_year_panel")
    panel.columns = [str(c).strip() for c in panel.columns]
    if "year" in panel.columns and "Year" not in panel.columns:
        panel = panel.rename(columns={"year": "Year"})
    req = {"M49_Country_Code", "ISO3", "Year", "Aquaculture_share"}
    if not req.issubset(set(panel.columns)):
        return pd.DataFrame()
    from S0_33_build_fish_seafood_country_panel import OWID_SLUG_AQUA, OWID_SLUG_CAPTURE, _read_owid_local_csv
    raw_dir = panel_path.parent / "raw_unused_retired"
    production = {}
    for slug in (OWID_SLUG_AQUA, OWID_SLUG_CAPTURE):
        rows = _read_owid_local_csv(slug, str(raw_dir)).dropna(subset=["Code", "Value"])
        production[slug] = pd.to_numeric(rows.set_index(["Code", "Year"]).Value, errors="raise")
    # Both production streams must be reported to identify a share. A reported zero is valid.
    amounts = pd.DataFrame(production)
    observed = amounts.ge(0).all(axis=1) & amounts.sum(axis=1, min_count=2).gt(0)
    panel = panel.loc[pd.MultiIndex.from_frame(panel[["ISO3", "Year"]]).isin(amounts.index[observed])].copy()
    panel["M49_Country_Code"] = panel["M49_Country_Code"].apply(_norm_m49)
    panel["year"] = pd.to_numeric(panel["Year"], errors="coerce").astype("Int64")
    panel["value"] = pd.to_numeric(panel["Aquaculture_share"], errors="coerce")
    panel = panel.dropna(subset=["M49_Country_Code", "year", "value"])
    panel = panel[(panel["year"] >= HIST_START) & (panel["year"] <= HIST_END)]

    emis_df = _load_emis_item(dict_path)
    fish_items = emis_df[emis_df["Process"].astype(str).str.strip() == "Fish farming"]["Item_Emis"].dropna().unique()
    fish_items = [i for i in fish_items if _safe_str(i)]
    if not fish_items:
        fish_items = ["Fish, Seafood"]
    rows = []
    for item in fish_items:
        if item not in valid_items:
            continue
        tmp = panel[["M49_Country_Code", "year", "value"]].copy()
        tmp["Item_Emis"] = item
        rows.append(tmp)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _load_waste_ratio_data(dict_path: Path,
                           valid_items: set,
                           map_exact: Dict[str, str],
                           map_lower: Dict[str, str]) -> pd.DataFrame:
    ratio_path = Path(get_data_path('demand_composition'))
    if not ratio_path.exists():
        return pd.DataFrame()
    tabs = pd.read_excel(ratio_path, sheet_name=["ratio", "amount"])
    amounts, df = tabs["amount"], tabs["ratio"]
    year_cols = [c for c in df.columns if str(c).startswith("Y") and _extract_year(c) in range(HIST_START, HIST_END + 1)]
    keys = ["M49_Country_Code", "Item"]
    total_use = amounts.groupby(keys)[year_cols].sum(min_count=1)
    loss_amount = amounts.loc[amounts.Element.str.strip().eq("Losses")].set_index(keys)[year_cols]
    ratios = df.loc[df.Element.str.strip().eq("Losses")].set_index(keys)[year_cols]
    ratios = ratios.where(loss_amount.ge(0) & total_use.gt(0))
    out = ratios.reset_index().melt(id_vars=keys, var_name="year", value_name="value")
    out["year"] = out.year.str[1:].astype(int)
    out["M49_Country_Code"] = out["M49_Country_Code"].apply(_norm_m49)
    out["Item_Emis"] = out["Item"].apply(lambda x: _map_item(x, valid_items, map_exact, map_lower))
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out = out.dropna(subset=["Item_Emis", "M49_Country_Code", "year", "value"])
    out = out.groupby(["M49_Country_Code", "year", "Item_Emis"], as_index=False)["value"].mean()
    return out[["M49_Country_Code", "year", "Item_Emis", "value"]]


def main(output_path: Optional[Path] = None) -> None:
    from S0_42_Nutrition_scenario_gen import RUMINANT_ITEMS
    from commodity_reference import SPLIT_PARENTS
    from tempfile import TemporaryDirectory
    paths = DataPaths()
    src = Path(get_src_base())
    dictionary = src / "dict_v3.xlsx"
    countries = pd.read_excel(dictionary, sheet_name="region",
                              usecols=["M49_Country_Code", "Region", "Region_label_new", "Region_agg2",
                                       "Region_agg5", "Income_group"])
    countries = countries.dropna(subset=["Region_agg2"]).copy()
    countries["Region_agg2"] = countries.Region_agg2.str.strip()
    countries = countries.loc[~countries.Region_agg2.str.lower().isin(["", "no"])]
    countries["M49_Country_Code"] = countries.M49_Country_Code.map(_norm_m49)
    if countries.M49_Country_Code.eq("").any() or countries.M49_Country_Code.duplicated().any():
        raise ValueError("Region_agg2 needs one assignment per country M49")
    labels = countries.Region_label_new.str.strip()
    countries["country_name"] = labels.where(labels.notna() & ~labels.str.lower().isin(["no", ""]), countries.Region)
    names = countries.set_index("M49_Country_Code").country_name
    regions = countries.set_index("M49_Country_Code").Region_agg2
    scopes = pd.DataFrame([("global", "global"), *[("regional", r) for r in sorted(set(regions))],
                           *[("country", c) for c in sorted(regions.index)]], columns=["region", "region_id"])
    scenario = pd.read_excel(paths.scenario_config_xlsx, sheet_name="Scenario")
    mc = pd.read_excel(paths.scenario_config_xlsx, sheet_name="MC_effect_low_land_new")
    emis = _load_emis_item(dictionary)
    items = set(emis.Item_Emis.dropna().str.strip())
    exact, lower, feed_map = _build_item_maps(emis)
    factors, activity = _load_process_parameters(dictionary, items, exact, lower, _build_process_item_ghg_map(emis))
    nutrition_path = Path(paths.base) / "Driver" / "Nutrition" / "Nutrition_profile_recalculated_fromD0_food_demand.xlsx"
    nutrition_header = pd.read_excel(nutrition_path, sheet_name="low_land_new", nrows=0).columns
    nutrition = pd.read_excel(nutrition_path, sheet_name="low_land_new", usecols=lambda c:
        c in ("M49_Country_Code", "Item", "Element") or _extract_year(c) in range(HIST_START, HIST_END+1))
    energy = nutrition.loc[nutrition.Element.eq("Food supply (kcal/capita/day)")].set_index(["M49_Country_Code", "Item"])
    years = [c for c in energy if _extract_year(c) is not None]
    # The diet generator historically filled missing country/item/year cells with zero.
    # A stored zero kcal is usable only when a matching food amount was reported as zero.
    crosswalk = emis[["Item_Demand_Map", "Item_Nutrition_Map"]].dropna().drop_duplicates()
    food = pd.read_excel(paths.fbs_csv, usecols=lambda c: c in {"M49_Country_Code", "Item", "Element"} or c in years)
    food = food.loc[food.Element.str.strip().eq("Food")]
    mapped_food = food.merge(crosswalk, left_on="Item", right_on="Item_Demand_Map", validate="many_to_one")
    food_years = food.columns.intersection(years)
    reported = mapped_food.groupby(["M49_Country_Code", "Item_Nutrition_Map"])[food_years].sum(min_count=1)
    reported.index.names = energy.index.names
    energy = energy[years].where(energy[years].ne(0) | reported.reindex(index=energy.index, columns=years).eq(0))
    food_items = energy.index.get_level_values("Item")
    is_ruminant = food_items.isin(RUMINANT_ITEMS)
    rum = energy.loc[is_ruminant].groupby(level="M49_Country_Code").sum(min_count=1)
    other = energy.loc[~is_ruminant].groupby(level="M49_Country_Code").sum(min_count=1)
    totals = rum + other
    shares = rum.div(totals.where(totals.gt(0)))
    # A positive, exclusively ruminant FBS parent with no positive modelled child
    # identifies missing intake in the numerator of this country-year.
    for prefix in ("Milk-", "Bovine Meat-", "Mutton & Goat Meat-"):
        parent = food.loc[food.Item.eq(SPLIT_PARENTS[prefix])].groupby("M49_Country_Code")[food_years].sum(min_count=1)
        children = energy[food_items.str.startswith(prefix)].groupby(level="M49_Country_Code").sum(min_count=1)
        shares = shares.mask(parent.reindex_like(shares).gt(0) & ~children.reindex_like(shares).gt(0))
    shares = shares.reset_index().melt(id_vars="M49_Country_Code", var_name="year", value_name="value")
    shares["year"] = shares.year.str[1:].astype(int)
    shares["Item_Emis"] = "All"
    feed_path = Path(paths.feed_need_xlsx)
    if not feed_path.exists():
        feed_path = feed_path.parent / "old_version_202609" / feed_path.name
    from S1_0_schema import ScenarioConfig
    from S2_0_load_data import (build_universe_from_dict_v3, build_faostat_production_indicators,
                                load_emis_item_mappings, load_production_statistics)
    from oilcrop_accounts import MODEL_ITEM
    universe = build_universe_from_dict_v3(str(dictionary), ScenarioConfig())
    oil_items = [MODEL_ITEM, "Rapeseed"]
    market = build_faostat_production_indicators(paths.production_faostat_csv, universe,
                    load_emis_item_mappings(str(dictionary)), fbs_csv=paths.fbs_csv)
    oil_keys = ["M49_Country_Code", "year", "commodity"]
    oil_history = pd.MultiIndex.from_product([sorted(universe.countries), range(HIST_START, HIST_END + 1),
                                              oil_items], names=oil_keys).to_frame(index=False)
    for table, field in (("production", "production_t"), ("area", "area_ha")):
        observations = market[table].loc[market[table].commodity.isin(oil_items), oil_keys + [field]]
        oil_history = oil_history.merge(observations, on=oil_keys, how="left", validate="one_to_one")
    observed = oil_history.production_t.ge(0) & oil_history.area_ha.gt(0)
    oil_history["yield_t_per_ha"] = oil_history.production_t.where(observed).div(oil_history.area_ha.where(observed))
    oil_history["observation_status"] = np.select(
        [observed, oil_history.production_t.isna(), oil_history.area_ha.isna(), oil_history.area_ha.eq(0)],
        ["observed", "missing_production", "missing_area", "zero_harvested_area"], default="invalid_source_value")
    oil_history["Region_agg2"] = oil_history.M49_Country_Code.map(regions)
    oil_yields = oil_history.rename(columns={"commodity": "Item_Emis", "yield_t_per_ha": "value"})
    yields = pd.concat([_load_yield_data(paths, dictionary, items.difference(oil_items)),
                        oil_yields.loc[observed, ["M49_Country_Code", "year", "Item_Emis", "value"]]], ignore_index=True)
    panels = [
        ("yield_rate", "yield_multiplier", 95, yields, paths.production_faostat_csv),
        ("feed_intensity", "dm_conversion_multiplier_IPCC", 5,
         _load_dm_conversion_data(paths, items, feed_map, scheme="IPCC"), str(feed_path) + "#total_kgDM_per_head_IPCC"),
        ("fertilizer_rate", "fertilizer_rate_multiplier", 5,
         _load_fertilizer_data(paths, items, exact, lower), paths.fertilizer_efficiency_xlsx),
        ("emission_factor", "emission_factor_multiplier", 5, factors,
         "GCE_parameters / GLE_parameters / Soil_parameters / fish_seafood_country_panel_2000_present"),
        ("manure_management_ratio", "manure_mgmt_ratio_mult", 95,
         _load_manure_ratio_data(paths, items, exact, lower), paths.manure_stock_with_ratio_csv),
        ("aquaculture_share", "aquaculture_share_multiplier", None,
         _load_aquaculture_share_data(dictionary, items), "fish_seafood_country_panel_2000_present#country_year_panel / OWID production"),
        ("losses_ratio", "waste_reduction_multiplier", 5,
         _load_waste_ratio_data(dictionary, items, exact, lower), "Demand_composition.xlsx#ratio / amount"),
        ("crop_soil_management_ratio", "crop_soil_management_ratio", 5,
         activity, "GCE_parameters / Soil_parameters: non-EF activity coefficient"),
        ("ruminant_reduction", "ruminant_reduction", 5, shares,
         nutrition_path.name + "#low_land_new / FBS Food: explicit zeros and ruminant parent totals"),
    ]
    policy = {"nutrition_profile", "land_carbon_price"}
    required = set(scenario["Scenario Element"].dropna()) | set(mc.Element.dropna())
    missing = required - ({p[0] for p in panels} | policy)
    if missing:
        raise ValueError(f"Scenario elements need historical source or explicit policy definition: {sorted(missing)}")
    sheets, best_rows = {"oilseed_yield_history": oil_history}, []
    yield_units = _build_yield_unit_map(dictionary, items)
    # The GLEAM operating benchmark is product- and country-specific. Its mass denominator
    # is the verified national inventory instead of repeated observations from a partial ration.
    from config_paths import get_feed_reference_base
    benchmark = pd.read_csv(Path(get_data_path('feed_efficiency_benchmarks_csv')), keep_default_na=True)
    fields = ["M49_Country_Code", "livestock_commodity", "reference_level"]
    if benchmark.duplicated(fields).any() or set(benchmark.reference_level) != {"country", "global", "regional"}:
        raise ValueError("Incomplete or duplicate geographical full-ration benchmarks")
    numbers = benchmark[["base_kg_dm_head", "effective_kg_dm_head", "admissible_min_kg_dm_head"]].to_numpy()
    if (not np.isfinite(numbers).all() or (numbers[:, :2] <= 0).any() or (numbers[:, 2] < 0).any()
            or (numbers[:, 1] < numbers[:, 2]-1e-9).any() or (numbers[:, 1] > numbers[:, 0]+1e-9).any()):
        raise ValueError("Invalid physically admitted full-ration benchmark")
    keys = ["region_id", "Item_Emis"]
    resolved = benchmark.rename(columns={"M49_Country_Code": "region_id", "livestock_commodity": "Item_Emis"})
    pivot = resolved.pivot(index=keys, columns="reference_level", values=["effective_kg_dm_head", "source_tier"])
    if pivot.isna().any().any():
        raise ValueError("An active country/product lacks a geographic feed benchmark")
    pivot.columns = [f"feed_{scope}_{'kg_dm_head' if metric=='effective_kg_dm_head' else 'source'}"
                     for metric, scope in pivot.columns]
    base = resolved.loc[resolved.reference_level.eq("country"), keys+["base_kg_dm_head"]]
    local = base.merge(pivot.reset_index(), on=keys, validate="one_to_one")
    feed_indicators = pd.DataFrame({"Item_Emis": sorted(set(benchmark.livestock_commodity))})
    full = scopes.merge(feed_indicators, how="cross")
    local["region"] = "country"
    full = full.merge(local, on=["region", *keys], how="left", validate="one_to_one")
    full["Region_agg2"] = full.region_id.map(regions).where(full.region.eq("country"), full.region_id.where(full.region.eq("regional")))
    full["country_name"] = full.region_id.map(names)
    full["element"] = "feed_intensity"
    full["source_sheet"] = "dm_conversion_multiplier_GLEAM"
    full["units"] = "kg DM/physical inventory head/year"
    full["base_value_2020"] = full.base_kg_dm_head
    full["best_value"] = full.feed_country_kg_dm_head
    full["best_rule"] = "national_full_ration_then_matched_same_system_efficiency_with_source_nutrient_limits"
    full["best_status"] = np.where(full.region.ne("country"), "country_specific_feed_endpoints",
        np.where(full.best_value.notna(), "verified_full_ration_endpoint", "no_observations"))
    full["source"] = ("feed_efficiency_sources: own-source GLEAM 2015 mass efficiency when available, "
        "verified 2020 nutrition and inventory. Select the production country's feed_global_kg_dm_head, "
        "feed_regional_kg_dm_head or feed_country_kg_dm_head in best_value. source_DMI_reference is a calibrated DMI proxy. GLEAM applies physical country endpoints, not a historical time-series P05.")
    full["p05_value"] = np.nan
    full["p95_value"] = np.nan
    sheets["dm_conversion_multiplier_GLEAM"] = full
    sheets["feed_efficiency_sources"] = benchmark
    best_rows.append(full)
    for element, sheet, percentile, data, source in panels:
        groups = ["Item_Emis"] + [col for col in ("Process", "GHG") if col in data]
        if not {"M49_Country_Code", "year", "value", *groups}.issubset(data.columns):
            raise ValueError(f"Missing historical source fields for {element}: {source}")
        summary = _compute_stats(data, groups, countries[["M49_Country_Code", "Region_agg2"]],
                                 best_percentile=percentile,
                                 positive=element == "feed_intensity",
                                 fraction=element in {"ruminant_reduction", "aquaculture_share", "manure_management_ratio", "losses_ratio"})
        observed = data[groups].dropna().drop_duplicates()
        specs = mc.loc[mc.Element.eq(element)].rename(columns={"Item": "Item_Emis"})
        if not specs.empty and element != "ruminant_reduction":
            observed = pd.concat([observed, specs[groups]], ignore_index=True).drop_duplicates()
        summary = scopes.merge(observed, how="cross").merge(summary, on=["region", "region_id", *groups],
                                                            how="left", validate="one_to_one")
        for count in ("n_obs", "n_countries", "n_mult"):
            summary[count] = summary[count].fillna(0).astype(int)
        summary["Region_agg2"] = summary.region_id.map(regions).where(summary.region.eq("country"),
                                   summary.region_id.where(summary.region.eq("regional")))
        summary["country_name"] = summary.region_id.map(names)
        if "units" in data:
            units = data[groups + ["units", "paramName"]].drop_duplicates()
            summary = summary.merge(units, on=groups, how="left", validate="many_to_one")
            if element == "emission_factor":
                for bound in ("min", "max"):
                    for field in ("paramName", "units"):
                        summary[f"{bound}_{field}"] = summary[field].where(summary[f"{bound}_mult"].notna())
        elif element == "yield_rate":
            summary["units"] = summary.Item_Emis.map(yield_units)
            summary["yield_unit"] = summary.units
        else:
            summary["units"] = {"feed_intensity": "kg DM/head/year", "fertilizer_rate": "kg N/ha"}.get(element, "fraction")
        summary["source"] = str(source).replace(str(Path(get_input_base())) + "/", "")
        summary["element"] = element
        summary["source_sheet"] = sheet
        rule = "range_only" if percentile is None else f"p{percentile:02d}"
        summary["best_rule"] = rule
        summary["best_status"] = np.where(summary.n_obs.eq(0), "no_observations",
                                          "historical_quantile" if percentile is not None else "no_unique_optimum")
        summary["best_value"] = summary[f"{rule}_value"] if percentile is not None else np.nan
        if percentile is not None:
            summary["best_country_name"] = summary.best_country.map(names)
        if element == "yield_rate":
            from yield_peer_reference import yield_peers
            stats = load_production_statistics(paths, universe)
            summary.loc[summary.Item_Emis.isin(oil_items), "source"] = (
                "oilseed_yield_history: market primary production tonnes / harvested hectares; "
                + Path(paths.fbs_csv).name + " and " + Path(paths.production_faostat_csv).name)
            summary.loc[summary.units.eq("t/ha") & ~summary.Item_Emis.isin(oil_items), "source"] = (
                "FAOSTAT original crop yield, or original production / harvested area for the same country and year")
            base_audit = stats["base_yield_peer_audit"]
            geography = countries.set_index("M49_Country_Code")
            country_rows = summary.loc[summary.region.eq("country")].copy()
            donors = country_rows.set_index(["Item_Emis", "region_id"])
            benchmark_audit = []
            for param in ("p95_value", "p05_value", "base_value_2020"):
                summary["scenario_" + param] = summary[param]
            from config_paths import get_feed_reference_base
            animal_accounts = pd.read_csv(Path(get_data_path('intake_csv')),
                usecols=["M49_Country_Code", "livestock_commodity", "activity_type", "reference_output_t"])
            animal_accounts = animal_accounts.loc[animal_accounts.activity_type.eq("product") & animal_accounts.reference_output_t.gt(0)]
            product_keys = pd.MultiIndex.from_frame(animal_accounts[["M49_Country_Code", "livestock_commodity"]])
            animal_values = stats["livestock_yield"]
            animal_values = animal_values.loc[animal_values.year.eq(2020)].set_index(["M49_Country_Code", "commodity"]).yield_t_per_head
            animals = summary.units.eq("t/An")
            local_animals = summary.region.eq("country") & animals
            local_keys = pd.MultiIndex.from_frame(summary.loc[local_animals, ["region_id", "Item_Emis"]])
            summary.loc[local_animals, "scenario_base_value_2020"] = animal_values.reindex(local_keys).to_numpy()
            physical_scope = np.select([summary.Item_Emis.eq("Chickens, layers"), summary.Item_Emis.str.endswith(", dairy")],
                ["hen eggs in shell (FAOSTAT 1062) / laying hens", "raw milk / milk animals"], default="carcass meat / annual slaughter")
            summary.loc[animals, "source"] = ("FAOSTAT original published yield or original output and annual producing animals: "
                                              + pd.Series(physical_scope, index=summary.index)[animals])
            # Missing history alone does not establish domestic activity. Only registered domestic
            # product accounts may receive a same-item country peer estimate in this case.
            needs_physical_peer = (country_rows.units.eq("t/An") &
                pd.MultiIndex.from_frame(country_rows[["region_id", "Item_Emis"]]).isin(product_keys))
            for row in base_audit.itertuples(index=False):
                key = summary.region.eq("country") & summary.region_id.eq(row.country) & summary.Item_Emis.eq(row.commodity)
                summary.loc[key & ~summary.base_value_2020.gt(0), "scenario_base_value_2020"] = row.effective
            for param in ("p95_value", "p05_value"):
                for idx, row in country_rows.loc[country_rows[param].eq(0) | (needs_physical_peer & country_rows[param].isna())].iterrows():
                    values = donors.xs(row.Item_Emis)[param]
                    median, level, peers = yield_peers(row.region_id, values, geography)
                    value = median if param == "p95_value" else min(median, summary.at[idx, "scenario_p95_value"])
                    summary.at[idx, "scenario_" + param] = value
                    if param == "p95_value":
                        summary.loc[idx, ["best_value", "best_status", "best_rule"]] = [
                            value, "peer_estimate", "median_of_peer_country_p95"]
                    benchmark_audit.append(dict(country=row.region_id, commodity=row.Item_Emis, parameter=param,
                        unit=row.units, observed=row[param], effective=value, peer_median=median,
                        peer_level=level, peer_countries=peers))
                pooled = summary.loc[~summary.region.eq("country") & summary[param].eq(0)]
                for idx, row in pooled.iterrows():
                    peers = country_rows.loc[country_rows.Item_Emis.eq(row.Item_Emis) & country_rows[param].gt(0)]
                    local = peers.loc[peers.Region_agg2.eq(row.region_id)]
                    peers = local if not local.empty else peers
                    if peers.empty:
                        raise ValueError(f"No positive producer benchmark for {row.region_id}/{row.Item_Emis}/{param}")
                    median = float(peers[param].median())
                    value = median if param == "p95_value" else min(median, summary.at[idx, "scenario_p95_value"])
                    summary.at[idx, "scenario_" + param] = value
                    if param == "p95_value":
                        summary.loc[idx, ["best_value", "best_status", "best_rule"]] = [
                            value, "peer_estimate", "median_of_peer_country_p95"]
                    benchmark_audit.append(dict(country=row.region_id, commodity=row.Item_Emis, parameter=param,
                        unit=row.units, observed=row[param], effective=value, peer_median=median,
                        peer_level="Region_agg2" if not local.empty else "global",
                        peer_countries="|".join(peers.region_id)))
            sheets["yield_peer_reference"] = pd.concat([base_audit, pd.DataFrame(benchmark_audit)], ignore_index=True)
        sheets[sheet] = summary
        best_rows.append(summary)
        print(f"{sheet}: {len(summary)} scope/item rows, {int(summary.loc[summary.region.eq('global'), 'n_obs'].sum())} observations", flush=True)
    for element in sorted(policy):
        selected = scenario.loc[scenario["Scenario Element"].eq(element), "Value"].dropna()
        options = selected.loc[~selected.astype(str).str.strip().str.lower().eq("best_value")].unique()
        if element == "nutrition_profile" and set(options) - set(nutrition_header):
            raise ValueError(f"Unknown configured nutrition profiles: {set(options)-set(nutrition_header)}")
        spec = mc.loc[mc.Element.eq(element)]
        frame = scopes.copy()
        frame["Region_agg2"] = frame.region_id.map(regions).where(frame.region.eq("country"), frame.region_id.where(frame.region.eq("regional")))
        frame["country_name"] = frame.region_id.map(names)
        frame["element"], frame["source_sheet"], frame["Item_Emis"] = element, element, "All"
        frame["units"] = "USD/t CO2e" if element == "land_carbon_price" else "profile column"
        frame["source"] = "Scenario_config_new.xlsx: Scenario / MC_effect_low_land_new"
        frame["configured_values"] = " | ".join(map(str, options))
        if element == "land_carbon_price":
            if spec.empty or spec.Max_bound.isna().all():
                raise ValueError("MC_effect_low_land_new has no land_carbon_price ceiling")
            frame["configured_min"] = pd.to_numeric(spec.Min_bound, errors="raise").min()
            frame["configured_max"] = pd.to_numeric(spec.Max_bound, errors="raise").max()
            frame["n_obs"] = 0
            frame["best_rule"], frame["best_status"] = "max_configured_bound", "configured_ceiling"
            frame["best_value"] = frame.configured_max
        else:
            caps = {int(str(col).removeprefix("Ruminate_Cap")): col for col in nutrition_header
                    if re.fullmatch(r"Ruminate_Cap\d+", str(col))}
            if not caps:
                raise ValueError(f"No Ruminate_Cap percentage columns in {nutrition_path}#low_land_new")
            share_cols = ["region", "region_id", "p05_value", "best_country", "best_country_name", "best_year",
                          "best_lower_value", "best_lower_country", "best_lower_year",
                          "best_upper_value", "best_upper_country", "best_upper_year", "n_obs", "first_year", "last_year"]
            history = sheets["ruminant_reduction"][share_cols].rename(columns={"p05_value": "p05_ruminant_share"})
            frame = frame.merge(history, on=["region", "region_id"], validate="one_to_one")
            # Equidistant available plans select the lower ruminant share.
            frame["matched_cap_percent"] = frame.p05_ruminant_share.map(
                lambda share: min(caps, key=lambda pct: (round(abs(pct - 100 * share), 12), pct)),
                na_action="ignore")
            frame["best_value"] = frame.matched_cap_percent.map(caps)
            frame["best_rule"] = "nearest_available_cap_to_p05_ruminant_share"
            frame["best_status"] = np.where(frame.best_value.notna(), "matched_profile", "no_observations")
            frame["source"] = nutrition_path.name + "#low_land_new: energy share and available Ruminate_Cap columns"
        sheets[element] = frame
        best_rows.append(frame)
    best_cols = ["region", "region_id", "Region_agg2", "country_name", "element", "source_sheet",
                 "Item_Emis", "Process", "GHG", "units", "best_rule", "best_status", "best_value",
                 "best_country", "best_country_name", "best_year", "base_value_2020", "n_obs", "first_year", "last_year",
                 "p05_value", "p95_value", "best_lower_value", "best_lower_country", "best_lower_year",
                 "best_upper_value", "best_upper_country", "best_upper_year",
                 "source", "configured_values", "configured_min", "configured_max",
                 "p05_ruminant_share", "matched_cap_percent", "scenario_base_value_2020",
                 "scenario_p05_value", "scenario_p95_value", *pivot.columns.to_list()]
    sheets["best_value"] = pd.concat([f.reindex(columns=best_cols) for f in best_rows], ignore_index=True)
    witnesses = [c for c in best_cols if c.startswith(("best_lower_", "best_upper_")) or
                 c in ("best_country", "best_country_name", "best_year")]
    sheets["best_value"].loc[sheets["best_value"].best_status.eq("peer_estimate"), witnesses] = np.nan
    out = output_path or src / "Scenario_variable_historical_range.xlsx"
    # Keep the previous workbook intact if loading, validation or export fails.
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / out.name
        with pd.ExcelWriter(staged, engine="xlsxwriter", engine_kwargs={"options": {"strings_to_urls": False}}) as writer:
            for sheet, frame in sheets.items():
                frame.to_excel(writer, sheet_name=sheet, index=False)
                ws = writer.sheets[sheet]
                ws.freeze_panes(1, 2)
                ws.autofilter(0, 0, len(frame), len(frame.columns)-1)
                for i, col in enumerate(frame):
                    width = max(len(col)+2, min(48, frame[col].dropna().astype(str).str.len().max() or 12))
                    ws.set_column(i, i, max(12, width))
        staged.replace(out)
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Country, Region_agg2 and global historical scenario ranges, 2000–2025")
    parser.add_argument("--output", type=Path, help="Destination workbook (default: Code/input/Model_config)")
    main(parser.parse_args().output)
