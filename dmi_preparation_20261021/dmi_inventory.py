"""Reconcile existing SEEDS inventory accounts for DMI preprocessing only.

The returned quantities remain inventory/account head counts.  This module does
not relabel them as observed annual-mean populations, estimate stock from
slaughter, or alter the production model.  Missing and reported zero are kept
distinct; dairy-share extrapolation is recorded explicitly.
"""
from __future__ import annotations

from pathlib import Path
import math
import re
import numpy as np
import pandas as pd


SPECIAL = {
    "Buffalo": (("Buffalo", "Buffaloes"), "Raw milk of buffalo"),
    "Camel": (("Camels", "Camel"), "Raw milk of camel"),
    "Goats": (("Goats",), "Raw milk of goats"),
    "Sheep": (("Sheep",), "Raw milk of sheep"),
}
DIRECT_ALIASES = {
    "Swine": ("Swine", "Swine / pigs", "Pigs"),
    "Llamas": ("Llamas",),
}
# Exact livestock Item_Production_Map entries in the existing SEEDS dictionary.
# This map is used only to expose raw-source evidence, not to replace the
# current model's production helper or its reconciled product quantities.
RAW_PRODUCT_ITEMS = {
    "Asses": "Meat of asses, fresh or chilled",
    "Buffalo, dairy": "Raw milk of buffalo",
    "Buffalo, non-dairy": "Meat of buffalo, fresh or chilled",
    "Camel, dairy": "Raw milk of camel",
    "Camel, non-dairy": "Meat of camels, fresh or chilled",
    "Cattle, dairy": "Raw milk of cattle",
    "Cattle, non-dairy": "Meat of cattle with the bone, fresh or chilled",
    "Chickens, broilers": "Meat of chickens, fresh or chilled",
    "Chickens, layers": "Eggs Primary",
    "Ducks": "Meat of ducks, fresh or chilled",
    "Goats, dairy": "Raw milk of goats",
    "Goats, non-dairy": "Meat of goat, fresh or chilled",
    "Horses": "Horse meat, fresh or chilled",
    "Llamas": "Meat of other domestic camelids, fresh or chilled",
    "Mules and hinnies": "Meat of mules, fresh or chilled",
    "Sheep, dairy": "Raw milk of sheep",
    "Sheep, non-dairy": "Meat of sheep, fresh or chilled",
    "Swine": "Meat of pig with the bone, fresh or chilled",
    "Turkeys": "Meat of turkeys, fresh or chilled",
}


def _m49(value):
    if pd.isna(value):
        return None
    return "'" + str(int(float(str(value).strip().lstrip("'")))).zfill(3)


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    return value if math.isfinite(value) else np.nan


def _head_factor(unit):
    unit = re.sub(r"\s+", " ", str(unit).strip().lower())
    if unit in {"an", "head", "heads", "animals", "number", "no"}:
        return 1.0
    if unit in {"1000 an", "1000 head", "1000 heads", "1000 animals", "1000 no"}:
        return 1000.0
    raise ValueError(f"Inventory denominator is not a head-count unit: {unit!r}")


class _Ledger:
    def __init__(self, environment, qcl, current, prod, source_names):
        self.tables = {}
        self.records = {}
        self.observation_cache = {}
        self.names = source_names
        self.years = set()
        for name, frame in [("environment", environment), ("qcl", qcl), ("current", current)]:
            frame = frame.copy()
            frame["M49_Country_Code"] = frame.M49_Country_Code.map(_m49)
            if "_source_row" not in frame:
                frame["_source_row"] = np.arange(len(frame)) + 2
            self.years.update(int(c[1:]) for c in frame if re.fullmatch(r"Y\d{4}", str(c)))
            self.tables[name] = frame.set_index(["M49_Country_Code", "Item", "Element"], drop=False).sort_index()
            records={}
            for record in frame.to_dict('records'):
                records.setdefault((record['M49_Country_Code'],record['Item'],record['Element']),[]).append(record)
            self.records[name]=records
        p = prod.copy()
        country_col = "M49_Country_Code" if "M49_Country_Code" in p else "country"
        p["_m49"] = p[country_col].map(_m49)
        p["year"] = pd.to_numeric(p.year, errors="raise").astype(int)
        keys = ["_m49", "commodity", "year"]
        if p.duplicated(keys).any():
            raise ValueError("Production input must have one row per country/commodity/year")
        self.production = p.set_index(keys).production_t.to_dict()
        self.cache = {}

    def q(self, country, commodity, year):
        return _number(self.production.get((country, commodity, year), np.nan))

    def observation(self, table, country, items, element, year, *, heads=True, tonnes=False):
        """No sum across aliases or duplicate rows; conflicting values fail."""
        cache_key=(table,country,tuple(items),element,year,heads,tonnes)
        if cache_key in self.observation_cache:return self.observation_cache[cache_key]
        df = self.tables[table]
        col = f"Y{year}"
        if col not in df:
            return np.nan, "", "source_year_absent"
        found = []
        any_row = False
        for item in items:
            key = (country, item, element)
            if key not in self.records[table]:
                continue
            any_row = True
            rows = self.records[table][key]
            official_col=f'_official_source_{year}'
            official=[r for r in rows if pd.notna(r.get(official_col)) and str(r.get(official_col,''))]
            if table=='qcl' and official:rows=official
            for row in rows:
                value = _number(row.get(col))
                if not math.isfinite(value):
                    continue
                if value < 0:
                    raise ValueError(f"Negative source inventory/production: {table}/{key}/{year}")
                if heads:
                    value *= _head_factor(row['Unit'])
                elif tonnes:
                    unit = str(row['Unit']).strip().lower()
                    if unit not in {"t", "tonne", "tonnes"}:
                        raise ValueError(f"Raw product evidence is not in tonnes: {table}/{key}/{unit}")
                origin = row.get(f'_official_source_{year}', '')
                source = str(origin) if pd.notna(origin) and str(origin) else f"{self.names[table]}:row={int(row['_source_row'])}"
                found.append((value, f"{source}:{item}:{element}:{col}"))
        if not found:
            answer=(np.nan, "", "reported_value_missing" if any_row else "source_row_absent")
            self.observation_cache[cache_key]=answer
            return answer
        values = [v for v, _ in found]
        if not np.allclose(values, values[0], rtol=1e-10, atol=1e-8):
            raise ValueError(f"Conflicting source rows: {table}/{country}/{items}/{element}/{year}: {values}")
        answer=(values[0], ";".join(s for _, s in found), "reported")
        self.observation_cache[cache_key]=answer
        return answer

    def total(self, country, aliases, year):
        # A supplied newer official vintage is authoritative when it has a
        # numeric observation; old environmental accounts remain fallbacks.
        for item in aliases:
            key=(country,item,'Stocks')
            df=self.tables['qcl']
            if key in self.records['qcl'] and f'_official_source_{year}' in df:
                rows=self.records['qcl'][key]
                if any(pd.notna(r.get(f'_official_source_{year}')) and str(r.get(f'_official_source_{year}','')) for r in rows):
                    value,source,_=self.observation('qcl',country,(item,),'Stocks',year)
                    if math.isfinite(value):return value,source,'official_QCL_physical_inventory'
        value, source, reason = self.observation("environment", country, aliases, "Stocks", year)
        if math.isfinite(value):
            return value, source, "original_environment_inventory"
        other, source2, reason2 = self.observation("qcl", country, aliases, "Stocks", year)
        if math.isfinite(other):
            return other, source2, "qcl_inventory_fallback"
        return np.nan, "", f"stock_unavailable:{reason};qcl:{reason2}"

    def split(self, country, species, year):
        cache_key = (country, species, year)
        if cache_key in self.cache:
            return self.cache[cache_key]
        aliases, milk_item = SPECIAL[species]
        total, total_source, total_method = self.total(country, aliases, year)
        dairy, dairy_source, dairy_reason = self.observation("qcl", country, (milk_item,), "Milk Animals", year)
        q_milk = self.q(country, f"{species}, dairy", year)
        raw_milk, milk_source, _ = self.observation("qcl", country, (milk_item,), "Production", year, heads=False)
        q_positive = (math.isfinite(q_milk) and q_milk > 0) or (math.isfinite(raw_milk) and raw_milk > 0)
        zero_milk = ((math.isfinite(q_milk) and q_milk == 0) or (math.isfinite(raw_milk) and raw_milk == 0)) and not q_positive
        method = "qcl_milk_animals" if math.isfinite(dairy) else dairy_reason
        notes = []
        source_year = year if math.isfinite(dairy) else np.nan

        # A source zero with positive milk is a contradiction, not a usable
        # denominator.  A same-country herd-share estimate may resolve it.
        needs_share = q_positive and (not math.isfinite(dairy) or dairy <= 0)
        if needs_share and math.isfinite(total) and total > 0:
            candidates = []
            for sy in sorted(self.years):
                if sy == year:
                    continue
                old_dairy, old_source, _ = self.observation("qcl", country, (milk_item,), "Milk Animals", sy)
                old_total, old_total_source, _ = self.total(country, aliases, sy)
                if math.isfinite(old_dairy) and math.isfinite(old_total) and 0 < old_dairy <= old_total:
                    candidates.append((abs(sy-year), sy > year, sy, old_dairy / old_total, old_source, old_total_source))
            if candidates:
                _, _, sy, fraction, s1, s2 = min(candidates)
                dairy = total * fraction
                dairy_source = ";".join([total_source, s1, s2])
                source_year = sy
                method = "same_country_nearest_valid_dairy_share"
                notes.append(f"Estimated dairy inventory: {year} parent stock times dairy/parent share in {sy}; share={fraction:.17g}; not a measured {year} milk-animal count")
            else:
                dairy = np.nan
                method = "dairy_stock_missing_positive_milk_no_valid_share"
                notes.append("Positive milk output but no valid milk-animal count or same-country historical share")
        elif needs_share:
            dairy = np.nan
            method = "dairy_stock_missing_positive_milk_parent_unavailable_or_zero"
            notes.append("Positive milk output conflicts with missing/zero parent inventory")
        elif not math.isfinite(dairy) and zero_milk:
            dairy = 0.0
            dairy_source = milk_source or f"current_model_production:{country}:{species}, dairy:{year}"
            method = "reported_zero_milk_output_no_positive_dairy_inventory"
            notes.append("Zero dairy stock inferred from explicitly reported zero milk output; absent output rows are not zero")
        elif not math.isfinite(dairy) and math.isfinite(total) and total == 0:
            dairy = 0.0
            dairy_source = total_source
            method = "reported_zero_parent_inventory"

        non_dairy = np.nan
        non_method = "non_dairy_stock_unresolved"
        if math.isfinite(dairy) and math.isfinite(total):
            tolerance = max(1e-8, 1e-10 * total)
            if dairy > total + tolerance:
                notes.append(f"Dairy count {dairy:.17g} exceeds parent stock {total:.17g}; no clipping performed")
                dairy = np.nan
                method = "dairy_parent_inventory_conflict"
                non_method = "dairy_parent_inventory_conflict"
            else:
                # Roundoff within tolerance only; material differences are gaps.
                non_dairy = total-dairy
                if non_dairy < 0:
                    dairy = total
                    non_dairy = 0.0
                    notes.append("Sub-head floating-point roundoff reconciled to parent total")
                non_method = "parent_total_minus_dairy"
        shared_source = ";".join(s for s in [total_source, dairy_source] if s)
        result = {
            "dairy": (dairy, dairy_source, method),
            "non-dairy": (non_dairy, shared_source, non_method),
            "parent": total,
            "parent_method": total_method,
            "source_year": source_year,
            "notes": notes,
        }
        self.cache[cache_key] = result
        return result

    def account(self, country, commodity, year):
        if f'_official_source_{year}' in self.tables['qcl'] and commodity in {
                'Cattle, dairy','Cattle, non-dairy','Chickens, layers','Chickens, broilers'}:
            cattle=commodity.startswith('Cattle')
            species='Cattle' if cattle else 'Chickens'
            item,element=('Raw milk of cattle','Milk Animals') if cattle else ('Hen eggs in shell, fresh','Laying')
            total,total_source,_=self.total(country,(species,),year)
            subset,source,method=self.observation('qcl',country,(item,),element,year)
            subset_rows=self.records['qcl'].get((country,item,element),[])
            has_official_subset=any(pd.notna(v.get(f'_official_source_{year}')) and
                str(v.get(f'_official_source_{year}','')) for v in subset_rows)
            if has_official_subset and math.isfinite(total) and math.isfinite(subset) and 0<=subset<=total:
                value=subset if commodity.endswith(('dairy','layers')) and not commodity.endswith('non-dairy') else total-subset
                return value,total_source+';'+source,'official_QCL_total_and_producing_animal_partition',year,[]
        for species in SPECIAL:
            if commodity in {f"{species}, dairy", f"{species}, non-dairy"}:
                split = self.split(country, species, year)
                kind = commodity.split(", ", 1)[1]
                return (*split[kind], split["source_year"], split["notes"])
        value, source, method = self.total(country, DIRECT_ALIASES.get(commodity, (commodity,)), year)
        return value, source, method, year if math.isfinite(value) else np.nan, []

    def parent(self, country, commodity, year):
        species = commodity.split(", ", 1)[0]
        if species in SPECIAL:
            value = self.split(country, species, year)
            return value["parent"], value["parent_method"]
        if species in {"Cattle", "Chickens"}:
            value, _, method = self.total(country, (species,), year)
            if math.isfinite(value):
                return value, method
            children = ("Cattle, dairy", "Cattle, non-dairy") if species == "Cattle" else ("Chickens, layers", "Chickens, broilers")
            parts = [self.account(country, child, year)[0] for child in children]
            if all(math.isfinite(x) for x in parts):
                return sum(parts), "sum_of_complete_original_account_stocks"
            return np.nan, "parent_and_complete_account_sum_unavailable"
        value, _, method = self.total(country, DIRECT_ALIASES.get(commodity, (commodity,)), year)
        return value, method

    def raw_product(self, country, commodity, year):
        item = RAW_PRODUCT_ITEMS.get(commodity)
        if item is None:
            return np.nan, "", "raw_product_mapping_unavailable"
        return self.observation("qcl", country, (item,), "Production", year,
                                heads=False, tonnes=True)


def _build_inventory(environment, qcl, current, template, prod, source_names):
    """DataFrame implementation kept separate for deterministic source tests."""
    ledger = _Ledger(environment, qcl, current, prod, source_names)
    country_col = "M49_Country_Code" if "M49_Country_Code" in template else "country"
    commodity_col = "livestock_commodity" if "livestock_commodity" in template else "commodity"
    keys = template[[country_col, commodity_col]].copy()
    keys.columns = ["country", "commodity"]
    keys["country"] = keys.country.map(_m49)
    if keys.country.isna().any() or keys.commodity.isna().any() or keys.duplicated().any():
        raise ValueError("Inventory template requires unique, nonmissing country/commodity keys")
    results = []
    for country, commodity in keys.itertuples(index=False, name=None):
        row = {"country": country, "commodity": commodity, "M49_Country_Code": country,
               "livestock_commodity": commodity, "stock_unit": "head"}
        notes, sources = [], []
        for year in (2015, 2020):
            stock, source, method, source_year, detail = ledger.account(country, commodity, year)
            old, old_source, _ = ledger.observation("current", country, (commodity,), "Stocks", year)
            row[f"stock{year}"] = stock
            row[f"stock_method{year}"] = method
            row[f"stock_source{year}"] = source
            row[f"stock_share_source_year{year}"] = source_year
            row[f"original_model_stock{year}"] = old
            row[f"production_t{year}"] = ledger.q(country, commodity, year)
            parent, parent_method = ledger.parent(country, commodity, year)
            raw_q, raw_source, raw_method = ledger.raw_product(country, commodity, year)
            row[f"parent_stock{year}"] = parent
            row[f"parent_stock_method{year}"] = parent_method
            row[f"raw_product_t{year}"] = raw_q
            row[f"raw_product_source{year}"] = raw_source
            row[f"raw_product_method{year}"] = raw_method
            row[f"stock_delta{year}"] = stock-old if math.isfinite(stock) and math.isfinite(old) else np.nan
            sources.extend([source])
            notes.extend(f"{year}: {x}" for x in detail)
            if math.isfinite(old) and old == 1 and (not math.isfinite(stock) or stock != old):
                notes.append(f"{year}: existing 1-head value is not used as a source denominator")
            q = row[f"production_t{year}"]
            if stock == 0 and math.isfinite(q) and q > 0:
                notes.append(f"{year}: reported/derived zero stock conflicts with positive production; retain product account for total/per-output intake route")
            if commodity in {"Cattle, dairy", "Chickens, layers"}:
                item, element = ("Cattle, dairy", "Milk Animals") if commodity == "Cattle, dairy" else ("Eggs Primary", "Laying")
                indicator, _, _ = ledger.observation("qcl", country, (item,), element, year)
                row[f"production_animal_indicator{year}"] = indicator
                row[f"stock_minus_production_animals{year}"] = stock-indicator if math.isfinite(stock) and math.isfinite(indicator) else np.nan
        stock, q = row["stock2020"], row["production_t2020"]
        if not math.isfinite(stock) or (stock == 0 and math.isfinite(q) and q > 0):
            row["status"] = "stock_gap"
        elif stock == 0:
            row["status"] = "inactive"
        else:
            row["status"] = "active"
        row["stock_source"] = " | ".join(dict.fromkeys(s for s in sources if s))
        row["reference_note"] = " | ".join(dict.fromkeys(notes))
        row["stock_basis_note"] = "Existing SEEDS inventory/producing-animal account; not independently verified annual-mean animal-days"
        results.append(row)
    out = pd.DataFrame(results)
    out["parent_species"] = out.commodity.str.split(", ").str[0]
    evidence_columns = [f"{name}{year}" for name in
                        ("stock", "parent_stock", "production_t", "raw_product_t")
                        for year in (2015, 2020)]
    out["_positive_account_evidence"] = out[evidence_columns].gt(0).any(axis=1)
    out["species_activity_evidence"] = out.groupby(
        ["country", "parent_species"], sort=False
    )["_positive_account_evidence"].transform("any")
    out = out.drop(columns="_positive_account_evidence")
    out.attrs["source_files"] = dict(source_names)
    out.attrs["status_counts"] = out.status.value_counts().to_dict()
    return out


def build_inventory(code_root: Path, template: pd.DataFrame, prod: pd.DataFrame, official_source=None) -> pd.DataFrame:
    """Return one reconciled 2015/2020 inventory row per existing template key.

    `prod` is the existing SEEDS production helper's country/commodity/year/
    production_t table.  No files are written.  Source zeros, absent source rows,
    and missing numeric observations are treated separately.  The caller should
    deliver this table with DMI and apply its corrections when the model is later
    connected; do not substitute these head counts into unrelated stock series.
    """
    root = Path(code_root)
    names = {
        "environment": root / "input/Manure_Stock/retired-unused-raw/Environment_LivestockManure_E_All_Data_NOFLAG.csv",
        "qcl": root / "input/Production_Trade/retired-unused-raw/Production_Crops_Livestock_E_All_Data_NOFLAG_2.csv",
        "current": root / "input/Manure_Stock/Environment_LivestockManure_with_ratio.csv",
    }
    frames = {}
    for name, path in names.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path, dtype={"M49_Country_Code": str}, low_memory=False)
        frame["_source_row"] = np.arange(len(frame)) + 2
        required = {"M49_Country_Code", "Item", "Element", "Unit", "Y2015", "Y2020"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{path}: missing {sorted(required-set(frame.columns))}")
        keep = frame.Element.isin(["Stocks", "Milk Animals", "Production", "Laying"])
        frames[name] = frame.loc[keep].copy()
    if official_source is not None:
        from dmi_preparation_20261021.dmi_scope import overlay_inventory
        frames['qcl'] = overlay_inventory(frames['qcl'].reset_index(drop=True),official_source)
        frames['qcl']['_source_row'] = frames['qcl']['_source_row'].fillna(-1)
    return _build_inventory(frames["environment"], frames["qcl"], frames["current"],
                            template, prod, {k: str(v) for k, v in names.items()})


def self_test():
    """Checks source zeros, missingness, share interpolation and conservation."""
    def row(item, element, v15, v20, v19=np.nan, unit="An"):
        return dict(M49_Country_Code="'004", Item=item, Element=element, Unit=unit,
                    Y2015=v15, Y2019=v19, Y2020=v20)
    environment = pd.DataFrame([
        row("Goats", "Stocks", 100, 200, 150),
        row("Sheep", "Stocks", 20, 25, 22),
        row("Swine", "Stocks", 0, 0, 0),
        row("Horses", "Stocks", 10, 12, 11),
    ])
    qcl = pd.DataFrame([
        row("Raw milk of goats", "Milk Animals", 40, np.nan, 60),
        row("Raw milk of goats", "Production", 100, 150, 120, "t"),
        row("Raw milk of sheep", "Milk Animals", 5, np.nan, 6),
        row("Raw milk of sheep", "Production", 10, 0, 10, "t"),
    ])
    commodities = ["Goats, dairy", "Goats, non-dairy", "Sheep, dairy", "Sheep, non-dairy", "Swine", "Horses", "Asses"]
    template = pd.DataFrame({"M49_Country_Code": "'004", "livestock_commodity": commodities})
    current = pd.DataFrame([row(c, "Stocks", 1, 1, 1) for c in commodities])
    prod = pd.DataFrame([dict(country="'004", commodity=c, year=y,
                             production_t=(150 if c == "Goats, dairy" else 10 if c == "Swine" else 0))
                         for c in commodities for y in [2015, 2020]])
    out = _build_inventory(environment, qcl, current, template, prod,
                           {"environment": "env", "qcl": "qcl", "current": "current"}).set_index("commodity")
    assert out.loc["Goats, dairy", "stock2020"] == 80
    assert out.loc["Goats, non-dairy", "stock2020"] == 120
    assert out.loc["Goats, dairy", "stock_share_source_year2020"] == 2019
    assert out.loc["Sheep, dairy", "stock2020"] == 0
    assert out.loc["Sheep, non-dairy", "stock2020"] == 25
    assert out.loc["Swine", "status"] == "stock_gap"
    assert out.loc["Horses", "status"] == "active"
    assert out.loc["Asses", "status"] == "stock_gap"
    assert pd.isna(out.loc["Asses", "stock2020"])
    assert out.loc["Goats, non-dairy", "parent_stock2020"] == 200
    assert out.loc["Goats, dairy", "raw_product_t2020"] == 150
    assert out.loc["Sheep, dairy", "species_activity_evidence"]
    assert not out.loc["Asses", "species_activity_evidence"]
    bad = qcl.copy()
    bad.loc[bad.Item.eq("Raw milk of goats") & bad.Element.eq("Milk Animals"), "Y2020"] = 201
    conflict = _build_inventory(environment, bad, current, template, prod,
                                {"environment": "env", "qcl": "qcl", "current": "current"}).set_index("commodity")
    assert pd.isna(conflict.loc["Goats, dairy", "stock2020"])
    assert pd.isna(conflict.loc["Goats, non-dairy", "stock2020"])
    try:
        _head_factor("LSU")
    except ValueError:
        pass
    else:
        raise AssertionError("LSU must never be accepted as head counts")
    return {"checks": 16, "passed": True}


if __name__ == "__main__":
    print(self_test())
