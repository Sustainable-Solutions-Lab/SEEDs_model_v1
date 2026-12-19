"""Reconcile verified hen-egg unit gaps for the DMI preparation ledger only.

This module does not edit a source file or the main model.  A missing/zero
2020 mass is estimated from the country's reported egg count and its own
paired mass/count observation.  The reference egg mass is held constant;
the result is an estimate, not a newly observed 2020 production statistic.
"""
from __future__ import annotations

from pathlib import Path
import math
import re
import numpy as np
import pandas as pd


EGG_ITEM = "Hen eggs in shell, fresh"
EGG_ITEM_CODE = 1062
EGG_COMMODITY = "Chickens, layers"
SOURCE_REL = Path("input/Production_Trade/retired-unused-raw/Production_Crops_Livestock_E_All_Data_NOFLAG_2.csv")
SCL_REL = Path('input/Land/Feed_pasture/verified_20261020/supplemental/faostat_scl_utilization_2015_2020.csv')
KEY = ["M49_Country_Code", "commodity", "year"]


def _m49(value):
    if pd.isna(value):
        return None
    return "'" + str(int(float(str(value).strip().lstrip("'")))).zfill(3)


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return np.nan
    return result if math.isfinite(result) else np.nan


def _positive(value):
    value = _number(value)
    return math.isfinite(value) and value > 0


def _read_eggs(source: Path) -> pd.DataFrame:
    pieces = []
    for chunk in pd.read_csv(source, encoding="latin1", chunksize=100000):
        required = {"M49_Country_Code", "Item", "Item Code", "Element", "Unit"}
        if not required.issubset(chunk):
            raise ValueError(f"QCL source schema changed: missing {required-set(chunk)}")
        # Both name and code are required: Eggs Primary and eggs of other birds
        # must not enter the chicken-egg account.
        selected = chunk.loc[
            chunk.Item.eq(EGG_ITEM)
            & pd.to_numeric(chunk["Item Code"], errors="coerce").eq(EGG_ITEM_CODE)
            & chunk.Element.eq("Production")
            & chunk.Unit.isin(["t", "1000 No"])
        ].copy()
        selected["source_csv_row"] = selected.index + 2  # header is row 1
        pieces.append(selected)
    eggs = pd.concat(pieces, ignore_index=True)
    eggs["M49_Country_Code"] = eggs.M49_Country_Code.map(_m49)
    if eggs.duplicated(["M49_Country_Code", "Unit"]).any():
        raise ValueError("Ambiguous hen-egg source rows by country/unit; do not sum duplicates")
    return eggs


def _reconcile(prod: pd.DataFrame, eggs: pd.DataFrame, source_name: str):
    """Pure reconciliation, separated from file reading for targeted tests."""
    result = prod.copy()
    if not set(KEY + ["production_t"]).issubset(result):
        raise ValueError("Model production schema lacks country/commodity/year/production_t")
    result["M49_Country_Code"] = result.M49_Country_Code.map(_m49)
    result["year"] = pd.to_numeric(result.year, errors="raise").astype(int)
    if result.duplicated(KEY).any():
        raise ValueError("Model production keys must be unique")
    if "model_original_production_t" in result:
        raise ValueError("Pass the original model production, not an already reconciled table")
    result["model_original_production_t"] = result.production_t
    result["production_reconciliation_method"] = "unchanged"
    result["production_reconciliation_gate"] = "not_required"
    result["production_reconciliation_source"] = ""
    result["production_mass_reference_year"] = np.nan
    eggs = eggs.copy()
    eggs["M49_Country_Code"] = eggs.M49_Country_Code.map(_m49)
    if eggs.duplicated(["M49_Country_Code", "Unit"]).any():
        raise ValueError("Ambiguous hen-egg source rows by country/unit")
    years = sorted(int(c[1:]) for c in eggs if re.fullmatch(r"Y\d{4}", str(c)) and int(c[1:]) <= 2020)
    indexed = eggs.set_index(["M49_Country_Code", "Unit"])
    audits = []
    # GLEAM Chicken/Eggs is a hen-egg product.  Positive model values may
    # instead be Eggs Primary, an aggregate that includes other birds.
    # Reconcile every supplied reference year, not just the 2020 unit gaps.
    for index, row in result[result.commodity.eq(EGG_COMMODITY)].iterrows():
        original = _number(row.production_t)
        if not _positive(original):
            continue
        country, year = row.M49_Country_Code, int(row.year)
        mass = indexed.loc[(country, "t")] if (country, "t") in indexed.index else None
        count = indexed.loc[(country, "1000 No")] if (country, "1000 No") in indexed.index else None
        raw_mass = _number(mass.get(f"Y{year}")) if mass is not None else np.nan
        raw_count = _number(count.get(f"Y{year}")) if count is not None else np.nan
        source_ref = f"{source_name}:mass_row={int(mass.source_csv_row)}:Y{year}" if mass is not None else source_name
        scope_record = dict(
            M49_Country_Code=country, commodity=EGG_COMMODITY, year=year,
            action="align_hen_only_product_scope",
            model_original_production_t=original, corrected_production_t=original,
            source_file=source_name, source_item=EGG_ITEM, source_item_code=EGG_ITEM_CODE,
            source_element="Production", source_mass_unit="t",
            source_mass_row=int(mass.source_csv_row) if mass is not None else np.nan,
            source_mass_column=f"Y{year}", raw_same_year_hen_mass_t=raw_mass,
            status="scope_unverified_no_same_year_hen_mass", gate="scope_unverified", applied=False,
            assumption="Hen eggs must match GLEAM Chicken/Eggs; other bird eggs require their own product account.",
        )
        if not math.isfinite(raw_mass) or raw_mass < 0:
            # Retain a positive model estimate; absent evidence is not zero.
            result.loc[index, "production_reconciliation_gate"] = "scope_unverified"
            result.loc[index, "production_reconciliation_method"] = "positive_model_mass_retained_hen_scope_unverified"
            audits.append(scope_record)
        elif raw_mass == 0 and _positive(raw_count):
            scope_record.update(status="zero_hen_mass_conflicts_with_positive_hen_count",
                gate="scope_unverified_mass_count_conflict")
            result.loc[index, "production_reconciliation_gate"] = scope_record["gate"]
            audits.append(scope_record)
        elif not math.isclose(original, raw_mass, rel_tol=1e-12, abs_tol=1e-9):
            result.loc[index, "production_t"] = raw_mass
            result.loc[index, "production_reconciliation_method"] = "same_year_reported_hen_mass_item_1062_scope_correction"
            result.loc[index, "production_reconciliation_gate"] = "requires_main_model_production_input_sync"
            result.loc[index, "production_reconciliation_source"] = source_ref
            result.loc[index, "production_mass_reference_year"] = year
            scope_record.update(corrected_production_t=raw_mass,
                status="same_year_hen_only_scope_corrected", gate="requires_main_model_production_input_sync",
                applied=True, formula=f"reported_Y{year}_mass_t_for_hen_eggs_item_1062")
            audits.append(scope_record)
        else:
            result.loc[index, "production_reconciliation_method"] = "same_year_hen_scope_verified_item_1062"
            result.loc[index, "production_reconciliation_source"] = source_ref
            result.loc[index, "production_mass_reference_year"] = year
    candidates = result[result.commodity.eq(EGG_COMMODITY) & result.year.eq(2020)]
    for index, row in candidates.iterrows():
        if _positive(row.model_original_production_t):
            continue  # Positive rows were handled in the separate scope pass.
        original = _number(row.production_t)
        if _positive(original):
            continue
        if math.isfinite(original) and original < 0:
            raise ValueError("Negative model egg production")
        country = row.M49_Country_Code
        mass = indexed.loc[(country, "t")] if (country, "t") in indexed.index else None
        count = indexed.loc[(country, "1000 No")] if (country, "1000 No") in indexed.index else None
        raw_mass = _number(mass.get("Y2020")) if mass is not None else np.nan
        raw_count = _number(count.get("Y2020")) if count is not None else np.nan
        record = dict(
            M49_Country_Code=country, commodity=EGG_COMMODITY, year=2020,
            action="reconcile_2020_hen_egg_mass",
            model_original_production_t=original, corrected_production_t=original,
            source_file=source_name, source_item=EGG_ITEM, source_item_code=EGG_ITEM_CODE,
            source_element="Production", source_mass_unit="t", source_count_unit="1000 No",
            source_mass_row=int(mass.source_csv_row) if mass is not None else np.nan,
            source_count_row=int(count.source_csv_row) if count is not None else np.nan,
            source_mass_column="Y2020", source_count_column="Y2020",
            raw_t_2020=raw_mass, raw_count_1000_2020=raw_count,
            mass_reference_year=np.nan, reference_mass_t=np.nan,
            reference_count_1000=np.nan, implied_egg_mass_g=np.nan,
            count_growth_factor=np.nan, formula="", status="unresolved",
            gate="needs_hen_egg_production_reconciliation", applied=False,
            assumption="Within-country mean hen-egg mass is constant from the reference year to 2020.",
        )
        if _positive(raw_mass):
            # This is a different, unreviewed mapping discrepancy, not a unit
            # gap.  Preserve it for the main-model input audit.
            record.update(status="positive_raw_mass_conflicts_with_model", gate="needs_main_model_production_mapping_review")
        elif not _positive(raw_count):
            record.update(status="no_positive_2020_hen_egg_count")
            if raw_mass == 0 and raw_count == 0:
                record.update(status="reported_zero_mass_and_count", gate="not_required")
        elif mass is None:
            record.update(status="no_country_hen_egg_mass_series")
        else:
            paired = [y for y in years if _positive(mass.get(f"Y{y}")) and _positive(count.get(f"Y{y}"))]
            ref = 2015 if 2015 in paired else (max(paired) if paired else None)
            if ref is None:
                record.update(status="no_valid_same_country_paired_mass_count_year")
            else:
                ref_mass = float(mass[f"Y{ref}"])
                ref_count = float(count[f"Y{ref}"])
                growth = raw_count / ref_count
                estimate = ref_mass * growth
                if not _positive(estimate):
                    raise ValueError("Nonpositive/nonfinite estimated hen-egg production")
                source_ref = f"{source_name}:mass_row={int(mass.source_csv_row)},count_row={int(count.source_csv_row)}:Y{ref},Y2020"
                method = "same_country_hen_egg_count_times_reference_egg_mass"
                gate = "requires_main_model_production_input_sync"
                result.loc[index, "production_t"] = estimate
                result.loc[index, "production_reconciliation_method"] = method
                result.loc[index, "production_reconciliation_gate"] = gate
                result.loc[index, "production_reconciliation_source"] = source_ref
                result.loc[index, "production_mass_reference_year"] = ref
                record.update(
                    corrected_production_t=estimate, mass_reference_year=ref,
                    reference_mass_t=ref_mass, reference_count_1000=ref_count,
                    implied_egg_mass_g=1000.0 * ref_mass / ref_count,
                    count_growth_factor=growth,
                    formula="mass_t_reference * count_1000_2020 / count_1000_reference",
                    status="estimated_2020_hen_egg_mass", gate=gate, applied=True,
                    reference_selection="2015_paired_observation" if ref == 2015 else "nearest_valid_paired_year_at_or_before_2020",
                    raw_zero_count_conflict=bool(raw_mass == 0 and raw_count > 0),
                )
                # Keep the growth-reference year on the same hen-only basis.
                # The model may have selected Eggs Primary, which also includes
                # other birds. This updates the candidate ledger only.
                paired_2015 = _number(mass.get("Y2015"))
                if _positive(paired_2015):
                    old_rows = result.index[result.M49_Country_Code.eq(country)
                        & result.commodity.eq(EGG_COMMODITY) & result.year.eq(2015)]
                    if len(old_rows) != 1:
                        raise ValueError(f"Expected one paired 2015 model egg reference for {country}")
                    old_index = old_rows[0]
                    old_value = _number(result.loc[old_index, "production_t"])
                    record["paired_2015_model_original_t"] = old_value
                    record["paired_2015_candidate_t"] = paired_2015
                    if not math.isfinite(old_value) or not math.isclose(old_value, paired_2015, rel_tol=1e-12, abs_tol=1e-9):
                        result.loc[old_index, "production_t"] = paired_2015
                        result.loc[old_index, "production_reconciliation_method"] = "paired_reference_hen_egg_mass_same_item_1062"
                        result.loc[old_index, "production_reconciliation_gate"] = gate
                        result.loc[old_index, "production_reconciliation_source"] = f"{source_name}:mass_row={int(mass.source_csv_row)}:Y2015"
                        result.loc[old_index, "production_mass_reference_year"] = 2015
                        audits.append(dict(
                            M49_Country_Code=country, commodity=EGG_COMMODITY, year=2015,
                            action="align_paired_2015_hen_only_reference",
                            model_original_production_t=old_value, corrected_production_t=paired_2015,
                            source_file=source_name, source_item=EGG_ITEM, source_item_code=EGG_ITEM_CODE,
                            source_element="Production", source_mass_unit="t",
                            source_mass_row=int(mass.source_csv_row), source_mass_column="Y2015",
                            mass_reference_year=2015, reference_mass_t=paired_2015,
                            formula="reported_2015_mass_t_for_hen_eggs_item_1062",
                            status="paired_2015_hen_only_reference_corrected", gate=gate, applied=True,
                            assumption="Use hen eggs rather than an aggregate that includes eggs of other birds.",
                        ))
        if not record["applied"]:
            result.loc[index, "production_reconciliation_gate"] = record["gate"]
        audits.append(record)
    return result, pd.DataFrame(audits)


def reconcile_scl_gaps(result, audit, scl, source_name):
    """Recover unresolved hen-only mass from the same-year SCL production item.

    SCL flags are preserved: a reported estimate is not relabelled an observed
    quantity. Existing positive QCL mass and documented inactive rows retain
    priority. Other birds, liquid/dried eggs and aggregate Eggs Primary are
    excluded by both item name and code.
    """
    result,audit=result.copy(),audit.copy()
    selected=scl[scl['Item Code'].eq(EGG_ITEM_CODE) & scl.Item.eq(EGG_ITEM) &
                 scl.Element.eq('Production') & scl.Unit.eq('t') & scl.Year.eq(2020)].copy()
    selected['M49_Country_Code']=selected.M49_Country_Code.map(_m49)
    if selected.M49_Country_Code.duplicated().any():
        raise ValueError('Duplicate same-country SCL hen-egg production records')
    selected=selected.set_index('M49_Country_Code')
    pending=result.commodity.eq(EGG_COMMODITY)&result.year.eq(2020)&\
        result.production_reconciliation_gate.eq('needs_hen_egg_production_reconciliation')
    for index,row in result[pending].iterrows():
        country=row.M49_Country_Code
        if country not in selected.index:continue
        source=selected.loc[country]
        mass=_number(source.Value)
        if not _positive(mass):continue
        if _positive(row.production_t):raise ValueError('SCL fallback must not replace positive reconciled mass')
        flag=str(source.get('Flag',''))
        source_ref=f'{source_name}:source_row={source.source_row}:item=1062:element=5510:year=2020:unit=t:flag={flag}'
        method='same_year_SCL_hen_mass_item_1062_with_source_flag'
        gate='requires_main_model_production_input_sync'
        result.loc[index,'production_t']=mass
        result.loc[index,'production_reconciliation_method']=method
        result.loc[index,'production_reconciliation_gate']=gate
        result.loc[index,'production_reconciliation_source']=source_ref
        result.loc[index,'production_mass_reference_year']=2020
        match=audit.M49_Country_Code.eq(country)&audit.commodity.eq(EGG_COMMODITY)&audit.year.eq(2020)
        if int(match.sum())!=1:raise ValueError('Expected one unresolved egg audit record')
        at=audit.index[match][0]
        audit.loc[at,'previous_source_file']=audit.loc[at,'source_file']
        audit.loc[at,'previous_status']=audit.loc[at,'status']
        for field,value in dict(corrected_production_t=mass,source_file=source_name,
            source_mass_row=source.source_row,source_mass_column='Value',mass_reference_year=2020,
            source_flag=flag,source_note=str(source.get('Note','')),
            status='same_year_SCL_hen_mass_recovered',gate=gate,applied=True,
            formula='SCL item 1062 Production tonnes; no all-bird egg substitution',
            assumption='Source estimate/unofficial flag retained; not a new observation or count-based estimate').items():
            audit.loc[at,field]=value
    return result,audit


def reconcile_production(code: Path, prod: pd.DataFrame):
    """Return (corrected production, audit), without writing any source/model file."""
    source = Path(code) / SOURCE_REL
    result,audit=_reconcile(prod, _read_eggs(source), str(source))
    scl=Path(code)/SCL_REL
    if scl.is_file():
        result,audit=reconcile_scl_gaps(result,audit,pd.read_csv(scl,low_memory=False),str(scl))
    return result,audit
