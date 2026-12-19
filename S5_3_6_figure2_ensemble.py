"""Refresh the 2080 AFOLU reference levels from public Scenario Compass and project SCI."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from S0_44_AR6_harmonize_baseyear import harmonize_sheet

PLATFORM = "scenariocompass"
RELEASE = "Scenario Ensemble|SCI 2026 (v2.0)"
CLIMATE = "Climate Category|SCI 2025 [Tier II]"
PREVIOUS = "Climate Category|AR6 [MAGICC v7.5.3]"
LEGACY = ["Legacy Mapping|AR6|Model Name", "Legacy Mapping|AR6|Scenario Name"]
META_KEYS = [RELEASE, CLIMATE, PREVIOUS, *LEGACY]
# Match the SI's C1+C2 / C3+C4 boundary with the official Tier II to AR6 crosswalk.
WARMING = {"GW0": "1.5°C", "GW1": "1.5°C", "GW2a": "1.5°C", "GW3a": "1.5°C",
           "GW2b": "2°C", "GW3b": "2°C", "GW4": "2°C"}
# These are the net AFOLU parents. Adding their Land children would count LUC twice.
GASES = {"Emissions|CO2|AFOLU": ("Mt CO2/yr", .001),
         "Emissions|CH4|AFOLU": ("Mt CH4/yr", 27.2e-3),
         "Emissions|N2O|AFOLU": ("kt N2O/yr", 273e-6)}
KEY = ["Model", "Scenario"]
SERIES = [*KEY, "Region", "Variable", "Unit"]
GT_FACTORS = {k: v[1] for k, v in GASES.items()}


def normalize_rescue(frame):
    # The October global workbook and project SCI use trailing .0 for this release.
    # Scope the alias to the eight RESCUE pathways, not other model revisions.
    mask = frame.Model.eq("REMIND-MAgPIE 3.2.0-4.8.0") & frame.Scenario.str.fullmatch(
        r"RESCUE-(?:End-of-Century|Peak)-Budget-(?:1150|500)(?:-with-OAE)?")
    frame.loc[mask, "Model"] = "REMIND-MAgPIE 3.2-4.8"


def check_global(path, data, meta, out):
    """Check that the online extract covers the submitted SCI global workbook."""
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    categories = book["meta"].values
    labels = pd.DataFrame(categories, columns=next(categories))[[*KEY, CLIMATE]].dropna()
    rows = book["data"].values
    fields = [str(c) for c in next(rows)]
    indices = [fields.index(c) for c in [*SERIES, "2080"]]
    observed = pd.DataFrame(([r[i] for i in indices] for r in rows
                             if r[indices[2]] == "World" and r[indices[3]] in GASES),
                            columns=[*SERIES, "release_value"]).dropna(subset=["release_value"])
    book.close()
    if labels.empty or observed.empty:
        raise ValueError("No Tier II categories or global 2080 AFOLU observations in SCI workbook")
    for frame in (observed, labels):
        normalize_rescue(frame)
    live = data.loc[data.year.eq(2080)].rename(columns=str.title)
    gas = observed.merge(live, on=SERIES, how="left", validate="one_to_one")
    climate = labels.merge(meta.loc[meta.key.eq(CLIMATE)].rename(columns=str.title),
                           on=KEY, how="left", validate="one_to_one")
    gas["changed"] = ~np.isclose(gas.release_value, gas.Value, rtol=1e-9, atol=1e-8)
    climate["changed"] = climate[CLIMATE].ne(climate.Value)
    gas.to_csv(out / "global_gas_check.csv", index=False)
    climate.to_csv(out / "global_category_check.csv", index=False)
    if gas.Value.isna().any() or climate.Value.isna().any():
        raise ValueError("SCI workbook contains unmatched data. Review global_*_check.csv before pooling.")
    return dict(gas_records=len(gas), revised_gas_records=int(gas.changed.sum()),
                categories=len(climate), revised_categories=int(climate.changed.sum()))


def download(folder):
    import ixmp4
    platform = ixmp4.Platform(PLATFORM)
    data = platform.iamc.tabulate(region="World", variable=list(GASES), run={"default_only": True})
    meta = platform.meta.tabulate(run={"default_only": True}, key__in=META_KEYS)
    if data.empty or meta.empty:
        raise ValueError("Empty Scenario Compass download")
    data.to_csv(folder / "fresh_gases.csv", index=False)
    meta.to_csv(folder / "sci_meta_2026.csv", index=False)
    (folder / "retrieved_utc.txt").write_text(datetime.now(timezone.utc).isoformat() + "\n")


def group_totals(rows):
    # Keep signed sinks. A 2080 zero in a nonzero time series is a valid observation.
    used = rows.dropna(subset=["Y2080", "label"]).copy()
    used["gt"] = used.Y2080 * used.Variable.map(GT_FACTORS)
    totals = used.groupby([*KEY, "label"], as_index=False).agg(
        emissions_gt=("gt", "sum"), gas_count=("Variable", "size"))
    totals["year"] = 2080
    return totals.rename(columns={"Model": "model", "Scenario": "scenario"})


def combine(data, meta, old, targets, out):
    run = ["model", "scenario", "version"]
    if (not data.region.eq("World").all() or not data.variable.isin(GASES).all()
            or data.duplicated([*run, "variable", "year"]).any()
            or not np.isfinite(data.value).all() or meta.duplicated([*run, "key"]).any()):
        raise ValueError("Expected unique global default-version AFOLU series and climate metadata")
    versions = pd.concat([data[run], meta[run]]).drop_duplicates()
    if versions.isna().any().any() or versions.duplicated(run[:2]).any():
        raise ValueError("Conflicting versions in Scenario Compass downloads")
    lookup = meta.pivot(index=run, columns="key", values="value").reset_index()
    if not set(LEGACY).issubset(lookup) or lookup[LEGACY].isna().sum(axis=1).eq(1).any():
        raise ValueError("Missing paired AR6 model/scenario mappings. Refresh the metadata with --download.")
    crosswalk = lookup.dropna(subset=LEGACY)[[*LEGACY, *run[:2]]]
    if crosswalk.duplicated(LEGACY).any():
        raise ValueError("Multiple current pathways share an AR6 identifier")
    latest = lookup.loc[lookup[CLIMATE].notna()].copy()
    if not latest[CLIMATE].isin([*WARMING, "GW5", "GW6", "GW7", "GW8"]).all():
        raise ValueError("Review newly introduced climate categories before pooling")
    latest["label"] = latest[CLIMATE].map(WARMING)
    latest["release_v2"] = latest[RELEASE].astype(str).str.lower().eq("true")
    latest = latest.rename(columns={"model": "Model", "scenario": "Scenario"})
    latest = latest.set_index(KEY)
    old = old.copy()
    normalize_rescue(old)
    # Map pairs before assigning climate groups or selecting a gas. An old name
    # can coexist with its replacement, even under a different warming group.
    original_count = len(old[KEY].drop_duplicates())
    old = old.merge(crosswalk, left_on=KEY, right_on=LEGACY, how="left", validate="many_to_one")
    renamed = old.model.notna() & (old.model.ne(old.Model) | old.scenario.ne(old.Scenario))
    changes = old.loc[renamed, [*KEY, "label", "model", "scenario"]].drop_duplicates()
    changes.rename(columns={"Model": "prior_model", "Scenario": "prior_scenario",
                            "label": "prior_label"}).to_csv(out / "identity_audit.csv", index=False)
    old.loc[renamed, KEY] = old.loc[renamed, run[:2]].to_numpy()
    old = old.assign(legacy_name=renamed).sort_values("legacy_name", ascending=False, kind="stable")
    old = old.drop(columns=[*LEGACY, *run[:2], "legacy_name"])
    historical = old[[*KEY, "label"]].drop_duplicates().set_index(KEY)
    conflicts = historical.index[historical.index.duplicated()].unique()
    if len(conflicts.difference(latest.index)):
        raise ValueError("A historical pathway has multiple groups and no current climate classification")
    historical = historical[~historical.index.duplicated(keep="last")]
    membership = historical.rename(columns={"label": "prior_label"}).join(
        latest[[CLIMATE, "label", "release_v2"]].rename(columns={"label": "updated_label"}), how="outer")
    # Reclassified pathways outside the two warming groups must not re-enter via an old record.
    membership["label"] = membership.updated_label.where(membership[CLIMATE].notna(), membership.prior_label)
    membership["group_source"] = np.where(membership[CLIMATE].notna(), "SCI Tier II", "project SCI")
    membership.to_csv(out / "membership.csv")
    data = data.loc[data.year.between(2010, 2100)].copy()
    data["year"] = "Y" + data.year.astype(str)
    data = data.rename(columns={k: k.title() for k in ("model", "scenario", "region", "unit", "variable")})
    current = data.pivot(index=SERIES, columns="year", values="value").reset_index()
    current.columns.name = None
    selected = membership.dropna(subset=["label"])[["label"]]
    current = current.merge(selected, on=KEY, how="inner")
    old = old.loc[old.Variable.isin(GASES) & old.Region.eq("World")].drop_duplicates(SERIES, keep="last")
    old = old.drop(columns="label").merge(selected, on=KEY, how="inner")
    units = {k: v[0] for k, v in GASES.items()}
    for frame in (current, old):
        if not frame.Unit.eq(frame.Variable.map(units)).all():
            raise ValueError("Unexpected units in AFOLU data")
    current = current[current.filter(regex=r"^Y\d{4}$").abs().gt(1e-12).any(axis=1)].reset_index(drop=True)
    old = old[old.filter(regex=r"^Y\d{4}$").abs().gt(1e-12).any(axis=1)]
    # All three historical gas anchors are available in the project's targets sheet.
    anchors = targets.loc[targets.Variable.isin(GASES) & targets.Region.eq("World")].copy()
    if (len(anchors) != 3 or set(anchors.Variable) != set(GASES)
            or not anchors.Unit.eq(anchors.Variable.map(units)).all()
            or not np.isfinite(anchors[["target_2010", "target_2020"]]).all().all()):
        raise ValueError("Expected a unique pair of historical anchors per AFOLU gas")
    adjusted, diagnostics = harmonize_sheet(current, anchors, 2010, 2020, 2100, "auto")
    diagnostics.to_csv(out / "harmonization.csv", index=False)
    cols = [*SERIES, "label", "Y2080"]
    # Replace a series once, use the project value for missing 2080 observations only.
    new = adjusted[cols].dropna(subset=["Y2080"]).assign(source="SCI live")
    previous = old[cols].dropna(subset=["Y2080"]).assign(source="project SCI")
    pooled = pd.concat([new, previous], ignore_index=True).drop_duplicates(SERIES, keep="first")
    pooled.to_csv(out / "selected_gases.csv", index=False)
    totals = group_totals(pooled)
    totals.to_csv(out / "merged_2080_ensemble.csv", index=False)
    complete = totals.loc[totals.gas_count.eq(len(GASES))]
    complete.to_csv(out / "complete_2080_ensemble.csv", index=False)
    by_gas = pooled.assign(gt=pooled.Y2080 * pooled.Variable.map(GT_FACTORS))
    contributions = by_gas.pivot(index=[*KEY, "label"], columns="Variable", values="gt")
    contributions = contributions.reindex(columns=list(GASES))
    contributions.to_csv(out / "afolu_gas_contributions_gt.csv")
    profile = contributions.dropna().groupby(level="label").mean()
    profile["net_afolu_gt"] = profile.sum(axis=1)
    profile["n"] = complete.groupby("label").size()
    profile.to_csv(out / "complete_gas_means_gt.csv")
    fresh = new.merge(latest[["release_v2"]], on=KEY, how="inner")
    rows = []
    for name, table in (("merged_all_gases", complete), ("merged", totals),
                        ("SCI_live_classified", group_totals(fresh)),
                        ("SCI_live_v2_flag", group_totals(fresh[fresh.release_v2])),
                        ("merged_unadjusted_live", group_totals(pd.concat([
                            current[cols].dropna(subset=["Y2080"]), previous]).drop_duplicates(SERIES)))):
        for label, group in table.groupby("label"):
            rows.append(dict(scope=name, label=label, year=2080, n=len(group), complete=int(group.gas_count.eq(3).sum()),
                             mean_gt=group.emissions_gt.mean(), median_gt=group.emissions_gt.median()))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "temperature_audit.csv", index=False)
    audit = dict(figure2_input="complete_2080_ensemble.csv", required_net_afolu_gases=list(GASES),
                 public_runs_with_gases=len(data[KEY].drop_duplicates()), classified=len(latest),
                 classified_in_release=int(latest.release_v2.sum()), previous=original_count,
                 ar6_mappings=len(crosswalk), renamed_pairs=len(changes), unique_previous=len(historical),
                 resolved_prior_conflicts=len(conflicts), complete_2080_totals=len(complete),
                 overlap=len(latest.index.intersection(historical.index)),
                 reclassified_outside=int((membership.prior_label.notna() & membership.label.isna()).sum()),
                 switched_group=int((membership.prior_label.notna() & membership.label.notna() &
                                     membership.prior_label.ne(membership.label)).sum()),
                 no_2080_total=len(selected)-len(totals), unique_selected=len(selected),
                 live_gas_rows=len(new), historical_gas_rows=len(previous),
                 duplicates_removed=len(new)+len(previous)-len(pooled), kept_gas_rows=len(pooled),
                 merged_2080_totals=len(totals), historical_only_categories=int(membership[CLIMATE].isna().sum()))
    print(summary.to_string(index=False))
    return audit


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--harmonized", type=Path, required=True, help="Project SCI_Database_harmonization.xlsx")
    ap.add_argument("--cache", type=Path, required=True, help="Directory containing the IIASA download")
    ap.add_argument("--sci-global", type=Path, help="Validate coverage of the SCI v2.0 World workbook")
    ap.add_argument("--download", action="store_true", help="Fetch current public data using ixmp4")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.download:
        args.cache.mkdir(parents=True, exist_ok=True)
        download(args.cache)
    gas_file = args.cache / "fresh_gases.csv"
    meta_file = args.cache / "sci_meta_2026.csv"
    old = []
    for sheet, label in [("1.5D", "1.5°C"), ("2D", "2°C")]:
        part = pd.read_excel(args.harmonized, sheet_name=sheet + "_harmonized")
        old.append(part.assign(label=label))
    targets = pd.read_excel(args.harmonized, sheet_name="1.5D_targets_final")
    data, meta = pd.read_csv(gas_file), pd.read_csv(meta_file, dtype={"value": str})
    if not set(LEGACY).issubset(meta.key.unique()):
        # The original 2026-12-19 extract contains climate keys only.
        meta_file = args.cache / "World_raw" / "world_meta.csv"
        if not meta_file.is_file():
            raise ValueError("Missing World_raw/world_meta.csv with AR6 legacy mappings. Use --download.")
        meta = pd.read_csv(meta_file, dtype={"value": str})
        meta = meta.loc[meta.key.isin(META_KEYS)]
    sources = [gas_file, meta_file, args.harmonized]
    checks = {}
    if args.sci_global:
        checks["global_workbook"] = check_global(args.sci_global, data, meta, out)
        sources.append(args.sci_global)
    audit = combine(data, meta, pd.concat(old), targets, out)
    audit.update(checks)
    audit.update(platform=PLATFORM, climate_key=CLIMATE,
                 retrieved_utc=(args.cache / "retrieved_utc.txt").read_text().strip(),
                 source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sources})
    (out / "ensemble_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
