"""Prepare Figure 2 reference levels and traceable scenario annotations."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from figure2_data import PANELS, accounts, intensity_changes
from model_run_status import scientific_solver_rejection, validate_run_for_resume

# Panel assignments follow the draft. The coordinates must come from data.
# Supplementary Table 2 identifies land protection as S5, not S6.
STUDY = {
    "S1": ("b", "Reference"), "S2": ("d", "Sustainable demand"),
    "S3": ("e", "Productivity"), "S4": ("e", "Management"),
    "S5": ("h", "Land protection"), "S6": ("a", "High bioenergy"), "S7": ("g", "Combination"),
}
AR6 = {
    "SSP1-2.6 [MAgPIE]": ("d", "REMIND-MAgPIE 1.5", "SSP1-26"),
    "SSP2 Baseline [IMAGE]": ("e", "IMAGE 3.0.1", "SSP2-Baseline"),
    "SSP1-1.9 [GCAM]": ("g", "GCAM 4.2", "SSP1-19"),
    "SSP1-2.6 [GCAM]": ("h", "GCAM 4.2", "SSP1-26"),
    "SSP1-2.6 [IMAGE]": ("h", "IMAGE 3.0.1", "SSP1-26"),
}
# S5_3_6, 2026-12-19. Net AFOLU including land-use change, all three gases required.
DEFAULTS = {"1.5°C": 1.9444354706692237, "2°C": 2.1353190249238225, "RCP4.5": 14.5, "RCP8.5": 29.5}
POOLED_COUNTS = {"1.5°C": 275, "2°C": 630}


def ensemble_means(data):
    keys = ["label", "model", "scenario"]
    if (data.empty or data[keys].isna().any().any() or data.duplicated(keys).any()
            or not data.year.eq(2080).all() or not data.label.isin(DEFAULTS).all()
            or not np.isfinite(data.emissions_gt).all()):
        raise ValueError("Require unique labelled 2080 model/scenario totals in Gt CO2-eq/yr")
    temperature = data.label.isin(POOLED_COUNTS)
    if temperature.any():
        if "gas_count" not in data or not data.loc[temperature, "gas_count"].isin([1, 2, 3]).all():
            raise ValueError("Temperature pathways require gas_count for AFOLU CO2, CH4 and N2O")
        if data.loc[temperature].duplicated(["model", "scenario"]).any():
            raise ValueError("A temperature pathway cannot belong to two warming groups")
        complete = data.loc[~temperature | data.gas_count.eq(3)]
        if set(complete.label) != set(data.label):
            raise ValueError("No complete three-gas AFOLU pathway for a requested temperature group")
        data = complete
    return data.groupby("label").emissions_gt.agg(["mean", "count"])


def read_sci(path, out):
    """Use the final harmonized sheets and audit the existing summary separately."""
    series, checks, gaps = [], [], []
    for group, label in (("1.5D", "1.5°C"), ("2D", "2°C")):
        raw = pd.read_excel(path, sheet_name=group + "_harmonized")
        world = raw.loc[raw.Region.eq("World")]
        factors = {"Emissions|CO2|AFOLU": ("Mt CO2/yr", 1e-3),
                   "Emissions|CH4|AFOLU": ("Mt CH4/yr", 27.2e-3),
                   "Emissions|N2O|AFOLU": ("kt N2O/yr", 273e-6)}
        subset = world.loc[world.Variable.isin(factors)].copy()
        if not subset.Unit.eq(subset.Variable.map({k: v[0] for k, v in factors.items()})).all():
            raise ValueError(f"Unexpected AFOLU gas units in {group}")
        # The project's SP_M1b preparer assigns rows[var] in sheet order.
        # Preserve all conflicting records for audit and reproduce its last-row selection.
        keys = ["Model", "Scenario", "Variable"]
        duplicates = subset.duplicated(keys, keep=False)
        subset.assign(selected=~subset.duplicated(keys, keep="last")).loc[duplicates].to_csv(
            out / f"{group}_duplicate_series.csv", index=False)
        if duplicates.any():
            print(f"[Figure 2] {group}: {duplicates.sum()} rows in repeated series, see duplicate audit")
        subset = subset.drop_duplicates(keys, keep="last")
        years = subset.filter(regex=r"^Y\d{4}$")
        subset = subset.loc[years.abs().gt(1e-12).any(axis=1)]
        gas = subset.pivot(index=["Model", "Scenario"], columns="Variable", values="Y2080")
        gas = gas.reindex(columns=list(factors)).mul([v[1] for v in factors.values()])
        # SI text 1 uses the available gas series for total land-related emissions.
        amounts = gas.sum(axis=1, min_count=1).dropna().rename("emissions_gt").to_frame()
        amounts["gas_count"] = gas.count(axis=1)
        amounts = amounts.reset_index().rename(columns={"Model": "model", "Scenario": "scenario"})
        amounts["label"], amounts["year"] = label, 2080
        series.append(amounts)
        summary = pd.read_excel(path, sheet_name=group + "_summary_amount")
        reported = summary.loc[summary.Variable.eq("Emissions|CO2eq|AFOLU") & summary.Stat.eq("average")
                               & summary.Unit.eq("Mt CO2eq/yr") & summary.Region.eq("World"), "Y2080"].item() / 1000
        checks.append(dict(label=label, pathways=len(world[["Model", "Scenario"]].drop_duplicates()),
                           with_total=len(amounts), all_gases=int(amounts.gas_count.eq(3).sum()),
                           mean_gt=amounts.emissions_gt.mean(), workbook_gt=reported, updated_merged_gt=DEFAULTS[label]))
        for key, (panel, model, scenario) in AR6.items():
            if (scenario == "SSP1-19") != (group == "1.5D"):
                continue
            variables = set(world.loc[world.Model.eq(model) & world.Scenario.eq(scenario), "Variable"])
            required = {"Food Demand", "Population", "Land Cover|Cropland", "Land Cover|Pasture",
                        "Emissions|CH4|AFOLU|Agriculture", "Emissions|N2O|AFOLU|Agriculture"}
            gaps.append(dict(label=key, panel=panel, model=model, scenario=scenario, found=bool(variables),
                             missing=" | ".join(sorted(required - variables))))
    combined = pd.concat(series, ignore_index=True)
    ensemble_means(combined)
    combined.to_csv(out / "sci_2080_ensemble.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "sci_2080_audit.csv", index=False)
    pd.DataFrame(gaps).to_csv(out / "ar6_coverage.csv", index=False)
    print(pd.DataFrame(checks).to_string(index=False))


def ar6_food_energy(path, out):
    """Convert all available World pathways, then extract the five named cases."""
    chosen = {(v[1], v[2]): (k, v[0]) for k, v in AR6.items()}
    variables = {
        "Food Demand": "kcal/cap/day", "Population": "million", "Food Energy Supply": "EJ/yr",
        "Land Cover|Cropland": "million ha", "Land Cover|Pasture": "million ha",
    }
    units = {"CH4": ("Mt CH4/yr", .0272), "N2O": ("kt N2O/yr", .000273), "CO2": ("Mt CO2/yr", .001)}
    for gas, (unit, _) in units.items():
        for suffix in ("", "|Agriculture"):
            variables[f"Emissions|{gas}|AFOLU{suffix}"] = unit
    keys = ["Model", "Scenario", "Region", "Variable", "Unit", "2020", "2080"]
    blocks = []
    for d in pd.read_csv(path, usecols=keys, chunksize=50000):
        blocks.append(d.loc[d.Region.eq("World") & d.Variable.isin(variables)])
    data = pd.concat(blocks)
    if (data.duplicated(["Model", "Scenario", "Variable"]).any()
            or not data.Unit.eq(data.Variable.map(variables)).all()):
        raise ValueError("Duplicate or unexpected units in the AR6 World extract")
    pairs = ["Model", "Scenario"]
    world = data.pivot(index=pairs, columns="Variable", values=["2020", "2080"])
    available = data.dropna(subset=["2020", "2080"]).groupby(pairs).Variable.agg(set)
    required = {"Land Cover|Cropland", "Land Cover|Pasture", "Emissions|CH4|AFOLU|Agriculture",
                "Emissions|N2O|AFOLU|Agriculture", *[f"Emissions|{g}|AFOLU" for g in units]}
    result = pd.DataFrame(index=world.index)
    result["food_basis"] = "human_food_kcal"
    energy = {}
    for year in ("2020", "2080"):
        v = world[year].reindex(columns=list(variables))
        demand = v["Food Demand"] * v["Population"] * 1e6 * 365
        supply = v["Food Energy Supply"] * 1e18 / 4184
        energy[year] = pd.DataFrame({"demand": demand, "supply": supply, "population": v["Population"]})
        result[f"reported_kcal_cap_day_{year}"] = v["Food Demand"]
        result[f"reported_energy_ej_{year}"] = v["Food Energy Supply"]
        result[f"land_{year}_ha"] = (v["Land Cover|Cropland"] + v["Land Cover|Pasture"]) * 1e6
        ag = sum(v[f"Emissions|{g}|AFOLU|Agriculture"] * units[g][1] for g in ("CH4", "N2O"))
        result[f"ag_{year}_gt"] = ag + v["Emissions|CO2|AFOLU|Agriculture"].fillna(0) * .001
        if year == "2080":
            result["emissions_gt"] = sum(v[f"Emissions|{g}|AFOLU"] * f for g, (_, f) in units.items())
    demand_pair = energy["2020"].demand.gt(0) & energy["2080"].demand.gt(0)
    supply_pair = energy["2020"].supply.gt(0) & energy["2080"].supply.gt(0)
    # Some World per-capita series are inconsistent with the reported global energy flux.
    # Prefer the global flux and use a single source for both endpoints.
    result["conversion"] = np.select(
        [supply_pair, demand_pair], ["EJ/yr x 1e18 / 4184 J/kcal", "kcal/cap/day x population (million) x 365000000"],
        default="unavailable")
    for year, series in energy.items():
        energy_total = series.supply.where(supply_pair, series.demand.where(demand_pair))
        result[f"food_{year}_kcal"] = energy_total
        result[f"implied_kcal_cap_day_{year}"] = energy_total / (series.population.where(series.population.gt(0)) * 365e6)
    result["review_per_capita"] = result[["implied_kcal_cap_day_2020", "implied_kcal_cap_day_2080"]].gt(10000).any(axis=1)
    result["x_pct"], result["y_pct"] = intensity_changes(
        result.ag_2080_gt, result.land_2080_ha, result.food_2080_kcal,
        result.ag_2020_gt.where(result.ag_2020_gt.abs().gt(1e-12)),
        result.land_2020_ha.where(result.land_2020_ha.gt(0)), result.food_2020_kcal)
    result.index.names = ["model", "scenario"]
    result.to_csv(out / "ar6_world_energy.csv")
    coverage = result.groupby("conversion").agg(
        pathways=("food_basis", "size"), with_y=("y_pct", "count"), with_x=("x_pct", "count"),
        review_per_capita=("review_per_capita", "sum"))
    coverage.to_csv(out / "ar6_energy_coverage.csv")
    rows = []
    for (model, scenario), (label, panel) in chosen.items():
        pair = model, scenario
        row = result.loc[pair].to_dict() if pair in result.index else {"conversion": "unavailable"}
        gaps = sorted(required - available.get(pair, set()))
        if row["conversion"] == "unavailable":
            gaps.append("Food Demand and Population, or Food Energy Supply")
        rows.append(dict(label=label, panel=panel, model=model, scenario=scenario, **row,
                         source=f"{path.name} / World / {model} / {scenario}", missing=" | ".join(gaps)))
    audit = pd.DataFrame(rows).reindex(columns=["label", "panel", "model", "scenario", *result.columns, "source", "missing"])
    audit.to_csv(out / "ar6_energy_audit.csv", index=False)
    accepted = audit[audit.missing.eq("") & np.isfinite(audit[["x_pct", "y_pct", "emissions_gt"]]).all(axis=1)]
    accepted.to_csv(out / "ar6_points.csv", index=False)
    print(f"[Figure 2] AR6 energy pairs={audit.food_2080_kcal.notna().sum()}, complete markers={len(accepted)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--harmonized", type=Path, help="SCI_Database_harmonization.xlsx")
    parser.add_argument("--study-runs", type=Path, help="Reviewed mapping of paper labels to full SEEDS outputs")
    parser.add_argument("--ar6-world", type=Path, help="AR6 World v1.1 CSV, raw year columns")
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if args.ar6_world:
        ar6_food_energy(args.ar6_world, out)
    if args.harmonized:
        read_sci(args.harmonized, out)
    template = [dict(label=k, panel=v[0], name=v[1], path="") for k, v in STUDY.items()]
    pd.DataFrame(template).to_csv(out / "study_runs_template.csv", index=False)
    points = [dict(label=k, panel=v[0], x_pct=np.nan, y_pct=np.nan, emissions_gt=np.nan, food_basis="human_food_kcal", source="")
              for k, v in {**STUDY, **AR6}.items()]
    pd.DataFrame(points).to_csv(out / "points_template.csv", index=False)
    if args.study_runs:
        mapping = pd.read_csv(args.study_runs).dropna(subset=["path"])
        if (mapping.empty or mapping.label.duplicated().any() or mapping.path.duplicated().any()
                or not mapping.label.isin(STUDY).all() or not mapping.panel.isin(PANELS).all()):
            raise ValueError("Expected a unique reviewed mapping of S1-S7 to runs and panels")
        rows = []
        for row in mapping.itertuples():
            directory = args.study_runs.parent / row.path
            status = validate_run_for_resume(directory)
            if not status.allowed:
                raise ValueError(f"{directory}: {status.reason}")
            issue = scientific_solver_rejection(status.payload, expected_form="constant_elasticity",
                                                 require_current_audit=True)
            if issue:
                raise ValueError(f"{directory}: {issue}")
            result = accounts(directory, status.run_id)
            rows.append(dict(label=row.label, panel=row.panel, source=f"{directory}#{status.run_id}", **result))
        pd.DataFrame(rows).to_csv(out / "study_points.csv", index=False)


if __name__ == "__main__":
    main()
