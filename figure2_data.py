"""Experimental design and physical accounts for the 2080 Figure 2 panels."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

PANELS = dict(zip("abcdefghi", product((-30, 0, 30), (1, 13, 25))))
DEFAULT_SEED = 2080
DEFAULT_SAMPLES = 3712
# Draw the same controls in all nine panels for paired contrasts. Keep the
# deterministic checks separate from the uniform sample in every export.
ANCHORS = [(0, 0)] + [xy for xy in product((-60, 0, 60), repeat=2) if xy != (0, 0)]


def design(samples: int, seed: int) -> pd.DataFrame:
    if samples < 0 or seed < 0:
        raise ValueError("Samples per panel and seed must be nonnegative")
    draws = np.random.default_rng(seed).uniform(-60, 60, size=(samples, 2))
    xy = np.vstack((ANCHORS, draws))
    rows = []
    for i, (x, y) in enumerate(xy):
        for panel, (forest, diet) in PANELS.items():
            rows.append((f"F2_{panel}_{i:06d}", panel, forest, diet, i,
                         "anchor" if i < len(ANCHORS) else "uniform", x, y,
                         100 * (1 / (1 + y / 100) - 1)))
    return pd.DataFrame(rows, columns=[
        "scenario_id", "panel", "forest_target_pct", "diet_target_pct", "draw",
        "kind", "ef_control_pct", "land_control_pct", "yield_change_pct",
    ])


def intensity_changes(ag, land, food, ag0, land0, food0):
    """Both axes are ratios of global sums, relative to 2020."""
    return (100 * ((ag / food) / (ag0 / food0) - 1),
            100 * ((land / food) / (land0 / food0) - 1))


def accounts(directory: Path, run_id: str) -> dict:
    """A is annual human food energy in kcal, excluding feed, fuels and other uses."""
    ds, emis = directory / "DS", directory / "Emis"
    years = [2020, 2080]
    crop, pasture, forest = (f"{c}_area_ha_luc_actual" for c in ("cropland", "pasture", "forest"))
    cols = [crop, pasture, forest, "total_emissions", "energy_total_kcal"]
    countries = pd.read_csv(ds / "country_year_summary.csv",
                            usecols=["M49_Country_Code", "year", *cols])
    countries = countries[countries.year.isin(years)]
    if (countries.duplicated(["year", "M49_Country_Code"]).any()
            or not np.isfinite(countries[cols]).all().all()
            or countries.groupby("M49_Country_Code").size().ne(2).any()):
        raise ValueError("Incomplete or duplicate country accounts for 2020 and 2080")
    totals = countries.groupby("year")[cols].sum().loc[years]
    land = totals[crop] + totals[pasture]
    output = totals.energy_total_kcal
    nutrition = pd.read_csv(ds / "nutrition_per_capita.csv", usecols=["year", "energy_total_kcal"])
    kcal = nutrition.groupby("year").energy_total_kcal.sum(min_count=1).loc[years]
    if not np.allclose(output, kcal, rtol=1e-7):
        raise ValueError("Nutrition and country food energy totals differ")

    # Fast detail identifies the process boundaries. The two levels must both
    # come from the full report, whose historical totals include all processes.
    detail = pd.read_csv(emis / "emissions_fast_global_detail.csv")
    detail = detail[(detail.year == 2080) & detail.row_type.eq("co2eq_summary")]
    if detail.empty or not detail.run_id.eq(run_id).all():
        raise ValueError("Missing or stale 2080 emissions detail")
    luc = set(detail.loc[detail.source_module.eq("LUC"), "Process"])
    all_fluxes = pd.read_csv(emis / "emissions_summary_By_Country_Process.csv",
                             usecols=["Region_label_new", "Process", "GHG", "Y2020", "Y2080"])
    flux = all_fluxes[all_fluxes.Region_label_new.eq("Global") & all_fluxes.GHG.eq("CO2eq")]
    if (not luc or flux.empty or flux.Process.duplicated().any()
            or not flux.Process.isin(detail.Process).all()
            or not np.isfinite(flux[["Y2020", "Y2080"]]).all().all()):
        raise ValueError("Incomplete global emissions or unclassified processes")
    values = flux[["Y2020", "Y2080"]]
    total = values.sum().to_numpy() / 1e6
    ag = values.loc[~flux.Process.isin(luc)].sum().to_numpy() / 1e6
    if (not np.allclose(total, totals.total_emissions / 1e6, rtol=1e-7)
            or not np.isclose(total[1], detail.co2eq_kt.sum() / 1e6, rtol=1e-7)):
        raise ValueError("Global and country AFOLU totals do not reconcile")
    if min(*output, *land, *totals[forest], ag[0]) <= 0:
        raise ValueError("Nonpositive PALE denominator or reference")
    diet = pd.read_csv(directory / "Diagnostics" / "realized_ruminant_intake_share.csv")
    world = diet.loc[diet.scope.eq("global_summary") & diet.year.eq(2080)]
    if not np.isclose(output[2080], world.demand_kcal.item(), rtol=1e-7):
        raise ValueError("Human food energy differs from the 2080 global demand audit")
    share = world.realized_ruminant_share_kcal.item()
    if not 0 <= share <= 1:
        raise ValueError("Invalid global ruminant caloric share")
    x, y = intensity_changes(ag[1], land[2080], output[2080], ag[0], land[2020], output[2020])
    return dict(x_pct=x, y_pct=y, emissions_gt=total[1], current_gt=total[0],
                food_2020_kcal=output[2020], food_2080_kcal=output[2080], food_basis="human_food_kcal",
                ag_2020_gt=ag[0], ag_2080_gt=ag[1], luc_2080_gt=total[1] - ag[1],
                land_2020_ha=land[2020], land_2080_ha=land[2080],
                forest_2020_ha=totals.at[2020, forest], forest_2080_ha=totals.at[2080, forest],
                forest_actual_pct=100 * (totals.at[2080, forest] / totals.at[2020, forest] - 1),
                diet_actual_pct=100 * share)


def diet_diagnostics(base: Path, paths, plant_cap: float) -> pd.DataFrame:
    """Rebuild the three policies on the same pre-price reference used by S4."""
    from S0_42_Nutrition_scenario_gen import RUMINANT_ITEMS, refresh_low_land_cap_from_reference

    profile = pd.read_csv(base / "Log/nutrition_profile_shared_reference.csv", low_memory=False)
    rows = []
    for pct in (1, 13, 25):
        _, audit = refresh_low_land_cap_from_reference(
            profile, pct, dictionary_path=Path(paths.dict_v3_path), production_path=Path(paths.production_faostat_csv),
            base_year=2020, low_land_plant_supplement_cap=plant_cap, ruminant_share_target_mode="absolute_target")
        energy = audit.loc[audit.Element.eq("Food supply (kcal/capita/day)")].copy()
        energy["ruminant"] = energy.regenerated_target.where(energy.Item.isin(RUMINANT_ITEMS), 0)
        grouped = energy.groupby("M49_Country_Code")
        result = grouped[["historical_reference", "regenerated_target", "ruminant"]].sum(min_count=1)
        result["target_pct"] = pct
        result["eligible"] = grouped.reference_mix_known.any()
        result["profile_pct"] = (100 * result.ruminant / result.regenerated_target).where(result.eligible)
        result["delta_kcal_cap_day"] = result.regenerated_target - result.historical_reference
        result["share_on_target"] = np.isclose(result.profile_pct, pct, atol=1e-6, rtol=0)
        result["energy_preserved"] = result.delta_kcal_cap_day.abs() <= 1e-6
        rows.append(result.reset_index())
    return pd.concat(rows, ignore_index=True)
