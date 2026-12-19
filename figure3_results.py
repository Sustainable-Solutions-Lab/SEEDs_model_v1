"""Numerical source data for the 2080 Figure 3 panels."""
from pathlib import Path
import hashlib
import math

import numpy as np
import pandas as pd

from run_settings import workflow_config
from S5_8_3_prepare_country_dominant_mitigation_intervention import EXPECTED_STRATEGY_KINDS, STRATEGY_METADATA

COST = "cost_level_usd_per_tco2eq"
PRICE = "required_land_carbon_price_usd_per_tco2eq"
CEILINGS = (200, 1000)
KINDS = list(EXPECTED_STRATEGY_KINDS)
GROUPS = dict(zip(KINDS, ["A/P"] * 2 + ["L/A"] * 2 + ["E_AP/A"] * 5))


def add_reference_args(parser):
    targets = dict(workflow_config("S5_1_2_rebuild_fig_effect_sensivity_data")["targets"])
    parser.add_argument("--target-15c", type=float, default=targets["1.5D"], help="1.5°C residual emissions, Gt CO2e/yr")
    parser.add_argument("--target-2c", type=float, default=targets["2D"], help="2°C residual emissions, Gt CO2e/yr")


def references(args):
    if not (math.isfinite(args.target_15c) and math.isfinite(args.target_2c)
            and args.target_15c < args.target_2c):
        raise ValueError("Expected finite reference emissions with --target-15c below --target-2c")
    return {"1.5°C": args.target_15c, "2°C": args.target_2c}


def price_source(panel: Path, base_dir: Path) -> str:
    digest = hashlib.sha256((panel / "macc_strategy_cost_profiles.csv").read_bytes())
    digest.update((base_dir / "run_status.json").read_bytes())
    return digest.hexdigest()


def deployment(base_dir: Path) -> dict:
    """Keep crop land separate from energy forest and from pre-solve primary energy targets."""
    result = {}
    regional = base_dir / "bioenergy_sci_regional_targets.csv"
    if regional.is_file():
        regions = pd.read_csv(regional)
        year = regions.loc[regions.year.eq(2080)]
        if len(year) != 5 or not year.region.is_unique or not np.isfinite(year.total_target_ej).all():
            raise ValueError(f"Missing or duplicate R5 bioenergy target for 2080 in {regional}")
        result["primary_target_ej_yr"] = year.total_target_ej.sum()
    area_path = base_dir / "bioenergy_land_handoff.csv"
    land_path = base_dir / "DS/luc_land_area_solver_period.csv"
    if area_path.exists() and land_path.exists():
        areas = pd.read_csv(area_path)
        land = pd.read_csv(land_path)
        if "land_class" in areas and "year" in land and "year" in areas:
            crops = areas.loc[areas.year.eq(2080) & areas.land_class.eq("cropland"), "land_requirement_ha"]
            col = "cropland_actual_ha" if "cropland_actual_ha" in land else "cropland_ha"
            total = land.loc[land.year.eq(2080), col]
            if len(crops):
                if (not np.isfinite(crops).all() or not np.isfinite(total).all() or total.sum() <= 0
                        or crops.min() < 0 or crops.sum() > total.sum()
                        or land.loc[land.year.eq(2080), "M49_Country_Code"].duplicated().any()):
                    raise ValueError(f"Invalid 2080 dedicated energy crop or total cropland in {base_dir}")
                result.update(dedicated_energy_cropland_ha=crops.sum(), cropland_ha=total.sum(),
                              dedicated_cropland_share_pct=100 * crops.sum() / total.sum())
    return result


def curve_tables(panel: Path, sheet: str, baseline: float, targets: dict, prices=None):
    data = pd.read_csv(panel / "macc_strategy_curve_long.csv")
    required = {0, 100, 200, 1000}
    levels = sorted(data[COST].unique())
    if (not required.issubset(levels) or min(levels) != 0 or max(levels) != 1000
            or set(data.year) != {2080} or set(data.bioenergy_case) != {sheet}
            or set(data.kind) != set(KINDS) or data.duplicated([COST, "kind"]).any()
            or len(data) != len(levels) * len(KINDS)):
        raise ValueError(f"{sheet} needs all nine strategies once per ceiling for 2080, including $0/100/200/1000")
    cols = [COST, "implementation_fraction", "package_contribution_gt",
            "cost_limited_package_contribution_gt", "baseline_total_co2eq_gt", "remaining_emissions_gt"]
    if (not np.isfinite(data[cols]).all().all() or not data.implementation_fraction.between(0, 1).all()
            or not np.allclose(data.baseline_total_co2eq_gt, baseline, rtol=0, atol=1e-8)
            or not np.allclose(data.cost_limited_package_contribution_gt,
                               data.package_contribution_gt * data.implementation_fraction, rtol=0, atol=1e-8)):
        raise ValueError(f"Invalid fractions or inconsistent abatement in {sheet}")
    if data.groupby("kind").package_contribution_gt.nunique().ne(1).any():
        raise ValueError(f"Full portfolio contributions change between cost levels in {sheet}")
    wide = data.pivot(index=COST, columns="kind", values="cost_limited_package_contribution_gt")[KINDS]
    if (wide < -1e-9).any().any() or (wide.diff() < -1e-9).any().any():
        raise ValueError(f"Signed or decreasing contributions cannot be shown as cumulative abatement in {sheet}")
    wide["abatement_gt"] = wide.sum(axis=1)
    wide["remaining_gt"] = baseline - wide.abatement_gt
    if not np.allclose(data[COST].map(wide.remaining_gt), data.remaining_emissions_gt, atol=1e-8, rtol=0):
        raise ValueError(f"MACC residual emissions do not balance in {sheet}")
    wide["baseline_gt"] = baseline
    wide["sheet"] = sheet
    wide["year"] = 2080
    for group in dict.fromkeys(GROUPS.values()):
        wide[group] = wide[[k for k in KINDS if GROUPS[k] == group]].sum(axis=1)

    annotations = []
    for name, target in targets.items():
        reached = wide.index[wide.remaining_gt <= target]
        crossing = np.nan
        if len(reached):
            upper = reached[0]
            crossing = float(upper)
            if upper > 0:
                lower = max(x for x in levels if x < upper)
                y0, y1 = wide.remaining_gt.loc[[lower, upper]]
                crossing = lower + (upper - lower) * (y0 - target) / (y0 - y1)
        for level in CEILINGS:
            residual = wide.at[level, "remaining_gt"]
            gap = max(0., residual - target)
            record = dict(sheet=sheet, year=2080, pathway=name, target_gt=target, remaining_gt=residual,
                          cdr_gap_gt=gap, first_grid_cost=(reached[0] if len(reached) else np.nan),
                          interpolated_cost=crossing, price_status="not_evaluated")
            record[COST] = level
            record[PRICE] = np.nan
            if prices is not None and name in prices:
                price = prices[name].loc[level]
                record[PRICE] = price[PRICE]
                record.update(price_status=price.price_status, replay_zero_gt=price.emissions_at_zero_land_price_gt,
                              replay_gap_gt=price.residual_cdr_requirement_gt,
                              replay_minus_curve_gt=price.emissions_at_zero_land_price_gt - residual,
                              lower_price=price.lower_bracket_price, upper_price=price.upper_bracket_price)
            annotations.append(record)
    return wide.reset_index(), pd.DataFrame(annotations)
