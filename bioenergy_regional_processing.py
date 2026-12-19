"""National crop processing for a traded market serving regional energy demand."""
from collections import defaultdict
from typing import NamedTuple

import gurobipy as gp
import numpy as np
import pandas as pd


class ProcessingSite(NamedTuple):
    market_target: tuple[str, int]
    commodity: str
    dry_fraction: float
    reference_tdm: float


def unit_coproduct_yields(detail):
    """One tonne of dry input at each candidate site, for mapping physical yields to feed commodities."""
    rows = detail.loc[detail.year.gt(2023) & detail.processing_credit_yield.gt(0)]
    return rows.assign(coproduct_feed_credit_tdm=rows.processing_credit_yield)


def prepare_first_generation(detail, country_regions, countries, credit_audit, unit_credit_audit):
    """Global crop-specific throughput serves the sum of regional final-use requirements."""
    crops = detail.loc[detail.year.gt(2023) & detail.feedstock_category.eq("first_generation_crop")].copy()
    crops["region"] = crops.M49_Country_Code.map(country_regions)
    if crops.region.isna().any():
        raise ValueError("A first-generation consumption reference lacks an SCI region")
    targets = crops.groupby(["feedstock", "year"]).feedstock_demand_tdm.sum()
    targets = targets[targets.gt(0)].to_dict()
    sites = {}
    for row in crops.itertuples(index=False):
        group = row.feedstock, row.year
        if group not in targets or row.M49_Country_Code not in countries:
            continue
        key = row.M49_Country_Code, row.feedstock, row.year
        if key in sites:
            raise ValueError(f"Duplicate energy crop processing site {key}")
        sites[key] = ProcessingSite(group, row.model_commodity, float(row.dry_matter_fraction), float(row.feedstock_demand_tdm))
    credits = defaultdict(list)
    caps, other_credit = {}, defaultdict(float)
    for row in unit_credit_audit.itertuples(index=False):
        key = row.M49_Country_Code, row.feedstock, row.year
        if key in sites and row.uncapped_solver_credit_t > 0:
            target = row.M49_Country_Code, row.target_feed_commodity, row.year
            credits[target].append((key, row.uncapped_solver_credit_t))
            caps[target] = row.historical_ceiling_t
    for row in credit_audit.itertuples(index=False):
        if (row.M49_Country_Code, row.feedstock, row.year) not in sites and row.uncapped_solver_credit_t > 0:
            other_credit[row.M49_Country_Code, row.target_feed_commodity, row.year] += row.uncapped_solver_credit_t
    return dict(sites=sites, targets=targets, credits=dict(credits), caps=caps, other_credit=dict(other_credit))


def add_first_generation(model, contract, demand, quantity_scale):
    """Build processing activities in scaled tonnes DM and link primary crop use in as-fed tonnes."""
    activities, market_use, total_use, reference = {}, {}, {}, {}
    groups = defaultdict(list)
    for key, (group, commodity, dry_fraction, initial) in contract["sites"].items():
        country, feedstock, year = key
        market = country, commodity, year
        if market not in demand:
            raise ValueError(f"Energy crop processor lacks a commodity market {market}")
        activity = model.addVar(lb=0., ub=contract["targets"][group]/quantity_scale,
                                name=f"bioenergy_processing[{country},{feedstock},{year}]")
        activity.Start = initial/quantity_scale
        activities[key] = activity
        reference[key] = initial/quantity_scale
        groups[group].append(activity)
        market_use[market] = market_use.get(market, 0.) + activity/dry_fraction
    for (feedstock, year), target in contract["targets"].items():
        group = feedstock, year
        if not groups[group]:
            raise ValueError(f"Energy crop target has no processor {group}")
        model.addConstr(gp.quicksum(groups[group]) == target/quantity_scale,
                        name=f"bioenergy_global_processing[{feedstock},{year}]")
    for (r,j,t), use in market_use.items():
        key = r,j,t
        total_use[key] = model.addVar(lb=0., name=f"bioenergy_total_market_use[{r},{j},{t}]")
        model.addConstr(total_use[key] == demand[key]+use, name=f"bioenergy_market_use[{r},{j},{t}]")
    potentials = {}
    for target, terms in contract["credits"].items():
        available = gp.quicksum(activities[key]*factor for key, factor in terms)
        available += contract["other_credit"].get(target, 0.)/quantity_scale
        ceiling = contract["caps"][target]
        potentials[target] = (available, ceiling/quantity_scale if pd.notna(ceiling) else gp.GRB.INFINITY)
    return dict(activities=activities, market_use=market_use, total_use=total_use, reference=reference,
                credit_potentials=potentials, contract=contract)


def extract_first_generation(state, quantity_scale):
    processed = {key:v.X*quantity_scale for key,v in state["activities"].items()}
    totals = defaultdict(float)
    for key, amount in processed.items():
        totals[state["contract"]["sites"][key].market_target] += amount
    for group, target in state["contract"]["targets"].items():
        if not np.isclose(totals[group], target, rtol=1e-9, atol=.01):
            raise ValueError(f"Global first-generation processing differs at {group}: {totals[group]} vs {target} tDM")
    return processed


def solved_crop_profile(profile, processing):
    """Replace national reference quantities with accepted country processing for all downstream accounts."""
    detail = profile.detail.copy()
    mask = detail.year.gt(2023) & detail.feedstock_category.isin(["first_generation_crop","dedicated_energy_crop"])
    crops = detail.loc[mask]
    if crops.empty:
        return detail
    keys = pd.MultiIndex.from_frame(crops[["M49_Country_Code","feedstock","year"]])
    result = pd.Series(processing, dtype=float)
    if not result.index.difference(keys).empty:
        raise ValueError("Solved energy crop processor has no input row")
    actual = result.reindex(keys, fill_value=0.).to_numpy()
    if not np.isfinite(actual).all() or (actual < -1e-5).any():
        raise ValueError("Invalid solved energy crop processing quantity")
    actual = np.maximum(0., actual)
    detail.loc[mask,"energy_target_tj"] = actual * crops.lhv_gj_per_tdm / 1000.
    detail.loc[mask,"feedstock_demand_tdm"] = actual
    detail.loc[mask,"feedstock_demand_t"] = actual / crops.dry_matter_fraction
    detail.loc[mask,"coproduct_feed_credit_tdm"] = actual * crops.processing_credit_yield
    detail.loc[mask,"source"] = "SCI R5 / " + profile.selection["path_id"] + " / solved national processing"
    return detail
