"""Build one auditable Figure 4 cohort from the original S5.4 batch records."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figure2_data import accounts
from model_run_status import scientific_solver_rejection, validate_run_for_resume

KINDS = {
    "emission_factor": "Reduce emission intensity",
    "losses_ratio": "Reduce waste",
    "ruminant_reduction": "Reduce ruminant intake",
    "yield_rate": "Improve yield rate",
    "crop_soil_management_ratio": "Crop residue and soil management",
    "fertilizer_rate": "Improve nitrogen efficiency",
    "feed_intensity": "Improve feed efficiency",
    "manure_management_ratio": "Manure management",
    "land_carbon_price": "Land carbon price",
}
DRIVERS = {
    "e": ("yield_mkcal_ha", "Food energy yield", "million kcal/ha/yr"),
    "f": ("production_g_kcal", "Production intensity", "g CO2e/kcal"),
    "g": ("land_t_ha", "Land-use intensity", "t CO2e/ha/yr"),
    "h": ("ruminant_pct", "Ruminant caloric share", "%"),
}
DIMS = {"a": "Intervention", "b": "Process", "c": "Commodity", "d": "Region"}
KEYS = ["sample_id", "scenario_id", "experiment_fingerprint", "resume_fingerprint"]
TOTAL = "afolu_emissions_gt_co2eq_yr"
COMPLETED = {"ok", "resumed", "failed", "precheck_failed", "nonoptimal", "missing_fast_summary",
             "invalid_fast_emissions", "invalid_market_balance", "infeasible"}


def checked(directory: Path, scenario: str, fingerprint=None):
    run = validate_run_for_resume(directory, expected_scenario_id=scenario,
                                  expected_resume_fingerprint=fingerprint)
    if not run.allowed:
        raise ValueError(f"{directory}: {run.reason}")
    issue = scientific_solver_rejection(run.payload, expected_form="constant_elasticity",
                                        require_current_audit=True)
    if issue:
        raise ValueError(f"{directory}: {issue}")
    return run


def baseline(path: Path) -> dict:
    run = checked(path, "BASE")
    a = accounts(path, run.run_id)
    return dict(base_run_id=run.run_id, response=run.payload["model_response_signature"],
                current_gt=float(a["current_gt"]))


def draw_matrix(draws: pd.DataFrame, success: pd.DataFrame, variables: int) -> pd.DataFrame:
    """Use the shared quantile once per intervention, independent of its row count."""
    d = draws.merge(success[KEYS], on=KEYS, how="inner", validate="many_to_one")
    if (d.duplicated(["sample_id", "spec_row_id"]).any() or len(d) != len(success) * variables
            or not d.spec_row_id.isin(range(1, variables + 1)).all()
            or not d.mc_u.between(0, 1).all() or set(d.kind) != set(KINDS)):
        raise ValueError("Missing, repeated or incompatible S5.4 intervention draws")
    by_kind = d.groupby(["sample_id", "kind"]).mc_u.agg(["min", "max"])
    if not np.allclose(by_kind["min"], by_kind["max"], atol=1e-12, rtol=0):
        raise ValueError("Figure 4a requires one shared draw per intervention within each sample")
    wide = by_kind["min"].unstack("kind").reindex(columns=list(KINDS))
    if wide.isna().any().any():
        raise ValueError("Incomplete intervention coverage")
    return wide.rename(columns=KINDS).add_prefix("a|")


def process_groups(raw: pd.Series, mapping: dict) -> pd.Series:
    mapped = raw.map(mapping).fillna(raw)
    # Preserve the signed contributions when grouping opposing land transitions.
    mapped = mapped.mask(mapped.str.match(r"^(?:De|Re)forestation(?:_|$)", case=False), "De/Reforestation")
    return mapped.mask(mapped.str.startswith("Ag land abandonment_"), "Ag land abandonment")


def prepare_maps():
    module = importlib.import_module("S5_5_1_Region-Item-Process_Importance_Gen")
    process, item = module._load_emis_item_maps()
    return module, process, item, module._load_region_emis_sum_map()


def run_values(directory: Path, run_id: str, total: float, maps, partial: bool) -> dict:
    module, process, item, region = maps
    emis = directory / "Emis"
    diag = directory / "Diagnostics"
    detail = pd.read_csv(emis / "emissions_fast_global_detail.csv")
    detail = detail.loc[detail.year.eq(2080) & detail.row_type.eq("co2eq_summary")].copy()
    luc = detail.source_module.eq("LUC")
    if (not luc.any() or not (~luc).any() or not detail.run_id.eq(run_id).all()
            or detail[["source_module", "Process"]].isna().any().any()
            or not np.isfinite(detail.co2eq_kt).all()
            or not np.isclose(detail.co2eq_kt.sum() / 1e6, total, rtol=1e-7, atol=1e-8)):
        raise ValueError(f"{directory}: missing or inconsistent 2080 net AFOLU and LUC accounts")
    land = pd.read_csv(diag / "crop_pasture_land_balance.csv")
    land = land.loc[land.year.eq(2080) & land.source.eq("luc_land_area_LUH2Based_period")]
    diet = pd.read_csv(diag / "realized_ruminant_intake_share.csv")
    world = diet.loc[diet.scope.eq("global_summary") & diet.year.eq(2080)]
    if len(land) != 1 or len(world) != 1:
        raise ValueError(f"{directory}: expected one realized 2080 world food and land account")
    crop, pasture, forest = land[["crop_area_ha", "pasture_area_ha", "forest_area_ha"]].iloc[0]
    food = world.demand_kcal.item()
    share = world.realized_ruminant_share_kcal.item()
    if (not np.isfinite([crop, pasture, forest, food, share]).all() or min(crop, pasture, forest, food) <= 0
            or not 0 <= share <= 1 or not np.isclose(share, world.ruminant_demand_kcal.item() / food)):
        raise ValueError(f"{directory}: invalid food energy, land or realized diet")
    ag = detail.loc[~luc, "co2eq_kt"].sum() / 1e6
    land_gt = detail.loc[luc, "co2eq_kt"].sum() / 1e6
    area = crop + pasture
    values = dict(emissions_gt=total, production_gt=ag, luc_gt=land_gt, food_kcal=food,
                  agricultural_ha=area, forest_ha=forest, yield_mkcal_ha=food / 1e6 / area,
                  production_g_kcal=ag * 1e15 / food, land_t_ha=land_gt * 1e9 / (area + forest),
                  ruminant_pct=100 * share)
    groups = detail.groupby(process_groups(detail.Process, process)).co2eq_kt.sum() / 1e6
    values.update(groups.add_prefix("b|").to_dict())
    if partial:
        return values
    source = emis / "emissions_summary_By_Country_Process_Item.csv"
    if not source.is_file():
        raise FileNotFoundError(f"{source} is required for 4c,d. Use --partial for the six fast-output panels.")
    table, col = module._prepare_groupable_emissions(source, year=2080, process_map=process,
                                                     item_map=item, region_map=region)
    by_source = table.groupby(process_groups(table.Process_raw, process))[col].sum() / 1e6
    country, world_process = by_source.align(groups, fill_value=0.)
    if not np.allclose(country, world_process, rtol=1e-7, atol=1e-8):
        raise ValueError(f"{directory}: allocated country processes differ from global process totals")
    values.update(table.attrs["item_allocation"])
    for panel, key in (("c", "Item"), ("d", "Region_emisSum")):
        if table[key].isna().any() or table[key].eq("").any():
            raise ValueError(f"{directory}: missing {key} after S5.5 allocation")
        group = table.groupby(key)[col].sum() / 1e6
        if group.empty or not np.isclose(group.sum(), total, rtol=1e-7, atol=1e-8):
            raise ValueError(f"{directory}: {key} total differs from global AFOLU")
        values.update(group.add_prefix(panel + "|").to_dict())
    return values


def batch_records(root: Path, index: int, count: int):
    tag = f"batch_{index:02d}_of_{count:02d}"
    folder = root / "batches" / tag
    meta = json.loads((folder / "batch_configuration.json").read_text(encoding="utf-8"))
    files = meta["files"]
    status = pd.read_csv(folder / files["status_csv"])
    if (not meta["sample_ids"] or meta["batch_tag"] != tag or meta["batch_count"] != count
            or sorted(status.sample_id) != sorted(meta["sample_ids"]) or not status.sample_id.is_unique
            or not status.scenario_id.eq(status.sample_id.map(lambda i: f"MC_FULL_{i:05d}")).all()
            or not status.batch_tag.eq(tag).all() or not status.batch_count.eq(count).all()
            or not status.target_year.eq(2080).all() or not meta["experiment_fingerprint"]
            or not status.experiment_fingerprint.eq(meta["experiment_fingerprint"]).all()
            or not status.run_status.isin(COMPLETED).all()):
        raise ValueError(f"{tag}: incomplete, duplicate or inconsistent status and batch configuration")
    status["accepted"] = status.run_status.isin(["ok", "resumed"])
    success = status[status.accepted]
    if (not success.model_status_code.eq(2).all() or not success.model_status_text.astype(str).str.upper().eq("OPTIMAL").all()
            or success[[*KEYS, "run_id"]].isna().any().any() or not success.run_id.is_unique
            or not np.isfinite(success[TOTAL]).all() or success[TOTAL].round(6).eq(1.264874).any()):
        raise ValueError(f"{tag}: invalid solver or emission evidence on a claimed success")
    return folder, meta, status


def collect(root: Path, base: Path, index: int, count: int, partial: bool) -> Path:
    folder, meta, status = batch_records(root, index, count)
    success = status.loc[status.accepted]
    prefix = "figure4_partial" if partial else "figure4"
    reference = baseline(base)
    rows = []
    if len(success):
        draws = pd.read_csv(folder / meta["files"]["draws_csv"], usecols=[*KEYS, "kind", "mc_u", "spec_row_id"])
        features = draw_matrix(draws, success, meta["variables"])
        maps = prepare_maps()
        for record in success.itertuples(index=False):
            directory = folder / "runs" / record.scenario_id
            run = checked(directory, record.scenario_id, record.resume_fingerprint)
            if run.run_id != record.run_id or run.payload["model_response_signature"] != reference["response"]:
                raise ValueError(f"{directory}: run ID or BASE response signature differs")
            values = run_values(directory, run.run_id, getattr(record, TOTAL), maps, partial)
            rows.append(dict(sample_id=record.sample_id, **values, **features.loc[record.sample_id].to_dict()))
    result = pd.DataFrame(rows)
    if rows:
        structural = [c for c in result if c.startswith(("b|", "c|", "d|"))]
        result[structural] = result[structural].fillna(0.)
        result = result.merge(success[[*KEYS, "run_id"]], on="sample_id", validate="one_to_one")
    else:
        result = success[[*KEYS, "run_id"]].copy()
    result = result.assign(**reference)
    path = folder / f"{prefix}_accounts.csv"
    result.to_csv(path, index=False)
    print(f"[Figure 4] {meta['batch_tag']} accepted {len(result)}/{len(status)} -> {path}", flush=True)
    return path


def pool(root: Path, count: int, partial: bool, output: Path):
    tables, audits, identity = [], [], set()
    prefix = "figure4_partial" if partial else "figure4"
    for index in range(1, count + 1):
        folder, meta, status = batch_records(root, index, count)
        identity.add((meta["experiment_fingerprint"], meta["samples"], meta["seed"], meta["sheet"],
                      meta["variables"], meta["assignment"]))
        compact = pd.read_csv(folder / f"{prefix}_accounts.csv")
        expected = status.loc[status.accepted, [*KEYS, "run_id", TOTAL]]
        if len(compact) != len(expected):
            raise ValueError(f"{folder}: missing or extra compact accounts")
        if len(compact):
            joined = expected.merge(compact, on=[*KEYS, "run_id"], validate="one_to_one")
            if len(joined) != len(expected) or not np.allclose(joined[TOTAL], joined.emissions_gt, atol=1e-10, rtol=1e-10):
                raise ValueError(f"{folder}: stale compact accounts")
            for panel in ("b",) if partial else ("b", "c", "d"):
                groups = compact.loc[:, compact.columns.str.startswith(panel + "|")]
                if groups.empty or not np.isfinite(groups).all().all() or not np.allclose(
                        groups.sum(axis=1), joined.set_index("sample_id").loc[compact.sample_id, TOTAL], rtol=1e-7, atol=1e-8):
                    raise ValueError(f"{folder}: panel {panel} does not reconcile")
            tables.append(compact)
        audits.append(status[[*KEYS, "run_id", "batch_tag", "run_status", "accepted", "model_status_code",
                              "model_status_text", "error_message", TOTAL]])
    audit = pd.concat(audits, ignore_index=True)
    if len(identity) != 1 or sorted(audit.sample_id) != list(range(1, meta["samples"] + 1)):
        raise ValueError("Require all requested S5.4 samples exactly once from one experiment")
    audit.to_csv(output / "sample_audit.csv", index=False)
    if not tables:
        raise ValueError("No accepted samples. See sample_audit.csv")
    data = pd.concat(tables, ignore_index=True).sort_values("sample_id").reset_index(drop=True)
    structural = [c for c in data if c.startswith(("b|", "c|", "d|"))]
    data[structural] = data[structural].fillna(0.)
    if (not data.run_id.is_unique or data[["base_run_id", "response"]].isna().any().any()
            or data.base_run_id.nunique() != 1 or data.response.nunique() != 1
            or not np.isfinite(data.current_gt).all()
            or not np.allclose(data.current_gt, data.current_gt.iloc[0], atol=1e-9, rtol=0)):
        raise ValueError("Mixed BASE, model response or duplicate run IDs")
    data.to_csv(output / "figure4_samples.csv", index=False)
    return data, audit
