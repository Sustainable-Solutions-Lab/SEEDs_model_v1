"""S5.3 Figure 2. Paired PALE experiments, independent batches and audited merge."""
import argparse
import copy
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from figure2_data import DEFAULT_SAMPLES, DEFAULT_SEED, PANELS, accounts, design, diet_diagnostics
from model_run_status import build_resume_fingerprint, scientific_solver_rejection, validate_run_for_resume


def checked_run(path, scenario, signature, fingerprint=None):
    status = validate_run_for_resume(path, expected_scenario_id=scenario,
                                     expected_resume_fingerprint=fingerprint)
    if not status.allowed:
        raise ValueError(f"{path}: {status.reason}")
    if status.payload["model_response_signature"] != signature:
        raise ValueError(f"{path}: incompatible response, configuration or input signature")
    issue = scientific_solver_rejection(status.payload, expected_form="constant_elasticity",
                                        require_current_audit=True)
    if issue:
        raise ValueError(f"{path}: {issue}")
    return status


def build_effects(universe, row, luc_processes):
    from S5_3_1_sensitivity_panel_yield_ef import _make_effect
    common = dict(universe=universe, scenario_id=row["scenario_id"])
    ef = _make_effect(**common, kind="emission_factor", value_2080=row["ef_control_pct"] / 100)
    ef.processes = [process for process in ef.processes if process not in luc_processes]
    return [
        ef,
        _make_effect(**common, kind="yield_rate", value_2080=row["yield_change_pct"] / 100),
        _make_effect(**common, kind="nutrition_profile", unit="profile",
                     value_2080=f"Ruminate_Cap{row['diet_target_pct']:02d}"),
    ]


def check_record(record, row, experiment):
    if record["experiment"] != experiment or any(record[k] != v for k, v in row.items()):
        raise ValueError(f"Different design, BASE or inputs for {row['scenario_id']}")
    if record["status"] != "accepted" or not record["run_id"]:
        raise ValueError(f"Unaccepted result for {row['scenario_id']}")
    issue = scientific_solver_rejection(record, expected_form="constant_elasticity", require_current_audit=True)
    if issue:
        raise ValueError(f"{row['scenario_id']}: {issue}")
    fields = ["x_pct", "y_pct", "emissions_gt", "current_gt", "forest_actual_pct", "diet_actual_pct"]
    if not np.isfinite([record[k] for k in fields]).all():
        raise ValueError(f"Nonfinite accounts for {row['scenario_id']}")
    if abs(record["forest_actual_pct"] - row["forest_target_pct"]) > 0.01:
        raise ValueError(f"Forest target missed in {row['scenario_id']}: {record['forest_actual_pct']:.6g}%")


def merge(root, plan, experiment, *, audit_only=False):
    rows = []
    missing = []
    for row in plan.to_dict("records"):
        path = root / "points" / f"{row['scenario_id']}.json"
        if not path.is_file():
            missing.append(row)
            continue
        result = json.loads(path.read_text())
        check_record(result, row, experiment)
        rows.append({k: v for k, v in result.items() if not isinstance(v, dict)})
    pd.DataFrame(missing, columns=plan.columns).to_csv(root / "missing_points.csv", index=False)
    coverage = plan.groupby("panel").size().rename("planned").to_frame()
    counts = pd.Series([r["panel"] for r in rows], dtype=str).value_counts()
    coverage["accepted"] = counts.reindex(coverage.index, fill_value=0)
    coverage["missing"] = coverage.planned - coverage.accepted
    coverage.to_csv(root / "batch_coverage.csv")
    if audit_only:
        print(coverage.to_string())
        return
    if missing:
        raise ValueError(f"{len(missing)} missing or rejected results. Inspect {root / 'missing_points.csv'}")
    df = pd.DataFrame(rows)
    if df.run_id.duplicated().any() or set(df.panel) != set(PANELS):
        raise ValueError("Duplicate solver run or missing panel")
    for key in ["current_gt", "ag_2020_gt", "land_2020_ha", "food_2020_kcal", "forest_2020_ha"]:
        if not np.allclose(df[key], df[key].iloc[0], rtol=1e-7, atol=0):
            raise ValueError(f"Inconsistent 2020 reference: {key}")
    df["planned_points"] = len(plan)
    df.to_csv(root / "figure2_results.csv", index=False)
    print(f"[Figure 2] {len(df)} verified runs in {root}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["plan", "base", "smoke", "run", "audit", "merge"], default="plan")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--base-reference-dir", type=Path)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES,
                        help="Uniform draws per panel, plus nine deterministic anchors")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--total-batches", type=int, default=1)
    parser.add_argument("--batch-index", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--keep-runs", action="store_true", help="Retain full reports for accepted draws")
    args = parser.parse_args(argv)
    from config_paths import get_results_base
    root = (args.output_dir or Path(get_results_base()) / "Figure2").expanduser().resolve()
    plan = design(args.samples, args.seed)
    if not 1 <= args.batch_index <= args.total_batches <= len(plan) or args.threads < 1:
        parser.error("Require 1 <= batch-index <= total-batches <= points, and positive threads")
    plan["batch"] = np.arange(len(plan)) % args.total_batches + 1
    print(f"[Figure 2] {len(plan)} points, {args.total_batches} batches, output={root}", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    if args.mode == "plan":
        plan.to_csv(root / "figure2_plan.csv", index=False)
        return

    from S4_0_main import CFG, paths, build_run_baseline_cache, run_one_pipeline
    from S1_0_schema import ScenarioConfig
    from S2_0_load_data import build_universe_from_dict_v3
    from base_reference_contract import reference_content_identity
    from model_response import resolve_model_options
    from response_data_provenance import response_input_signature
    from runtime_run_config import RunConfiguration

    p = copy.deepcopy(paths)
    base = (args.base_reference_dir or root / "calibration" / "BASE").expanduser().resolve()
    settings = dict(CFG, base_case="BASE", base_reference_dir=CFG["historical_market_reference"],
                    response_input_signature=response_input_signature(p),
                    ruminant_share_target_mode="absolute_target", linear_solver_threads=args.threads)
    options = resolve_model_options(settings)
    if options.main_model_response_form != "constant_elasticity" or settings["nutrition_profile_sheet"] != "low_land_new":
        raise ValueError("Figure 2 requires constant_elasticity and low_land_new")
    signature = options.signature
    create_base = not base.exists() and not args.base_reference_dir and (
        args.mode in ("base", "smoke") or (args.mode == "run" and args.total_batches == 1))
    if not create_base:
        if not base.is_dir():
            raise FileNotFoundError(f"Missing {base}. Run --mode smoke first, or supply --base-reference-dir.")
        calibration = checked_run(base, "BASE", signature)
    if create_base or args.mode in ("smoke", "run"):
        config = ScenarioConfig()
        universe = build_universe_from_dict_v3(p.dict_v3_path, config)
        runtime = RunConfiguration.capture(settings)
        cache = build_run_baseline_cache(p, config, universe, future_last_only=True, runtime_config=runtime)
        common = dict(solve=True, use_fao_modules=True, use_linear=True, future_last_only=True,
                      prebuilt_run_cache=cache, prebuilt_config=config, prebuilt_universe=universe)
    if create_base:
        run_one_pipeline(p, scenario_id="BASE", save_root=str(base.parent), runtime_config=runtime, **common)
        calibration = checked_run(base, "BASE", signature)
    print(f"[Figure 2] checked BASE={base} run_id={calibration.run_id}", flush=True)
    if args.mode in ("base", "smoke"):
        reference = accounts(base, calibration.run_id)
        pd.DataFrame([dict(run_id=calibration.run_id, **reference)]).to_csv(root / "base_accounts.csv", index=False)
        diets = diet_diagnostics(base, p, options.low_land_plant_supplement_cap)
        diets.to_csv(root / "diet_coverage.csv", index=False)
        print(diets.groupby("target_pct")[["eligible", "share_on_target", "energy_preserved"]].sum().to_string())
        if args.mode == "base":
            return

    identity = dict(response=signature, base_id=calibration.run_id,
                    base_content=reference_content_identity(base)["content_signature"],
                    seed=args.seed, samples=args.samples, batches=args.total_batches,
                    sources={f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                             for f in (Path(__file__).name, "figure2_data.py", "S5_3_1_sensitivity_panel_yield_ef.py")})
    experiment = build_resume_fingerprint(identity)
    if args.mode in ("audit", "merge"):
        merge(root, plan, experiment, audit_only=args.mode == "audit")
        return

    smoke = args.mode == "smoke"
    tasks = plan.loc[(plan.panel == "e") & (plan.draw == 0)] if smoke else plan.loc[plan.batch == args.batch_index]
    work = root / "smoke" if smoke else root
    points = work / "points"
    points.mkdir(parents=True, exist_ok=True)
    audit = work / f"batch_{args.batch_index:04d}.json"
    if audit.exists() and json.loads(audit.read_text()) != identity:
        raise ValueError(f"Changed experiment. Select a separate output directory: {audit}")
    audit.write_text(json.dumps(identity, indent=2) + "\n")
    mapping = pd.read_excel(p.dict_v3_path, sheet_name="Emis_item", usecols=["Process", "Item_Cat1"])
    luc = set(mapping.loc[mapping.Item_Cat1.eq("LUC"), "Process"])
    if not luc:
        raise ValueError("No LUC process classification in Emis_item")
    runtime = RunConfiguration.capture(dict(settings, base_reference_dir=str(base)))
    for row in tasks.to_dict("records"):
        sid = row["scenario_id"]
        output = points / f"{sid}.json"
        if output.exists():
            check_record(json.loads(output.read_text()), row, experiment)
            print(f"[Figure 2] already accepted: {sid}")
            continue
        fingerprint = build_resume_fingerprint(dict(experiment=experiment, row=row))
        job = Path(tempfile.mkdtemp(prefix=f"{sid}_", dir=work))
        print(f"[Figure 2] {sid} reports={job}", flush=True)
        params = dict(forest_area_multiplier=1 + row["forest_target_pct"] / 100,
                      forest_area_allocation_mode="global_priority", forest_global_target_enabled=True)
        run_one_pipeline(p, scenario_id=sid, save_root=str(job), scenario_params=params,
                         scenario_effects=build_effects(universe, row, luc),
                         resume_fingerprint=fingerprint, runtime_config=runtime, **common)
        folder = job / sid
        validation = checked_run(folder, sid, signature, fingerprint)
        record = dict(**row, **accounts(folder, validation.run_id), status="accepted",
                      run_id=validation.run_id, base_id=calibration.run_id, response=signature,
                      year=2080, experiment=experiment)
        for key in ("solver", "response_solver_quality", "response_validation", "bioenergy"):
            record[key] = validation.payload[key]
        check_record(record, row, experiment)
        output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        print(f"[Figure 2] accepted {sid}: {record['emissions_gt']:.6f} Gt", flush=True)
        if not smoke and not args.keep_runs:
            # Only discard this call's temporary reports after persisting the accepted accounts.
            shutil.rmtree(job)


if __name__ == "__main__":
    main()
