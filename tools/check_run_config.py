"""Inspect the selected inputs and full-variable MC design without calling a solver."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_settings import settings
from config_paths import get_results_base
import S4_0_main as model
import S5_4_1_monte_carlo_full_variables as mc
from S3_6_scenarios import load_mc_specs, load_scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", action="store_true", help="Build and hash the full S5.4 sampling matrix.")
    args = parser.parse_args()
    cfg = mc.CONFIG
    paths = model.paths
    universe = model.build_universe_from_dict_v3(paths.dict_v3_path, model.ScenarioConfig())
    scenario_sheet = settings("scenario_sheet")
    effects = load_scenarios(paths.scenario_config_xlsx, universe, sheet=scenario_sheet)
    if not effects:
        raise ValueError("Empty Scenario worksheet")
    main_specs = load_mc_specs(paths.scenario_config_xlsx, sheet=model.CFG["mc_sheet"])
    nutrition = cfg["nutrition_profile_sheet"] or model.CFG["nutrition_profile_sheet"]
    sheet = mc.resolve_mc_effect_sheet(cfg["mc_sheet_prefer"], nutrition_profile_sheet=nutrition)
    specs = mc._load_mc_specs_effect(paths.scenario_config_xlsx, prefer_sheet=sheet, nutrition_profile_sheet=nutrition)
    specs = mc._normalize_mc_specs(specs, aggregate_non_ef=cfg["aggregate_non_ef"]).reset_index(drop=True)
    specs["spec_row_id"] = np.arange(1, len(specs) + 1)
    batch = mc._resolve_batch_settings(cfg)
    samples, count = cfg["samples"], batch["count"]
    if samples < count or specs.empty:
        raise ValueError("S5.4 needs variables and at least one sample per batch")
    result = {
        "calibration": model.CFG["market_calibration"], "run_mode": model.CFG["run_mode"].strip(),
        "response": model.CFG["main_model_response_form"], "years": settings("scenario","years_future"),
        "dictionary": paths.dict_v3_path, "workbook": paths.scenario_config_xlsx,
        "workbook_sha256": hashlib.sha256(Path(paths.scenario_config_xlsx).read_bytes()).hexdigest(),
        "scenario_sheet": scenario_sheet, "scenario_rows": len(effects),
        "scenario_ids": sorted({str(e.scenario_id) for e in effects}),
        "results": get_results_base(), "base_reference": model.CFG.get("base_reference_dir"),
        "main_mc": {"samples":model.CFG["mc_samples"], "sheet":model.CFG["mc_sheet"],
                    "seed":model.CFG["mc_seed"], "variables":len(main_specs)},
        "s54": {"output":str(mc._resolve_fullmc_output_root(cfg["output_dir"])), "sheet":sheet,
                "samples":samples, "seed":cfg["seed"], "variables":len(specs),
                "batches":count, "assignment":batch["assignment"]},
    }
    if args.draws:
        matrix = mc._sample_unit_matrix_for_specs(specs,samples,seed=cfg["seed"],config=cfg["sampling"])
        if matrix.shape != (samples,len(specs)) or not np.isfinite(matrix).all():
            raise ValueError("Invalid S5.4 draws")
        ids = [i for k in range(1,count + 1) for i in mc._select_batch_sample_indices(
            total_samples=samples,batch_count=count,batch_index=k,assignment=batch["assignment"])]
        if sorted(ids) != list(range(samples)):
            raise ValueError("Missing or repeated S5.4 samples")
        result["s54"]["draw_sha256"] = hashlib.sha256(matrix.tobytes()).hexdigest()
        result["s54"]["sample_ids_checked"] = len(ids)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
