"""Run a shared BASE/deep configuration through the ordinary S4 pipeline.

This entry has no solver patches, old solution starts or debug-script imports.
The profile is a portable, explicit scientific configuration. The selected
response form and explicit profile overrides come from the user's CFG.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path

from config_paths import get_code_root, get_input_base, get_src_base, get_results_base
from provenance_paths import resolve_project_source


def resolve_profile_path(value):
    """Resolve a path token in a frozen configuration using the current project layout."""
    if not isinstance(value, str):
        return value
    token, _, relative = value.partition('/')
    if token == '${MODEL_ROOT}':
        if relative == 'luc_response_profiles.json':
            return str(Path(get_src_base()) / relative)
        if relative.startswith('model_inputs/'):
            return str(resolve_project_source('bin/new_clear/' + relative))
        return str(Path(__file__).resolve().parent / relative)
    roots = {'${CODE_ROOT}': get_code_root, '${INPUT_ROOT}': get_input_base, '${SRC_ROOT}': get_src_base}
    if token in roots:
        return str(Path(roots[token]()) / relative)
    return value


def load_pair_profile(path):
    """Resolve portable paths at the profile boundary on macOS or Windows."""
    path = Path(path).expanduser().resolve()
    profile = json.loads(path.read_text(encoding='utf-8'))
    if profile['schema_version'] != 1 or set(profile['scenario_designs']) != {'BASE', 'DEEP_RUM05_CDR500'}:
        raise ValueError('Response-pair profile must define schema 1 and BASE / DEEP_RUM05_CDR500')
    for section in ('common_config', 'data_paths'):
        profile[section] = {key: resolve_profile_path(value) for key, value in profile[section].items()}
    profile['historical_reference'] = resolve_profile_path(profile['historical_reference'])
    profile['profile_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return profile


def build_design_effects(param_rows, universe, cfg, *, scenario_id: str):
    """Resolve the published NET-ZERO and paired designs with the full MC effect rules."""
    import S5_4_1_monte_carlo_full_variables as fullmc

    effects = fullmc._build_scenario_effects(
        param_rows,
        universe,
        scenario_id=scenario_id,
        mc_y2020_mode=str(cfg.get("mc_non_ef_mode", "shared") or "shared"),
        mc_mode_non_ef=str(cfg.get("mc_non_ef_mode", "shared") or "shared"),
        mc_mode_ef=str(cfg.get("mc_ef_mode", "shared") or "shared"),
        ef_process_mode=str(cfg.get("ef_process_mode", "all") or "all"),
    )
    return fullmc._attach_effect_metadata(effects, param_rows)


def run_response_pair(cfg, *, pipeline):
    from S1_0_schema import ScenarioConfig
    from S2_0_load_data import DataPaths, build_universe_from_dict_v3
    from model_response import resolve_model_options
    from model_run_status import validate_run_for_resume, scientific_solver_rejection
    from runtime_run_config import RunConfiguration
    from base_reference_contract import reference_content_identity

    profile = load_pair_profile(cfg['response_pair_profile'])
    form = cfg['main_model_response_form']
    settings = dict(profile['common_config'])
    for name in ('ruminant_share_target_mode', 'eat_lancet_mode', 'economic_price_feedback', 'primary_product_surplus',
                 'first_order_supply_low_price_response','land_cost_coupling','luc_carbon_price_metric',
                 'resource_cost_price_basis','resource_cost_price_reference_path',
                 'land_carbon_planning_years','land_carbon_real_discount_rate','land_carbon_gross_quote_headroom',
                 'afforestation_establishment_cost_per_ha','afforestation_recurring_cost_per_ha_year'):
        if name in cfg:
            settings[name] = cfg[name]
    settings.update(cfg.get('response_pair_overrides') or {})
    settings['main_model_response_form'] = form
    from response_data_provenance import response_input_signature
    paths = DataPaths(**profile['data_paths'])
    options = resolve_model_options(settings, explicit={'response_input_signature': response_input_signature(paths)})
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    root = Path(get_results_base()) / ('response_pair_' + stamp) / form
    root.mkdir(parents=True, exist_ok=False)
    scenario = ScenarioConfig(years_future=[int(profile['year'])])
    universe = build_universe_from_dict_v3(paths.dict_v3_path, scenario)
    if sorted(universe.countries) != sorted(profile['countries']) or sorted(universe.commodities) != sorted(profile['commodities']):
        raise ValueError('Response-pair country/commodity scope changed; review the shared profile')
    record = dict(status='running', response_form=form, profile_sha256=profile['profile_sha256'],
                  root=str(root), year=int(profile['year']), country_count=len(universe.countries),
                  common_config=settings, cases=[])
    summary_path = root / 'response_pair_summary.json'
    summary_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    print(f'[RESPONSE-PAIR] form={form}; full output={root}', flush=True)
    print('[RESPONSE-PAIR] Scientific settings come from response_pair_profile + response_pair_overrides; '
          'main_model_response_form selects the route; ruminant_share_target_mode selects diet target versus ceiling.', flush=True)
    for case in ('BASE', 'DEEP_RUM05_CDR500'):
        config = dict(settings)
        config['base_reference_dir'] = profile['historical_reference'] if case == 'BASE' else str(root / 'BASE')
        base_identity = reference_content_identity(root / 'BASE') if case != 'BASE' else None
        design = profile['scenario_designs'][case]
        carbon_prices = {float(r['abs_value']) for r in design if r['kind'] == 'land_carbon_price'}
        if len(carbon_prices) > 1 or any(not math.isfinite(v) or v < 0 for v in carbon_prices):
            raise ValueError(f'Invalid paired land carbon price: {case}')
        params = {'land_carbon_price': next(iter(carbon_prices), 0.),
                  'future_import_share_floor_by': {(r['country'], r['commodity'], int(r['year'])):
                      float(r['reference_import_share_floor']) for r in profile['future_import_share_floor_rows']}}
        effects = build_design_effects([r for r in design if r['kind'] != 'land_carbon_price'], universe,
                                 profile['effect_config'], scenario_id=case) if design else []
        entry = dict(case=case, status='running', output_dir=str(root / case))
        record['cases'].append(entry)
        summary_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        sink = {}
        pipeline(paths, scenario_id=case, scenario_params=params, scenario_effects=effects,
                 solve=True, use_fao_modules=True, save_root=str(root), future_last_only=True,
                 prebuilt_config=scenario, prebuilt_universe=universe,
                 response_options=options, runtime_config=RunConfiguration.capture(config), summary_sink=sink)
        check = validate_run_for_resume(root / case, expected_scenario_id=case)
        rejection = scientific_solver_rejection(check.payload, expected_form=form, require_current_audit=True) if check.allowed else check.reason
        if rejection:
            entry.update(status='rejected', reason=rejection); record['status'] = 'rejected'
            summary_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
            raise RuntimeError(f'Response pair {case} rejected: {rejection}')
        if base_identity is not None and reference_content_identity(root / 'BASE') != base_identity:
            raise RuntimeError('Matching BASE changed during the deep scenario')
        import pandas as pd
        totals = pd.read_csv(root / case / 'Emis/emissions_fast_summary.csv')
        selected = totals.loc[totals.year.eq(profile['year']), 'total_co2eq_gt']
        if len(selected) != 1 or not math.isfinite(float(selected.iloc[0])):
            raise RuntimeError(f'Missing unique finite future emissions total: {case}')
        entry.update(status='accepted', run_id=check.run_id, total_co2eq_gt=float(selected.iloc[0]))
        summary_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    record['deep_net_zero'] = record['cases'][1]['total_co2eq_gt'] <= 0.
    record['status'] = 'accepted' if record['deep_net_zero'] or not profile['require_deep_net_zero'] else 'net_zero_target_not_met'
    summary_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
    if record['status'] != 'accepted':
        raise RuntimeError('Both scenarios solved, but the requested deep net-zero target was not met; inspect response_pair_summary.json')
    return record
