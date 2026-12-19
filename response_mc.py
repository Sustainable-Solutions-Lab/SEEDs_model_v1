"""Fresh-model Monte Carlo paths with immutable response options and provenance."""
from __future__ import annotations
from config_paths import get_data_path

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from model_response import ModelResponseOptions, resolve_model_options
from response_identity import model_response_identity


def mc_bioenergy_settings(settings: dict, *, seed: int, sample_id: int = 0) -> dict:
    """Use the global MC sample ID for one complete SCI pathway."""
    from bioenergy_sci import active

    if not active(settings):
        return dict(settings)
    mode = settings.get('mc_bioenergy_pathway_mode', 'sample')
    if mode not in {'sample', 'median'}:
        raise ValueError('mc_bioenergy_pathway_mode must be sample or median')
    return {**settings, 'bioenergy_pathway_mode': mode,
            'bioenergy_path_seed': seed, 'bioenergy_sample_id': sample_id}


def mc_bioenergy_status(status: dict) -> dict:
    """Report the pathway that the physical model actually used."""
    selection = (status.get('bioenergy') or {}).get('sci_pathway') or {}
    return {f'bioenergy_sci_{key}': selection.get(key)
            for key in ('path_id', 'tier', 'temperature', 'mode')}


def mc_input_identity(paths, settings: dict) -> dict:
    """Identify the workbook, comparison run, and SCI draw policy."""
    from base_reference_contract import reference_content_identity
    from bioenergy_sci import active

    from model_run_status import build_resume_fingerprint
    from scenario_run_identity import plain
    from run_settings import settings as get_setting
    reference = settings.get('base_reference_dir')
    # Output paths, batch indices and resume flags do not define an economic experiment.
    economic = {k:v for k,v in settings.items() if k not in ('base_reference_dir','run_mode')}
    scientific_settings = build_resume_fingerprint(plain({
        'settings': economic, 'scenario': get_setting('scenario'),
        'initialization': get_setting('initialization'),
    }))
    return {
        'scientific_settings_sha256': scientific_settings,
        'scenario_workbook_sha256': hashlib.sha256(Path(paths.scenario_config_xlsx).read_bytes()).hexdigest(),
        'base_reference_content_signature': reference_content_identity(reference)['content_signature'] if reference else None,
        'bioenergy_sci': {k: settings.get(k) for k in (
            'bioenergy_scenario', 'bioenergy_temperature', 'bioenergy_pathway_mode',
            'bioenergy_path_seed', 'bioenergy_sci_package_sha256',
        )} if active(settings) else None,
    }


def mc_reference_settings(paths, settings: dict, *, output_dir: Path, pipeline,
                          options: ModelResponseOptions, config, universe, baseline,
                          prepare_missing: bool = True) -> dict:
    """Bind the batch to a compatible future BASE, building one locally when needed."""
    from config_paths import get_input_base, get_results_base
    from luc_response_identity import build_luc_response_identity
    from model_run_status import build_resume_fingerprint
    from response_identity import select_response_base_reference
    from runtime_run_config import RunConfiguration

    cost = str(settings.get('cost_calculation_method', 'MACC')).lower()
    if not settings.get('solve', True) or (
            cost not in {'unit_cost', 'macc'} and
            not settings.get('attach_base_emission_intensities_from_base_case', False)):
        return settings

    base_case = str(settings.get('base_case') or 'BASE').strip()
    if not base_case or Path(base_case).name != base_case or base_case in {'.', '..'}:
        raise ValueError(f'Invalid MC BASE scenario ID: {base_case!r}')
    last_only = bool(settings.get('future_last_only', True))
    years = tuple(config.years_future)
    checks = dict(expected_scenario_id=base_case,
                  expected_years=(max(years),) if last_only else years,
                  expected_luc_identity=build_luc_response_identity(settings, input_paths={
                      'luc_param_xlsx': paths.luc_param_xlsx, 'dict_v3_path': paths.dict_v3_path}),
                  luc_policy=settings.get('base_reference_luc_policy', 'match_current'),
                  fixed_luc_identity=settings.get('base_reference_fixed_luc_identity'),
                  fixed_luc_reason=settings.get('base_reference_fixed_luc_reason', ''))
    explicit = settings.get('base_reference_dir')
    if explicit:
        reference = Path(explicit)
        select_response_base_reference([reference], options, explicit_directory=reference, **checks)
        return settings

    reference_key = build_resume_fingerprint({'response': options.signature,
                                              'luc': checks['expected_luc_identity'],
                                              'years': checks['expected_years']})
    reference_root = output_dir / 'reference' / reference_key[:16]
    prepared = reference_root / base_case
    published_root = Path(get_results_base()) / options.main_model_response_form
    if options.eat_lancet_mode == 1:
        published_root /= 'eat_lancet_fixed'
    candidates = [prepared, published_root / base_case,
                  Path(get_data_path('emission_reference_root')) / base_case, Path(get_results_base(base_case))]
    try:
        reference, _ = select_response_base_reference(candidates, options, **checks)
    except ValueError as exc:
        if checks['luc_policy'] == 'fixed_reference':
            raise
        if not prepare_missing:
            raise ValueError(f'Batch 1 must prepare {prepared} before other batches start, '
                             'or all batches must use the same explicit base_reference_dir') from exc
        print(f'[MC] Preparing matching BASE reference at {prepared}', flush=True)
        baseline_settings = RunConfiguration.capture({**settings, 'bioenergy_enabled': False})
        pipeline(paths, scenario_id=base_case, scenario_params={'land_carbon_price': 0.},
                 solve=True, use_fao_modules=bool(settings.get('use_fao_modules', True)),
                 pre_macc_e0=bool(settings.get('premacc_e0', False)), save_root=str(reference_root),
                 future_last_only=last_only, response_options=options,
                 prebuilt_config=config, prebuilt_universe=universe, prebuilt_run_cache=baseline,
                 runtime_config=baseline_settings)
        reference, _ = select_response_base_reference([prepared], options, **checks)
    return {**settings, 'base_reference_dir': str(reference)}


def prepare_mc_runtime(paths, settings: dict, *, seed: int, output_dir: Path, pipeline,
                       baseline_factory, config, universe, prepare_missing: bool = True,
                       response_options: ModelResponseOptions | None = None):
    from bioenergy_sci import physical_settings
    from response_data_provenance import response_input_signature
    from runtime_run_config import RunConfiguration

    settings = physical_settings(mc_bioenergy_settings(settings, seed=seed))
    explicit = {'response_input_signature': response_input_signature(paths)} if hasattr(paths, 'elasticity_xlsx') else None
    options = resolve_model_options(settings, explicit=explicit, resolved=response_options)
    baseline = baseline_factory(paths, config, universe,
                                future_last_only=bool(settings.get('future_last_only', True)),
                                runtime_config=RunConfiguration.capture(settings))
    settings = mc_reference_settings(paths, settings, output_dir=output_dir, pipeline=pipeline,
                                     options=options, config=config, universe=universe, baseline=baseline,
                                     prepare_missing=prepare_missing)
    return settings, options, baseline


def run_pipeline_mc(paths: Any, cfg: dict, *, output_dir: str | Path,
                    pipeline: Any, baseline_factory: Any,
                    response_options: ModelResponseOptions | None = None) -> list[dict]:
    """Use the SAME full preprocessing/solver/emissions path as a single run.

    Scenario draws are independent of execution order. No model, constraints,
    mutable nodes or sampled state are shared between samples.
    """
    import pandas as pd
    from S1_0_schema import ScenarioConfig
    from S2_0_load_data import build_universe_from_dict_v3
    from S3_6_scenarios import load_mc_specs, draw_mc_effects, MC_SCENARIO_SHEET
    from model_run_status import build_resume_fingerprint

    from runtime_run_config import RunConfiguration
    count = int(cfg.get('mc_samples', 100))
    if count <= 0:
        raise ValueError('mc_samples must be positive')
    seed = int(cfg.get('mc_seed', 42))
    sheet = cfg.get('mc_sheet', MC_SCENARIO_SHEET)
    root = Path(output_dir)
    config = ScenarioConfig()
    universe = build_universe_from_dict_v3(paths.dict_v3_path, config)
    specs = load_mc_specs(paths.scenario_config_xlsx, sheet=sheet)
    cfg, options, baseline = prepare_mc_runtime(
        paths, cfg, seed=seed, output_dir=root, pipeline=pipeline, baseline_factory=baseline_factory,
        config=config, universe=universe, response_options=response_options,
    )
    identity = model_response_identity(options=options)
    experiment = {'sheet': sheet, 'samples': count, 'seed': seed, 'fresh_model_per_sample': True,
                  **mc_input_identity(paths, cfg),
                  'runtime_configuration_sha256': RunConfiguration.capture(cfg).sha256}
    root.mkdir(parents=True, exist_ok=True)
    (root/'mc_response_manifest.json').write_text(
        json.dumps({**identity, **experiment}, indent=2), encoding='utf-8')
    records = []
    for sample in range(1, count + 1):
        scenario_id = f'MC_{sample:06d}'
        effects = draw_mc_effects(specs, universe, seed=seed, draw_idx=sample,
                                  scenario_id=scenario_id)
        fingerprint = build_resume_fingerprint({**identity, **experiment, 'sample': sample})
        row = {'sample': sample, 'scenario_id': scenario_id, **identity,
               'resume_fingerprint': fingerprint}
        try:
            out = pipeline(paths, pre_macc_e0=bool(cfg.get('premacc_e0', False)),
                scenario_id=scenario_id, scenario_effects=effects,
                solve=bool(cfg.get('solve', True)), use_fao_modules=bool(cfg.get('use_fao_modules', True)),
                save_root=str(root/'runs'), future_last_only=bool(cfg.get('future_last_only', True)),
                use_linear=options.use_linear_model, response_options=options,
                prebuilt_config=config, prebuilt_universe=universe,
                prebuilt_run_cache=baseline, resume_fingerprint=fingerprint,
                runtime_config=RunConfiguration.capture(mc_bioenergy_settings(cfg, seed=seed, sample_id=sample)))
            status = json.loads((Path(out)/'run_status.json').read_text(encoding='utf-8'))
            row.update(output_dir=str(out), pipeline_status=status.get('pipeline_status'),
                       solver_status=status.get('solver', {}).get('status_code'), **mc_bioenergy_status(status))
        except Exception as exc:
            row.update(pipeline_status='failed', error=f'{type(exc).__name__}: {exc}')
        records.append(row)
        pd.DataFrame([{k: v for k, v in r.items() if k != 'resolved_model_options'}
                      for r in records]).to_csv(root/'mc_sample_status.csv', index=False)
    return records


def run_regional_mc_rebuild(nodes: list, commodities: list, years: list, specs_df: Any,
                            universe: Any, *, n_samples: int, seed: int,
                            options: ModelResponseOptions, model_kwargs: dict,
                            save_prefix: str, solve: Any) -> Any:
    """Low-level sampler with exact FO demand reuse and fresh yield/EF builds.

    Wider scenario effects use run_pipeline_mc, which includes their upstream
    data transformations. Unsupported effects fail before the first sample.
    """
    import numpy as np
    import pandas as pd
    from mc_bound_utils import draw_mc_multiplier
    from S3_6_scenarios import _select_commodities, _select_countries, _select_processes

    specs = specs_df.copy()
    specs.columns = [str(c).strip() for c in specs.columns]
    required = {'Element', 'Min_bound', 'Max_bound'}
    if not required.issubset(specs.columns):
        raise ValueError(f'MC specification requires {sorted(required)}')
    demand_names={'population','population multiplier','income','income multiplier'}
    for elem in specs['Element']:
        name = str(elem).strip().lower()
        if name.startswith('population') and options.demand_method!='elasticity':
            raise ValueError('Nutrition population shocks require recalculated food profiles and nutrition RHS before low-level solving')
        if name not in demand_names and not any(token in name for token in ('yield', 'productivity', 'ef', 'emission')):
            raise ValueError(f'{elem}: use the full S4 MC pipeline for this effect')
    baseline = copy.deepcopy(nodes)
    records = []
    from linear_demand_cache import LinearDemandReuse
    reuse = LinearDemandReuse() if not options.uses_native_solver and all(str(e).strip().lower() in demand_names for e in specs['Element']) else None
    try:
        for sample in range(1, int(n_samples) + 1):
            sample_nodes = copy.deepcopy(baseline)
            kwargs = copy.deepcopy(model_kwargs)
            rng = np.random.default_rng(seed + sample)
            for row in specs.to_dict('records'):
                mult = draw_mc_multiplier(rng, row['Min_bound'], row['Max_bound'], row.get('Element unit', ''))
                countries = set(_select_countries(universe, str(row.get('Region_cat', 'All'))))
                items = set(_select_commodities(universe, str(row.get('Item', 'All'))))
                processes = set(_select_processes(universe, str(row.get('Process', 'All'))))
                name=str(row['Element']).strip().lower()
                if name in demand_names:
                    if items!=set(commodities):
                        raise ValueError('Population/income drivers apply to every commodity; item-specific shocks require full preprocessing')
                    driver='population_by_country_year' if name.startswith('population') else 'income_mult_by_country_year'
                    mapping=kwargs.get(driver)
                    needed={(n.country,n.year) for n in sample_nodes if n.country in countries and n.year>kwargs.get('hist_end_year',2020)}
                    if not mapping or not needed.issubset(mapping):
                        raise ValueError(f'{driver} requires explicit future input coverage')
                    if not np.isfinite(mult) or mult<=0:
                        raise ValueError(f'{driver} multiplier must be finite and positive')
                    for key in needed:mapping[key]*=mult
                    continue
                is_yield = any(x in name for x in ('yield', 'productivity'))
                for node in sample_nodes:
                    if node.country not in countries or node.commodity not in items or node.year <= kwargs.get('hist_end_year', 2020):
                        continue
                    if is_yield:
                        node.Ymult = float(node.Ymult) * mult
                        if 'yield0' in node.meta:
                            node.meta['yield0'] = float(node.meta['yield0']) * mult
                        key = (node.country, node.commodity, node.year)
                        if key in (kwargs.get('yield_by_region_comm_year') or {}):
                            kwargs['yield_by_region_comm_year'][key] *= mult
                    else:
                        node.e0_by_proc = {p: float(v)*(mult if p in processes else 1.)
                                           for p, v in node.e0_by_proc.items()}
            kwargs.update(nodes=sample_nodes, commodities=commodities, years=years,
                          response_options=options, demand_method=options.demand_method)
            if save_prefix:
                kwargs['output_dir'] = str(Path(save_prefix).parent/f'{Path(save_prefix).name}_{sample:06d}')
            if reuse is not None:kwargs['model_reuse']=reuse
            result = solve(**kwargs)
            event=result.get('model_reuse',{})
            row = {'sample': sample, 'status': result.get('status'),
                   'model_response_signature': options.signature, 'fresh_model': event.get('fresh_model',True),
                   'reuse_reason':event.get('reason','fresh_required_for_effect'),
                   'basis_restored':event.get('basis_restored',False)}
            if result.get('status') == 2:
                for group in ('Eij', 'Cij', 'Qs', 'Qd'):
                    row[group+'_total'] = sum(float(v) for v in result.get(group, {}).values())
            records.append(row)
            model = result.get('model')
            if model is not None and (reuse is None or model is not reuse.model):
                model.dispose()
    finally:
        if reuse is not None:reuse.close()
    frame = pd.DataFrame(records)
    if save_prefix:
        Path(save_prefix).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(save_prefix+'__samples.csv', index=False)
    return frame
