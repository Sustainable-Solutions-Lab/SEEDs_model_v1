"""Fail-closed identities for model forms, income/reference semantics and results."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Mapping
from model_response import (ModelResponseOptions, resolve_model_options,
                            IMPLEMENTATION_VERSION, FOOD_DEMAND_REFERENCE_VERSION)


def model_response_identity(cfg: Mapping[str,Any] | None = None,
                             overrides: Mapping[str,Any] | None = None, *,
                             options: ModelResponseOptions | None = None) -> dict:
    effective=resolve_model_options(cfg,overrides=overrides,resolved=options)
    return {'resolved_model_options':effective.as_dict(),
            'model_response_signature':effective.signature,
            'food_demand_reference_version':FOOD_DEMAND_REFERENCE_VERSION,
            'model_response_implementation_version':IMPLEMENTATION_VERSION}


def validate_response_output_identity(directory: str | Path, options: ModelResponseOptions) -> None:
    """Never delete or overwrite another form/income/reference generation."""
    path=Path(directory)/'run_status.json'
    if not path.exists():return
    status=json.loads(path.read_text(encoding='utf-8'))
    previous=status.get('resolved_model_options') or status.get('run_config',{}).get('resolved_model_options')
    if previous is None:
        raise ValueError(f'Existing output has no response identity; choose a new output directory: {directory}')
    if status.get('model_response_signature')!=options.signature:
        raise ValueError(f'Output response/income/reference identity differs; choose an isolated directory: {directory}')


def validate_response_base_reference(directory: str | Path, options: ModelResponseOptions, *,
                                      historical_calibration_only: bool=False,
                                      expected_scenario_id: str | None=None,
                                      expected_luc_identity: Mapping | None=None,
                                      expected_years: tuple[int, ...]=(),
                                      luc_policy: str='match_current',
                                      fixed_luc_identity: Mapping | None=None,
                                      fixed_luc_reason: str='') -> dict:
    """Legacy BASE may supply explicit historical calibration, never a CE counterfactual."""
    path=Path(directory)/'run_status.json'
    status=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    previous=status.get('resolved_model_options') or status.get('run_config',{}).get('resolved_model_options')
    if historical_calibration_only:
        from base_reference_contract import reference_content_identity
        return {'comparison_eligible':False,'usage':'historical_calibration_only',
                'source_response_identity':previous or 'legacy_unstamped_first_order',
                **reference_content_identity(directory)}
    if previous is None:
        raise ValueError(f'BASE lacks compatible response metadata: {directory}')
    if status.get('model_response_signature')!=options.signature:
        raise ValueError(f'BASE form/income/reference signature mismatch: {directory}')
    from base_reference_contract import validate_future_base_reference
    integrity = validate_future_base_reference(
        directory, expected_scenario_id=expected_scenario_id,
        expected_luc_identity=expected_luc_identity, expected_years=expected_years,
        luc_policy=luc_policy, fixed_luc_identity=fixed_luc_identity,
        fixed_luc_reason=fixed_luc_reason)
    return {'comparison_eligible':True,
            'usage':'fixed_reference_sensitivity' if luc_policy=='fixed_reference' else 'same_response_identity',
            'source_response_identity':previous, **integrity}


def require_matching_response_identities(statuses: list[dict]) -> dict:
    """Batch merging cannot mix unidentified, first-order, CE or different income modes."""
    signatures={str(s.get('model_response_signature','')) for s in statuses}
    if not statuses or '' in signatures or len(signatures)!=1:
        raise ValueError('Merge requires exactly one nonempty model response signature')
    versions={s.get('food_demand_reference_version') for s in statuses}
    if versions!={FOOD_DEMAND_REFERENCE_VERSION}:
        raise ValueError('Merge food-reference semantics mismatch')
    return {'model_response_signature':next(iter(signatures)),'food_demand_reference_version':FOOD_DEMAND_REFERENCE_VERSION}


def select_response_base_reference(candidates, options, *, explicit_directory=None, **kwargs):
    """Choose a validated reference; an explicit user choice never falls back."""
    rejected = []
    for candidate in candidates:
        path = Path(candidate)
        if explicit_directory is not None and path.resolve() != Path(explicit_directory).resolve():
            continue
        try:
            if not any((path / 'Emis' / name).is_file() for name in (
                    'emissions_summary_By_Country_Process_Item.csv', 'emissions_summary.xlsx')):
                raise ValueError('missing BASE emissions reference')
            result = validate_response_base_reference(path, options, **kwargs)
            result['rejected_candidates'] = rejected
            return path, result
        except (ValueError, OSError, TypeError, KeyError) as exc:
            rejected.append({'directory': str(path), 'reason': str(exc)})
            if explicit_directory is not None:
                break
    raise ValueError('No valid BASE reference: ' + json.dumps(rejected, ensure_ascii=False))


def write_response_manifest(directory: str | Path, options: ModelResponseOptions) -> dict:
    """Guard a runner/batch root before adding any new scenario files."""
    root=Path(directory)
    path=root/'model_response_manifest.json'
    identity=model_response_identity(options=options)
    if path.exists():
        previous=json.loads(path.read_text(encoding='utf-8'))
        require_matching_response_identities([previous,identity])
    else:
        for status_path in root.glob('*/run_status.json'):
            previous=json.loads(status_path.read_text(encoding='utf-8'))
            require_matching_response_identities([previous,identity])
        root.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(identity,indent=2),encoding='utf-8')
    return identity


def validate_batch_response_directories(directories: list[str | Path], *,
                                       output_dir: str | Path | None=None,
                                       run_directories: list[str | Path] | None=None) -> dict:
    """Reject mixed or unidentified batches before merging their CSV files."""
    identities=[]
    for directory in directories:
        root=Path(directory)
        if not root.exists():
            continue  # Existing merger owns its missing-batch strictness rule.
        paths=list(root.rglob('model_response_manifest.json'))
        # A batch declaration is additional evidence, never a substitute for
        # its child runs. Partial mergers supply only their validated cohort.
        if run_directories is None:
            paths += list(root.rglob('run_status.json'))
        else:
            resolved = root.resolve()
            paths += [Path(run)/'run_status.json' for run in run_directories
                      if Path(run).resolve().is_relative_to(resolved)]
        if not paths:
            raise ValueError(f'Batch has no model-response provenance; cannot merge: {root}')
        current=[json.loads(p.read_text(encoding='utf-8')) for p in paths]
        require_matching_response_identities(current)
        identities.extend(current)
    result=require_matching_response_identities(identities)
    luc_identities=[s.get('run_config',{}).get('luc_accounting_identity') for s in identities
                    if 'run_config' in s]
    luc_identities += [s['luc_accounting_identity'] for s in identities if 'luc_accounting_identity' in s]
    if luc_identities:
        from luc_response_identity import validate_saved_luc_identity
        luc_identities = [validate_saved_luc_identity(luc) for luc in luc_identities]
        if len({json.dumps(luc,sort_keys=True,allow_nan=False) for luc in luc_identities}) != 1:
            raise ValueError('Merge LUC accounting identity mismatch')
        result['luc_accounting_identity']=luc_identities[0]
    if output_dir is not None:
        target=Path(output_dir);target.mkdir(parents=True,exist_ok=True)
        manifest=target/'model_response_manifest.json'
        if manifest.exists():
            previous=json.loads(manifest.read_text(encoding='utf-8'))
            require_matching_response_identities([result,previous])
            if previous.get('luc_accounting_identity') is not None:
                from luc_response_identity import validate_saved_luc_identity
                if validate_saved_luc_identity(previous['luc_accounting_identity']) != result.get('luc_accounting_identity'):
                    raise ValueError('Existing merged output LUC accounting identity mismatch')
        manifest.write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def guard_summary_replacement(path: str | Path, options: ModelResponseOptions) -> None:
    """Check provenance before a runner truncates an existing summary file."""
    target=Path(path)
    if not target.exists() or target.stat().st_size==0:
        return
    expected=model_response_identity(options=options)
    for parent in list(target.parents)[:4]:
        for manifest in (parent/'model_response_manifest.json',parent/'runs'/'model_response_manifest.json'):
            if manifest.is_file():
                previous=json.loads(manifest.read_text(encoding='utf-8'))
                require_matching_response_identities([previous,expected])
                return
    raise ValueError(f'Existing summary lacks compatible model-response provenance; choose a new output root: {target}')


def historical_reference_values(values: Mapping, *, year_index: int, base_year: int) -> dict:
    """A historical-calibration exception must never expose future BASE values."""
    return {key:value for key,value in values.items() if int(key[year_index])<=int(base_year)}
