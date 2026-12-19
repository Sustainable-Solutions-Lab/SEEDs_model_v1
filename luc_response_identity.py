"""Content identity for LUC accounting in scenario-resume fingerprints.

This module has no model/solver imports and no result cache. Content hashes
are recomputed when identity is requested, including external profile files.
"""
from config_paths import get_data_path
import hashlib
import json
from pathlib import Path


_RESPONSE_FILES = (
    'S4_0_main.py',
    'S3_0_ds_linear_regional.py',
    'S3_2_feed_demand.py',
    'pasture_luc_accounts.py',
    'pasture_feed_contract.py',
    'luc_cost_coefficients.py',
    'luc_conversion_schedule.py',
    'model_run_status.py',
    'base_reference_contract.py',
    'feed_product_accounts.py',
    'luc_emission_module.py',
    'luc_response_config.py',
    'luc_country_response.py',
    'provenance_paths.py',
    'luc_response_adapter.py',
    'luc_carbon_response.py',
    'luc_hwp_response.py',
    'luc_response_identity.py',
    'luc_process_labels.py',
    'luc_historical_module.py',
)
_EXTRA_OPTIONS = {
    'land_carbon_price', 'forest_sink_existing_only',
    'clean_solver_land_conversion_cycles_for_luc',
    'future_last_only', 'base_land_cover_source',
    'land_conversion_allocation_mode', 'land_demand_calibration_mode',
    'dict_v3_path', 'other_natural_land_buffer_enabled',
    'other_natural_land_buffer_priority',
}


def _file_identity(path):
    path = Path(path)
    if not path.is_file():
        return {'exists': False, 'sha256': None}
    # Do not hide unreadable files as unchanged or fall back to mtime-only IDs.
    return {'exists': True, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def _plain(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def canonical_luc_identity(identity):
    """Resolve the profile option just as the recorded profile file is resolved."""
    options = dict(identity['effective_options'])
    profile = options.get('luc_response_config_path')
    if profile:
        options['luc_response_config_path'] = str(Path(profile).resolve())
    return {**identity, 'effective_options': options}


def build_luc_response_identity(model_cfg, overrides=None, *, code_dir=None, input_paths=None):
    """Return hashes plus effective LUC options; overrides take precedence.

    Missing files are represented explicitly: installing a new engine changes
    the identity even before any caller understands its added CFG options.
    """
    root = Path(code_dir) if code_dir is not None else Path(__file__).parent
    effective = dict(model_cfg or {})
    effective.update(dict(overrides or {}))
    options = {
        str(key): _plain(value)
        for key, value in effective.items()
        if str(key).startswith(('luc_', 'hwp_', 'pasture_', 'land_', 'afforestation_', 'forest_')) or key in _EXTRA_OPTIONS
    }
    from config_paths import get_src_base, get_input_base
    default_profile = Path(get_data_path('luc_response_profiles_json'))
    profile_path = Path(effective.get('luc_response_config_path') or default_profile)
    source = Path(get_src_base())
    inputs = {
        'luc_param_xlsx': effective.get('luc_param_xlsx') or source / 'LUCE_parameter.xlsx',
        'dict_v3_path': effective.get('dict_v3_path') or source / 'dict_v3.xlsx',
        'historical_luc': Path(get_data_path('history_land_emissions')),
    }
    inputs.update(input_paths or {})
    country_table = None
    if profile_path.is_file():
        document = json.loads(profile_path.read_text(encoding='utf-8'))
        selected = document.get('profiles', {}).get(str(effective.get('luc_response_profile', 'legacy_reference')), {})
        table_name = selected.get('country_response_table')
        if table_name is not None:
            table_path = Path(table_name)
            if not table_path.is_absolute():
                table_path = profile_path.resolve().parent / table_path
            country_table = {'path': str(table_path.resolve()), **_file_identity(table_path)}
    # Relative paths have the same working-directory interpretation as S4.
    return canonical_luc_identity({
        'schema': 3,
        'selected_country_response_table': country_table,
        'pasture_luc_inputs': __import__('pasture_luc_accounts').input_fingerprint(effective.get('pasture_feed_bundle') or root/'missing_verified_inputs'),
        'effective_options': options,
        'files': {name: _file_identity(root / name) for name in _RESPONSE_FILES},
        'input_files': {name: {'path': str(Path(path).resolve()), **_file_identity(path)}
                        for name, path in sorted(inputs.items())},
        'selected_profile_file': {
            'path': str(profile_path.resolve()),
            **_file_identity(profile_path),
        },
    })


def validate_saved_luc_identity(identity, *, code_dir=None):
    """Re-read source, profile and input contents even when a runner has no fingerprint.

    Saved effective options preserve the scenario's settings. Runners also compare
    their newly requested options through an expected identity or draw fingerprint.
    """
    if not isinstance(identity, dict) or identity.get('schema') != 3:
        raise ValueError('Missing or legacy LUC accounting identity; recompute this run')
    try:
        recorded = canonical_luc_identity(identity)
        current = build_luc_response_identity(
            recorded['effective_options'], code_dir=code_dir,
            input_paths={name: entry['path'] for name, entry in identity['input_files'].items()},
        )
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError('LUC profile configuration changed or is invalid; recompute this run') from exc
    if json.dumps(recorded, sort_keys=True, allow_nan=False) != json.dumps(current, sort_keys=True, allow_nan=False):
        raise ValueError('LUC code, profile or input contents changed; recompute this run')
    return current
