"""Load explicit, versioned land-carbon response assumptions.

Profiles specify accounting assumptions, not independently calibrated predictions.
The original parameter workbook is read by the emissions module and is unchanged.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from luc_carbon_response import ResponseSpec


def validate_response_config(config, *, params=None, require_hwp=False):
    """Validate file-loaded AND direct-call profiles without inventing parameters."""
    if not isinstance(config, dict):
        raise ValueError('response_config must be a dictionary')
    for flag in ('requires_stock_basis_confirmation', 'stock_basis_confirmed'):
        if flag in config and not isinstance(config[flag], bool):
            raise ValueError(f'{flag} must be a boolean')
    if config.get('requires_stock_basis_confirmation') and config.get('stock_basis_confirmed') is not True:
        raise ValueError('This soil-response sensitivity requires confirmation that mineral-soil stock depth, land-use classes and carbon-change amplitude are compatible. Set stock_basis_confirmed only after checking the input data.')
    if config.get('timing') not in ('start_of_year', 'uniform_within_year'):
        raise ValueError('Specify start_of_year or uniform_within_year input timing')
    if set(config.get('pools', {})) != {'veg', 'soil'}:
        raise ValueError('A profile must explicitly specify veg and soil responses')
    policy = config.get('hwp_input_policy')
    if (require_hwp or policy is not None) and policy not in ('endpoint_pulse', 'require_annual'):
        raise ValueError('Specify hwp_input_policy=endpoint_pulse or require_annual')
    specifications = list(config['pools'].items())
    overrides = config.get('transition_overrides', {})
    if not isinstance(overrides, dict):
        raise ValueError('transition_overrides must be a dictionary')
    for transition, pools in overrides.items():
        if not isinstance(pools, dict) or set(pools) - {'veg', 'soil'}:
            raise ValueError(f'Invalid pool override for {transition}')
        specifications.extend((f'{transition}/{pool}', raw) for pool, raw in pools.items())
    countries = config.get('country_overrides', {})
    if not isinstance(countries, dict):
        raise ValueError('country_overrides must be a dictionary')
    if countries and config.get('country_missing_policy') not in ('error', 'profile_defaults'):
        raise ValueError('Specify country_missing_policy=error or profile_defaults explicitly')
    from pasture_luc_accounts import normalize_m49
    for country, transitions in countries.items():
        if country != normalize_m49(country) or not isinstance(transitions, dict):
            raise ValueError('Country response keys must be normalized M49 and transition dictionaries')
        for transition, pools in transitions.items():
            if not isinstance(pools, dict) or not pools or set(pools) - {'veg', 'soil'}:
                raise ValueError(f'Invalid country response pools: {country}/{transition}')
            specifications.extend((f'{country}/{transition}/{pool}', raw) for pool, raw in pools.items())
    from luc_country_response import verify_country_response_table
    verify_country_response_table(config)
    for name, raw in specifications:
        if not isinstance(raw, dict):
            raise ValueError(f'{name} response must be a dictionary')
        values = dict(raw)
        source = values.pop('provenance', None)
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f'Missing provenance for {name}')
        parameter = values.pop('tau_parameter', None)
        if parameter is not None:
            if values.get('kind') != 'exponential' or 'tau' in values or not isinstance(parameter, str) or not parameter.strip():
                raise ValueError(f'Invalid tau_parameter for {name}; specify tau or tau_parameter')
            if params is not None and parameter not in params:
                raise ValueError(f'Missing workbook response parameter: {parameter}')
            # A unit placeholder checks structure only, never enters a simulation.
            values['tau'] = 1.0 if params is None else params[parameter]
        try:
            ResponseSpec(**values)
        except TypeError as exc:
            raise ValueError(f'Invalid response specification for {name}') from exc


def load_response_config(path, profile):
    path = Path(path).resolve()
    raw = path.read_bytes()
    document = json.loads(raw)
    if document.get('schema_version') != 1:
        raise ValueError('Unsupported LUC response configuration schema')
    profiles = document.get('profiles', {})
    if profile not in profiles:
        raise ValueError(f'Unknown LUC response profile {profile!r}; available: {list(profiles)}')
    result = deepcopy(profiles[profile])
    table = result.pop('country_response_table', None)
    if table is not None:
        if result.get('country_overrides'):
            raise ValueError('Specify country_response_table or inline country_overrides, not both')
        table_path = Path(table)
        if not table_path.is_absolute():
            table_path = path.parent / table_path
        from luc_country_response import load_country_response_table
        result['country_overrides'], result['country_response_table_identity'] = load_country_response_table(table_path)
    validate_response_config(result, require_hwp=True)
    result['profile_id'] = profile
    result['config_sha256'] = sha256(raw).hexdigest()
    result['config_path'] = str(path)
    result['schema_version'] = 1
    return result
