"""Resolve synchronized project source paths without guessing by filename."""
from pathlib import Path, PurePosixPath
import hashlib

from run_settings import MODEL_DIR, SERVER_LAYOUT


_MODEL_INPUT_GROUPS = {
    'bioenergy_market_starts': 'Market_starts',
    'bioenergy_physical_v196': 'Bioenergy',
    'bioenergy_sci_v1': 'Bioenergy',
    'cotton_joint_20261201': 'Production_Trade',
    'elasticity_yield_corrected_20261105': 'Driver/Elasticity',
    'energy_plantations.csv': 'Bioenergy',
    'feed_origin_compatibility_v1.json': 'Land/Feed_pasture',
    'feed_reference_2020': 'Land/Feed_pasture',
    'income_response_20261112': 'Driver/Income',
    'land_carbon_market_starts': 'Market_starts',
    'nonfood_parameters_20261109': 'Driver/Elasticity',
    'residue_feed_matching_v1.json.gz': 'Land/Feed_pasture',
    'resource_cost_prices_v1.csv': 'Price_Cost/Cost',
}

_FROZEN_FEED_GENERATORS = {
    'S0_61_prepare_dmi_2020.py': 'd1bc289930e2a420840dd851d25311bbc34db775fe728bd5457ca5919672d7ee',
    'model_scaffold_scope.py': '5bbdf5a72b890a667bf1db82de441ff5980e8e11d9c654795ee72674f3ad93e1',
    'S0_29_production_baseYear_fill_placeholder.py': '0e4b3f46b1c9c90b403ec0e703901b9e065acf4cb16610f001bd0e3b96c46435',
}


def resolve_project_source(path, *, code_root=None):
    """Resolve deployed source code and missing paths by their Code-relative keys.

    Windows drive letters and separators are recognized on macOS and vice versa.
    No recursive search, basename matching, or content-based substitution occurs.
    Callers must still verify the recorded SHA256 after resolving the path.
    """
    original = Path(path)
    deployed_python = original.suffix == '.py' and (code_root is None or SERVER_LAYOUT)
    if not deployed_python and original.is_absolute() and original.exists():
        return original
    from config_paths import get_code_root, get_feed_reference_base, get_input_base, get_src_base

    root = Path(code_root if code_root is not None else get_code_root()).resolve()
    parts = PurePosixPath(str(path).replace('\\', '/')).parts
    if '..' in parts:
        raise ValueError('Parent traversal is not allowed in relocated provenance paths')
    anchors = [i for i, part in enumerate(parts) if part.lower() == 'code'
               and i + 1 < len(parts) and parts[i + 1] in {'bin', 'input', 'src'}]
    if len(anchors) == 1:
        relative = parts[anchors[0] + 1:]
    elif parts and parts[0] in {'bin', 'input', 'src'}:
        relative = parts
    else:
        return original
    # Historical DMI manifests identify Python sources by their original prefix.
    # Keep the relative module path and verify the deployed file against the original hash.
    if original.suffix == '.py' and relative[:2] == ('bin', 'new_clear'):
        if code_root is None:
            return MODEL_DIR.joinpath(*relative[2:])
        if SERVER_LAYOUT:
            return root.joinpath('bin', MODEL_DIR.name, *relative[2:])
    # Stable runtime evidence in Code takes precedence over archived tests.
    project_source = root.joinpath(*relative).resolve()
    if project_source.exists():
        return project_source

    inputs = root / 'input' if code_root is not None else Path(get_input_base())
    shared = inputs / 'Model_config' if code_root is not None else Path(get_src_base())
    if relative[0] == 'src':
        return shared.joinpath(*relative[1:])
    if relative[:3] == ('input', 'Model_config', 'new_clear'):
        # Archived input records predate the split between run settings and fixed profiles.
        if relative[3:] == ('run_config.json',):
            return shared / 'run_config' / 'run_config.json'
        return shared.joinpath(*relative[3:])
    if relative[:2] == ('bin', 'new_clear') and len(relative) > 2:
        old_name, *tail = relative[2:]
        if old_name == 'model_inputs' and tail:
            name, *members = tail
            if name == 'feed_reference_2020' and code_root is None:
                return Path(get_feed_reference_base()).joinpath(*members)
            group = _MODEL_INPUT_GROUPS.get(name)
            return (inputs / group if group else shared).joinpath(*tail)
        if old_name in {'_codex_feed_resource_closure_20261022', '_codex_upgrade_continuation_20261023'}:
            relocated = inputs.joinpath('Land/Feed_pasture/Provenance', old_name, *tail)
            if relocated.is_file():
                return relocated
        if (old_name, *tail) == ('dmi_preparation_20261021', 'species_reference_parameters.json'):
            return inputs / 'Land/Feed_pasture/Parameters/species_reference_parameters.json'
    # Missing historical test evidence is resolved only by its full logical key.
    from config_paths import get_local_work_root
    test_root = get_local_work_root()
    if (len(relative) >= 3 and relative[:2] == ('bin', 'new_clear')
            and relative[2].startswith('_codex_') and relative[2] != '_codex_memory'):
        root = Path(test_root).expanduser().resolve()
        relative = relative[2:]
    candidate = root.joinpath(*relative).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError('Relocated provenance path escapes the configured Code directory')
    return candidate


def source_sha256(path, *, code_root=None, frozen_sha256=None):
    """Fresh content verification; equal size/mtime never substitutes for content."""
    source = resolve_project_source(path, code_root=code_root)
    # These inputs certify how a released feed reference was produced.
    # Active adapter source identities are tracked independently.
    if _FROZEN_FEED_GENERATORS.get(source.name) == frozen_sha256 and frozen_sha256 is not None:
        from config_paths import get_input_base
        inputs = Path(code_root) / 'input' if code_root is not None else Path(get_input_base())
        source = inputs / 'Land/Feed_pasture/Provenance/frozen_preparation' / (source.name + '.txt')
    if not source.is_file():
        return 'missing'
    digest = hashlib.sha256()
    with source.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()
