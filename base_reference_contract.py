"""Content and accounting contract for a future BASE counterfactual.

Historical calibration is handled separately by response_identity. No legacy
output is promoted to a future counterfactual by file existence alone.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

from model_run_status import (build_artifact_integrity_declaration,
                              validate_artifact_integrity_declaration,
                              validate_run_for_resume)

REFERENCE_FILES = {
    'emissions': 'Emis/emissions_summary_By_Country_Process_Item.csv',
    'production': 'DS/production_summary.csv',
    'market': 'DS/market_summary.csv',
    'detail': 'DS/detailed_node_summary.csv',
}


def reference_content_identity(directory: str | Path) -> dict:
    """Hash every possible reference input, including historical XLSX fallback."""
    root = Path(directory)
    names = [*REFERENCE_FILES.values(), 'Emis/emissions_summary.xlsx', 'run_status.json']
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
             if (root / name).is_file() else None for name in names}
    signature = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {'content_signature': signature, 'files': files}


def declare_reference_artifacts(directory: str | Path) -> dict:
    """Called after writing full outputs, before saving the terminal run status."""
    root = Path(directory)
    return {key: build_artifact_integrity_declaration(root, root / name)
            for key, name in REFERENCE_FILES.items() if (root / name).is_file()}


def _accounting_identity(identity: Mapping) -> dict:
    result = dict(identity)
    options = dict(result.get('effective_options') or {})
    # A carbon-price intervention changes the allocation objective, not the
    # physical carbon-accounting convention. All other options remain checked.
    options.pop('land_carbon_price', None)
    result['effective_options'] = options
    return result


def _require_years(path: Path, key: str, years: Sequence[int]) -> None:
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = set(reader.fieldnames or [])
    if not rows:
        raise ValueError(f'BASE {key} reference is empty: {path}')
    if key == 'emissions':
        required = {'M49_Country_Code', 'Region_label_new', 'Process', 'Item', 'GHG'}
        present = {int(c[1:]) for c in columns if c.startswith('Y') and c[1:].isdigit()}
    else:
        required = {'commodity', 'year'}
        if key == 'production':
            required.add('M49_Country_Code')
            if not columns.intersection({'production_t', 'supply_t'}):
                raise ValueError('BASE production reference lacks quantities')
        elif not columns.intersection({'price_global', 'price'}):
            raise ValueError('BASE price reference lacks prices')
        try:
            present = {int(float(row['year'])) for row in rows}
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f'Invalid BASE {key} reference years') from exc
    if not required.issubset(columns):
        raise ValueError(f'BASE {key} reference schema is incomplete')
    if not set(map(int, years)).issubset(present):
        raise ValueError(f'BASE {key} reference lacks requested years {list(years)}')


def validate_future_base_reference(
    directory: str | Path, *, expected_scenario_id: str | None = None,
    expected_luc_identity: Mapping | None,
    expected_years: Sequence[int] = (),
    luc_policy: str = 'match_current',
    fixed_luc_identity: Mapping | None = None,
    fixed_luc_reason: str = '',
) -> dict:
    """Require one successful generation and all files actually consumed by S4.

    An explicitly pinned common BASE may use a different LUC convention in a
    sensitivity experiment. Its complete identity and justification are mandatory;
    it remains labelled a fixed-reference comparison, never same-accounting.
    """
    root = Path(directory)
    run = validate_run_for_resume(root, expected_scenario_id=expected_scenario_id)
    if not run.allowed:
        raise ValueError(f'BASE run is not reusable: {run.reason}: {root}')
    from luc_response_identity import validate_saved_luc_identity
    saved_luc = (run.payload.get('run_config') or {}).get('luc_accounting_identity')
    checked_base = validate_saved_luc_identity(saved_luc)
    if expected_luc_identity is None:
        raise ValueError('Future BASE references require the current LUC accounting identity')
    checked_current = validate_saved_luc_identity(dict(expected_luc_identity))
    if luc_policy == 'match_current':
        expected = checked_current
    elif luc_policy == 'fixed_reference':
        if not isinstance(fixed_luc_identity, Mapping) or not str(fixed_luc_reason).strip():
            raise ValueError('A fixed BASE requires its explicit LUC identity and a reason')
        expected = validate_saved_luc_identity(dict(fixed_luc_identity))
    else:
        raise ValueError(f'Unsupported BASE LUC comparison policy: {luc_policy}')
    if _accounting_identity(checked_base) != _accounting_identity(expected):
        raise ValueError('BASE LUC accounting identity mismatch')

    declarations = run.payload.get('reference_artifacts') or {}
    required = ['emissions', 'production']
    required.append('market' if (root / REFERENCE_FILES['market']).is_file() else 'detail')
    checked = {}
    for key in required:
        declaration = declarations.get(key)
        if not isinstance(declaration, Mapping):
            raise ValueError(f'BASE {key} reference lacks a terminal integrity declaration')
        validation = validate_artifact_integrity_declaration(root, declaration, run)
        if not validation.allowed:
            raise ValueError(f'BASE {key} reference invalid: {validation.reason}')
        if validation.path.resolve() != (root / REFERENCE_FILES[key]).resolve():
            raise ValueError(f'BASE {key} declaration points to a different artifact')
        _require_years(validation.path, key, expected_years)
        checked[key] = dict(declaration)
    content = reference_content_identity(root)
    return {
        'run_id': run.run_id, 'scenario_id': run.scenario_id,
        'luc_policy': luc_policy,
        'same_luc_accounting': _accounting_identity(checked_base) == _accounting_identity(checked_current),
        'source_luc_identity': saved_luc,
        'current_luc_identity': dict(expected_luc_identity),
        'fixed_reference_reason': str(fixed_luc_reason).strip() if luc_policy == 'fixed_reference' else '',
        'reference_artifacts': checked, **content,
    }
