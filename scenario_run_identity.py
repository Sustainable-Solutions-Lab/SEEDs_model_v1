"""Canonical scenario designs and content identities for reusable runs."""
from dataclasses import asdict, is_dataclass
from pathlib import Path
from collections.abc import Mapping
import json
import math
import hashlib

from model_run_status import build_resume_fingerprint


PROVENANCE_COLUMNS = {
    'run_id', 'resume_fingerprint', 'design_signature', 'scenario_dir',
    'batch_index', 'batch_count', 'batch_tag', 'batch_dir',
}
DESIGN_FILENAME = 'scenario_design.json'


def plain(value):
    """JSON primitives, including dataclasses and numpy/pandas scalar values."""
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, set):
        return sorted(plain(v) for v in value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'item'):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f'Unsupported fingerprint value: {type(value).__name__}')


def design_signature(rows):
    """Bind the displayed design, independent of CSV order/numeric dtypes."""
    def normalized(value):
        value = plain(value)
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            # CSV readers may round the last binary digit. Keep 15 significant
            # decimal digits here; the actual parameter fingerprint is exact.
            return float(format(value, '.15g'))
        return value
    records = [{k: normalized(v) for k, v in row.items() if k not in PROVENANCE_COLUMNS}
               for row in rows]
    encoded = sorted(json.dumps(row, sort_keys=True, allow_nan=False) for row in records)
    return build_resume_fingerprint(encoded)


def input_content_identity(paths):
    """Hash explicitly referenced model files; absolute machine paths are not IDs."""
    if paths is None:
        return {}
    values = asdict(paths) if is_dataclass(paths) else vars(paths)
    result = {'__options__': {name: plain(values[name]) for name in (
        'pasture_feed_input_mode', 'dmi_reference_mode', 'sspdb_scenario',
        'use_simplified_land_cover', 'use_precomputed_forest_ef') if name in values}}
    if values.get('pasture_feed_bundle'):
        from pasture_luc_accounts import input_fingerprint
        result['pasture_feed_bundle'] = input_fingerprint(values['pasture_feed_bundle'])
    seen_files = {}
    for name, value in sorted(values.items()):
        if not isinstance(value, (str, Path)):
            continue
        path = Path(value)
        if path.suffix.lower() not in {'.csv', '.xlsx', '.xls', '.json', '.pkl', '.nc', '.nc4'}:
            continue
        if name.startswith('luh2_') and values.get('use_simplified_land_cover', False):
            continue
        if path.is_file():
            # Alias fields may reference one workbook. Read it once per call;
            # never reuse a cached digest across separate resume decisions.
            key = path.resolve()
            if key not in seen_files:
                stat = path.stat()
                with path.open('rb') as stream:
                    checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
                seen_files[key] = {'bytes': stat.st_size, 'sha256': checksum}
            result[name] = seen_files[key]
        else:
            result[name] = {'bytes': None, 'sha256': 'missing'}
    return result


def write_design_record(run_dir, status, fingerprint_payload, design_rows):
    """Store the exact payload hashed into run_status.json's resume fingerprint."""
    payload = plain(fingerprint_payload)
    fingerprint = build_resume_fingerprint(payload)
    if fingerprint != status['resume_fingerprint']:
        raise ValueError('Design fingerprint does not match the completed run')
    record = {'schema': 1, 'scenario_id': status['scenario_id'], 'run_id': status['run_id'],
              'resume_fingerprint': fingerprint, 'fingerprint_payload': payload,
              'design_signature': design_signature(design_rows), 'design_rows': plain(design_rows)}
    path = Path(run_dir)/DESIGN_FILENAME
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def validate_design_record(run_dir, row, design_rows):
    path = Path(run_dir)/DESIGN_FILENAME
    record = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(record, dict):
        raise ValueError('invalid_design_record_schema')
    for key in ('run_id', 'scenario_id', 'resume_fingerprint', 'design_signature'):
        if not row.get(key) or record.get(key) != row[key]:
            raise ValueError(f'design_record_{key}_mismatch')
    payload = record.get('fingerprint_payload', {})
    if not isinstance(payload, dict):
        raise ValueError('invalid_design_payload_schema')
    if build_resume_fingerprint(payload) != row['resume_fingerprint']:
        raise ValueError('design_payload_fingerprint_mismatch')
    if payload.get('design_signature') != row['design_signature']:
        raise ValueError('design_payload_signature_mismatch')
    for key in ('scope', 'strategy_name'):
        if key in payload.get('plan', {}) and key in row and row[key] != payload['plan'][key]:
            raise ValueError(f'status_plan_{key}_mismatch')
    if payload.get('year') is not None and row.get('target_year') is not None:
        if float(payload['year']) != float(row['target_year']):
            raise ValueError('status_design_year_mismatch')
    if not isinstance(record.get('design_rows'), list) or not all(isinstance(r, dict) for r in record['design_rows']):
        raise ValueError('invalid_stored_design_rows')
    if design_signature(record.get('design_rows', [])) != row['design_signature']:
        raise ValueError('stored_design_signature_mismatch')
    if design_signature(design_rows) != row['design_signature']:
        raise ValueError('exported_design_signature_mismatch')
    for design in design_rows:
        for key in ('run_id', 'scenario_id', 'resume_fingerprint', 'design_signature'):
            if design.get(key) != row[key]:
                raise ValueError(f'exported_design_{key}_mismatch')
    return record
