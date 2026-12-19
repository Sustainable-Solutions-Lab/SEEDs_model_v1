"""Per-result provenance gates for batch merges; never trust a root manifest alone."""
from pathlib import Path
import json
import math

import pandas as pd

from model_run_status import validate_run_for_resume, artifact_matches_validated_run
from scenario_run_identity import validate_design_record


SUCCESS_STATUSES = {'ok', 'resumed', 'valid', 'completed'}


def text_value(value):
    return '' if value is None or pd.isna(value) else str(value).strip()


def run_key(row):
    return tuple(text_value(row.get(c)) for c in ('scenario_id', 'run_id', 'resume_fingerprint'))


def read_current_csv(path, validation):
    if not artifact_matches_validated_run(path, validation):
        raise ValueError(f'missing_or_stale_artifact:{Path(path).name}')
    frame = pd.read_csv(path, float_precision='round_trip')
    if frame.empty:
        raise ValueError(f'empty_artifact:{Path(path).name}')
    for key, expected in (('run_id', validation.run_id), ('scenario_id', validation.scenario_id)):
        if key not in frame or not frame[key].map(text_value).eq(expected).all():
            raise ValueError(f'artifact_{key}_mismatch:{Path(path).name}')
    return frame


def resolve_batch_run_dir(batch_dir, row):
    """Prefer a batch-relative path so moved Windows/macOS batches remain usable."""
    batch_dir = Path(batch_dir).resolve()
    sid = text_value(row.get('scenario_id'))
    if not sid or '/' in sid or '\\' in sid or sid in {'.', '..'}:
        raise ValueError('invalid_scenario_id')
    candidate = batch_dir/'runs'/sid
    if candidate.is_dir():
        candidate.resolve().relative_to(batch_dir)
        return candidate
    explicit = text_value(row.get('scenario_dir'))
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_absolute():
            candidate = batch_dir/candidate
        candidate = candidate.resolve()
        try:
            candidate.relative_to(batch_dir)
        except ValueError:
            raise ValueError('missing_local_run_directory') from None
        if candidate.is_dir() and candidate.name == sid:
            return candidate
    raise ValueError('missing_run_directory')


class BatchRunValidator:
    """Keep a compatible cohort and report every excluded advertised success."""
    def __init__(self):
        self.response_identity = None
        self.luc_identity = None
        self.target_year = None
        self.audit = []
        self.validated_dirs = []
        self.validated_batches = []

    def reject(self, row, batch_dir, reason):
        self.audit.append({'batch_dir': str(batch_dir), 'scenario_id': text_value(row.get('scenario_id')),
            'run_id': text_value(row.get('run_id')), 'resume_fingerprint': text_value(row.get('resume_fingerprint')),
            'accepted': False, 'reason': str(reason)})
        return None

    def validate(self, row, batch_dir, *, total_column, year=None, design_rows=None,
                 max_gap_rate=0.05):
        from response_identity import require_matching_response_identities
        try:
            sid, expected_run_id, fingerprint = run_key(row)
            if not sid or not expected_run_id or not fingerprint:
                raise ValueError('missing_scenario_id_run_id_or_resume_fingerprint')
            run_dir = resolve_batch_run_dir(batch_dir, row)
            validation = validate_run_for_resume(run_dir, expected_scenario_id=sid,
                expected_resume_fingerprint=fingerprint, expected_luc_identity=self.luc_identity)
            if not validation.allowed:
                raise ValueError(validation.reason)
            if validation.run_id != expected_run_id:
                raise ValueError('status_run_id_mismatch')
            payload = validation.payload
            identity_records = [payload]
            for path in (Path(batch_dir)/'model_response_manifest.json', Path(batch_dir)/'runs/model_response_manifest.json'):
                if path.is_file():
                    identity_records.append(json.loads(path.read_text(encoding='utf-8')))
            if self.response_identity is not None:
                identity_records.append(self.response_identity)
            identity = require_matching_response_identities(identity_records)
            luc = (payload.get('run_config') or {}).get('luc_accounting_identity')
            if not isinstance(luc, dict):
                raise ValueError('missing_luc_accounting_identity')
            if any(record.get('luc_accounting_identity') not in (None, luc) for record in identity_records):
                raise ValueError('batch_manifest_luc_identity_mismatch')
            summary = read_current_csv(run_dir/'Emis/emissions_fast_summary.csv', validation)
            detail = read_current_csv(run_dir/'Emis/emissions_fast_global_detail.csv', validation)
            if 'year' not in summary or 'year' not in detail:
                raise ValueError('missing_artifact_year')
            target = year if year is not None else row.get('target_year', row.get('year'))
            if target is not None and pd.notna(target):
                summary = summary[pd.to_numeric(summary.year, errors='coerce').eq(int(target))]
                detail = detail[pd.to_numeric(detail.year, errors='coerce').eq(int(target))]
            if len(summary) != 1 or detail.empty:
                raise ValueError('missing_or_ambiguous_target_year')
            actual_year = int(summary.year.iloc[0])
            if self.target_year is not None and actual_year != self.target_year:
                raise ValueError('merge_target_year_mismatch')
            if 'total_co2eq_gt' in summary:
                total = float(summary.total_co2eq_gt.iloc[0])
            elif 'total_co2eq_kt' in summary:
                total = float(summary.total_co2eq_kt.iloc[0])*1e-6
            else:
                raise ValueError('missing_emissions_total_column')
            advertised = float(row.get(total_column))
            if not math.isfinite(total) or not math.isfinite(advertised):
                raise ValueError('nonfinite_emissions_total')
            if not math.isclose(total, advertised, rel_tol=1e-10, abs_tol=1e-10):
                raise ValueError('status_emissions_do_not_match_current_run')
            # These are the existing physical gates, now bound to this generation.
            from S5_1_1_sensitivity_mc_variable_effect import _validate_nonluc_fast_emissions, _validate_market_balance_gap
            for message in (_validate_nonluc_fast_emissions(run_dir, validation=validation),
                            _validate_market_balance_gap(run_dir, validation=validation, max_gap_rate=max_gap_rate)):
                if message:
                    raise ValueError(message)
            if design_rows is not None:
                record = validate_design_record(run_dir, row, design_rows)
                design_luc = record['fingerprint_payload'].get('luc_accounting_identity')
                if design_luc is not None and design_luc != luc:
                    raise ValueError('design_run_luc_identity_mismatch')
            self.response_identity = identity
            self.luc_identity = luc
            self.target_year = actual_year
            self.validated_dirs.append(run_dir)
            self.validated_batches.append(Path(batch_dir))
            result = dict(row, scenario_dir=str(run_dir))
            result[total_column] = total
            self.audit.append({'batch_dir': str(batch_dir), 'scenario_id': sid, 'run_id': expected_run_id,
                'resume_fingerprint': fingerprint, 'accepted': True, 'reason': ''})
            return result
        except (ValueError, TypeError, KeyError, OSError, OverflowError, pd.errors.EmptyDataError,
                pd.errors.ParserError) as exc:
            return self.reject(row, batch_dir, str(exc))

    def finish(self, output_dir, *, strict, extra=None):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        columns = ['batch_dir', 'scenario_id', 'run_id', 'resume_fingerprint', 'accepted', 'reason']
        pd.DataFrame(self.audit, columns=columns).to_csv(output_dir/'batch_run_validation.csv', index=False, encoding='utf-8-sig')
        rejected = [row for row in self.audit if not row['accepted']]
        result = {'complete': not rejected, 'accepted_checks': len(self.audit)-len(rejected),
                  'rejected_checks': len(rejected), 'strict': bool(strict), **(extra or {})}
        (output_dir/'batch_run_validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        if strict and rejected:
            first = rejected[0]
            raise ValueError(f"Batch run validation failed ({len(rejected)}): {first['scenario_id']}: {first['reason']}")
        return result


def reject_conflicting_rows(frame, validator, *, key, value_columns):
    """Do not choose an arbitrary design/value when an ID is repeated."""
    if frame.empty:
        return frame
    conflicts = []
    for identity, group in frame.groupby(key, dropna=False, sort=False):
        if any(group[col].map(text_value).nunique() > 1 for col in value_columns if col in group):
            conflicts.extend(group.index)
            for row in group.to_dict('records'):
                validator.reject(row, row.get('batch_dir', ''), f'conflicting_duplicate_{key}:{identity}')
    return frame.drop(index=conflicts)
