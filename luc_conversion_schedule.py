"""Prescribed conversion schedules shared by optimization and carbon reporting.

These allocate an endpoint area, not an economic transition path. Response
timescales and within-year timing belong to the separate carbon response kernel.
"""
import math


_ALIASES = {
    'none': 'endpoint', 'off': 'endpoint', 'legacy': 'endpoint',
    'target': 'endpoint', 'target_year': 'endpoint', 'endpoint': 'endpoint',
    'endpoint_only': 'endpoint', 'single_year': 'endpoint',
    'linear': 'linear_to_target', 'linear_to_target': 'linear_to_target',
    'annual_linear': 'linear_to_target',
    'front': 'front_loaded', 'early': 'front_loaded',
    'front_loaded': 'front_loaded', 'early_transition': 'front_loaded',
    'back': 'back_loaded', 'late': 'back_loaded',
    'back_loaded': 'back_loaded', 'late_transition': 'back_loaded',
    'smooth': 'smoothstep', 'smoothstep': 'smoothstep',
    's_curve': 'smoothstep', 'scurve': 'smoothstep',
}


def normalize_path_mode(value):
    raw = 'endpoint' if value is None else str(value).strip().lower()
    if raw not in _ALIASES:
        raise ValueError(f'Unknown LUC accounting path {value!r}; no endpoint fallback')
    return _ALIASES[raw]


def _finite(value, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be a finite number, not bool')
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a finite number') from exc
    if not math.isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def integer_year(value, name='year'):
    number = _finite(value, name)
    if number != int(number):
        raise ValueError(f'{name} must be an integer')
    return int(number)


def shape_power(value=2.0):
    result = _finite(value, 'luc_accounting_path_shape_power')
    if result < 1:
        raise ValueError('luc_accounting_path_shape_power must be >= 1')
    return result


def cumulative_progress(x, mode, power=2.0):
    mode = normalize_path_mode(mode)
    p = shape_power(power)
    x = max(0.0, min(1.0, _finite(x, 'schedule progress')))
    if mode == 'endpoint':
        return float(x == 1.0)
    if mode == 'front_loaded':
        return 1.0 if x == 1 else -math.expm1(p * math.log1p(-x))
    if mode == 'back_loaded':
        return x ** p
    if mode == 'smoothstep':
        return x * x * (3.0 - 2.0 * x)
    return x


def year_shares(*, base_year, target_year, mode, power=2.0):
    """Return (calendar year, annual area fraction, cumulative area fraction)."""
    base = integer_year(base_year, 'base_year')
    target = integer_year(target_year, 'target_year')
    if target <= base:
        raise ValueError('target_year must be later than base_year')
    mode = normalize_path_mode(mode)
    power = shape_power(power)
    if mode == 'endpoint':
        return [(target, 1.0, 1.0)]
    rows = []
    previous = 0.0
    for year in range(base + 1, target + 1):
        progress = cumulative_progress((year - base) / (target - base), mode, power)
        share = progress - previous
        if share < 0 or not math.isfinite(share):
            raise ArithmeticError('LUC conversion schedule must be finite and monotone')
        rows.append((year, share, progress))
        previous = progress
    if not math.isclose(math.fsum(r[1] for r in rows), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ArithmeticError('LUC conversion schedule does not conserve endpoint area')
    return rows
