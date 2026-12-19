"""Run-local configuration and emission reporting scope.

The snapshot holds an immutable serialization of trusted, in-process settings.
It is never loaded from disk or an external pickle. Deserializing yields an
independent dict, preserving tuple keys, Paths, lists and tuple option values.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import pickle
from typing import Any, Mapping


@dataclass(frozen=True)
class RunConfiguration:
    _payload: bytes

    @classmethod
    def capture(cls, settings: Mapping[str, Any]) -> "RunConfiguration":
        return cls(pickle.dumps(dict(settings), protocol=5))

    def as_dict(self) -> dict[str, Any]:
        return pickle.loads(self._payload)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self._payload).hexdigest()


def emission_reporting_years(active_years, *, fast: bool, target_year: int,
                             baseline_year: int = 2020) -> list[int]:
    """Keep the comparison baseline in fast output without other reports.

    This controls emission outputs, not dynamic carbon-pool simulation years.
    A missing target is an error rather than a silently empty fast result.
    """
    years = sorted({int(year) for year in active_years})
    if not fast:
        return years
    target = int(target_year)
    if target not in years:
        raise ValueError(f"Fast emission target year {target} is absent from active years {years}")
    return sorted({year for year in years if year in {int(baseline_year), target}})


def filter_emission_years(frame, years):
    """Filter a module activity/output table without mutating shared cache data."""
    import pandas as pd
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return frame
    column = next((col for col in frame if str(col).lower() == 'year'), None)
    if column is None:
        raise ValueError("Emission activity/output table has no year column")
    return frame.loc[pd.to_numeric(frame[column], errors='coerce').isin(years)].copy()


def baseline_configuration_signature(settings: Mapping[str, Any]) -> str:
    """Settings that change prepared baseline nodes or historical activities.

    Scenario actions and solver/output options can vary while reusing these
    data. Temperature calibration, feed scheme and land source cannot.
    """
    keys = ('feed_requirement_scheme', 'base_land_cover_source',
            'temperature_region', 'temperature_variable', 'temperature_model',
            'temperature_model_aggregation')
    values = {key: settings.get(key) for key in keys}
    values['temperature_scenario'] = settings.get('temperature_scenario') or settings.get('sspdb_scenario')
    values['temperature_strict'] = bool(settings.get('temperature_strict', True))
    return RunConfiguration.capture(values).sha256
