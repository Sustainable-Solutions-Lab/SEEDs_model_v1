"""Consume S4 summaries only after the existing on-disk run validation."""
from pathlib import Path
import pandas as pd


def validated_summary_frame(summary_sink, validation, path, artifact_validator):
    """Return a detached same-generation frame, or None to use the CSV path."""
    if not summary_sink or validation is None or not validation.allowed:
        return None
    if summary_sink.get("accepted") is not True:
        return None
    for field in ("run_id", "scenario_id"):
        if summary_sink.get(field) != getattr(validation, field):
            return None
    status = summary_sink.get("run_status") or {}
    if status.get("pipeline_status") != "completed" or status.get("run_id") != validation.run_id:
        return None
    frame = summary_sink.get(Path(path).stem)
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    for field in ("run_id", "scenario_id"):
        if field not in frame or not frame[field].fillna("").astype(str).eq(getattr(validation, field)).all():
            return None
    if not artifact_validator(Path(path), validation):
        return None
    return frame.copy()
