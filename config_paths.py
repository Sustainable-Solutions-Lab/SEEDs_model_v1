"""Runtime path API. Environment variables override the central JSON roots."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from run_settings import code_root, settings


def get_code_root() -> str:
    return str(code_root())


def get_input_base() -> str:
    return settings("roots", "INPUT_ROOT")


def get_src_base() -> str:
    return settings("roots", "SRC_ROOT")


def get_local_work_root() -> str:
    return settings("roots", "WORK_ROOT")


def get_feed_reference_base() -> str:
    return settings("roots", "FEED_ROOT")


def get_luh2_data_base() -> str:
    return settings("roots", "LUH2_ROOT")


def get_data_path(name: str) -> str:
    return settings("data_paths", name)


def get_results_base(scenario: Optional[str] = None) -> str:
    base = Path(settings("roots", "OUTPUT_ROOT"))
    return str(base / scenario if scenario else base)


def workflow_output(key: str) -> Path:
    return Path(get_results_base()) / settings("outputs", key)


def require_results_child(path: str | Path, *, legacy_output_root: Path | None = None) -> Path:
    """Resolve a workflow directory below the configured results or legacy output root."""
    resolved = Path(path).expanduser().resolve()
    roots = (Path(get_results_base()).resolve(),
             Path(legacy_output_root if legacy_output_root is not None
                  else Path(get_code_root()) / "output").resolve())
    if not any(resolved != root and resolved.is_relative_to(root) for root in roots):
        raise ValueError("Output must be a strict child of Code/output or the configured results root; "
                         f"allowed roots: {roots}; got {resolved}")
    return resolved
