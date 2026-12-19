"""Single JSON entry point for the SEEDS model, workers and submission planners."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from string import Template
from typing import Any


MODEL_DIR = Path(__file__).resolve().parent
SERVER_LAYOUT = MODEL_DIR.parts[-2:] == ("bin", "new")
ROOT_ENV = {
    "INPUT_ROOT": "NZF_INPUT_DIR", "SRC_ROOT": "NZF_SRC_DIR", "WORK_ROOT": "NZF_TEST_ROOT",
    "OUTPUT_ROOT": "NZF_OUTPUT_DIR", "CACHE_ROOT": "NZF_RUNTIME_CACHE_DIR",
    "FEED_ROOT": "NZF_FEED_REFERENCE_DIR", "LUH2_ROOT": "NZF_LUH2_DIR",
    "START_ROOT": "NZF_MARKET_START_DIR", "SLURM_ROOT": "NZF_SLURM_OUTPUT_DIR",
    "LUCE_ROOT": "NZF_LUCE_DIR",
}
SECTIONS = {"schema_version", "roots", "model", "configured", "data_paths", "outputs",
            "scenario", "scenario_sheet", "net_zero", "initialization", "workflows", "slurm"}


def code_root() -> Path:
    return _code_root(os.environ.get("NZF_CODE_ROOT"))


@lru_cache(maxsize=4)
def _code_root(override) -> Path:
    if override:
        return Path(override).expanduser().resolve()
    for parent in (MODEL_DIR, *MODEL_DIR.parents):
        if parent.name.lower() == "code" or (parent / "input/Model_config").is_dir():
            return parent
    return MODEL_DIR.parents[1]


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number: {text}")
    return value


def _read(path: Path, expected_hash: str = "") -> dict:
    data = path.read_bytes()
    if expected_hash and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"Run configuration SHA-256 mismatch: {path}")
    doc = json.loads(data, object_pairs_hook=_unique, parse_float=_number, parse_constant=_number)
    if not isinstance(doc, dict) or type(doc.get("schema_version")) is not int or doc["schema_version"] != 1:
        raise ValueError(f"{path} requires schema_version 1")
    if unknown := doc.keys() - SECTIONS:
        raise ValueError(f"Unknown settings in {path}: {sorted(unknown)}")
    return doc


def _merge(base: dict, overlay: dict, prefix=""):
    """Merge only explicit overrides. Arrays and typed/reference values are atomic."""
    for key, value in overlay.items():
        name = prefix + key
        if key not in base and prefix in ("roots.", "model.", "scenario.", "workflows.",
                                           "data_paths.", "initialization.", "outputs.", "slurm.", "net_zero."):
            raise ValueError(f"Unknown setting: {name}")
        previous = base.get(key)
        if type(previous) is bool and type(value) is not bool:
            raise ValueError(f"{name} must be a JSON boolean")
        if key not in base and prefix.startswith("workflows.") and "$extends" not in base:
            if prefix.count(".") == 2 or prefix.endswith((".batch.", ".sampling.")):
                raise ValueError(f"Unknown workflow setting: {name}")
        if (isinstance(previous, dict) and isinstance(value, dict)
                and not ({"$ref","$path","$tuple","$omit"} & (previous.keys() | value.keys()))):
            _merge(previous, value, name + ".")
        else:
            base[key] = deepcopy(value)


@lru_cache(maxsize=1)
def _document():
    default = code_root() / "input/Model_config/run_config/run_config.json"
    selected = Path(os.environ.get("NZF_CONFIG_FILE") or default).expanduser().resolve()
    override = _read(selected, os.environ.get("NZF_CONFIG_SHA256", ""))
    complete = override.keys() == SECTIONS
    raw = override if complete else _read(default)
    if raw.keys() != SECTIONS:
        raise ValueError(f"Missing configuration sections: {sorted(SECTIONS - raw.keys())}")
    # Adapt only the shipped desktop paths. Explicit overlays, frozen jobs and
    # environment overrides retain their own roots.
    if SERVER_LAYOUT and (not complete or selected == default.resolve()):
        roots = raw["roots"]
        if roots["SLURM_ROOT"] == "${CODE_ROOT}/output/new_clear":
            roots["SLURM_ROOT"] = "${CODE_ROOT}/output/new"
        if roots["WORK_ROOT"] == "~/Temp/codex-NetZeroFood/new_clear":
            roots["WORK_ROOT"] = "${CODE_ROOT}/output/new/.work"
            if roots["OUTPUT_ROOT"] == "${WORK_ROOT}/outputs":
                roots["OUTPUT_ROOT"] = "${CODE_ROOT}/output/new"
    if not complete:
        _merge(raw, override)
    active = os.environ.get("NZF_MARKET_CALIBRATION") or raw["model"]["market_calibration"]
    if active not in ("configured", "sensitivity50"):
        raise ValueError(f"Unknown market_calibration {active!r}")
    if active == "configured":
        for key, value in raw["configured"].items():
            if value == {"$omit": True}:
                raw["model"].pop(key, None)
            else:
                raw["model"][key] = value
        if not complete:
            raw["model"].update(override.get("model", {}))
    raw["model"]["market_calibration"] = active
    if raw["roots"].keys() != ROOT_ENV.keys():
        raise ValueError(f"Invalid root names: {sorted(raw['roots'].keys() ^ ROOT_ENV.keys())}")
    return raw


def _environment():
    return (str(code_root()), *(os.environ.get(v, "") for v in ROOT_ENV.values()))


@lru_cache(maxsize=8)
def _resolved(environment):
    doc = _document()
    roots = {"CODE_ROOT": environment[0]}
    for (name, env), explicit in zip(ROOT_ENV.items(), environment[1:], strict=True):
        raw = explicit or doc["roots"][name]
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"Expected path in roots.{name} or {env}")
        path = Path(Template(raw).substitute(roots)).expanduser()
        if not path.is_absolute():
            raise ValueError(f"Use an absolute path or a root variable in roots.{name}")
        roots[name] = str(path.resolve() if explicit else path)

    def resolve(value, trail=()):
        if isinstance(value, str) and "${" in value:
            return Template(value).substitute(roots)
        if isinstance(value, list):
            return [resolve(v, trail) for v in value]
        if not isinstance(value, dict):
            return value
        if set(value) == {"$ref"}:
            ref = value["$ref"]
            if ref in trail:
                raise ValueError(f"Circular configuration reference: {ref}")
            obj = doc
            parts = ref.split(".")
            for index, part in enumerate(parts):
                if part not in obj and "$extends" in obj:
                    obj = resolve(obj, (*trail, ref))
                    for child in parts[index:]:
                        obj = obj[child]
                    return deepcopy(obj)
                obj = obj[part]
            return resolve(obj, (*trail, ref))
        if set(value) == {"$output"}:
            return str(Path(roots["OUTPUT_ROOT"]) / doc["outputs"][value["$output"]])
        if set(value) == {"$path"}:
            return Path(resolve(value["$path"], trail))
        if set(value) == {"$tuple"}:
            return tuple(resolve(value["$tuple"], trail))
        result = resolve(value["$extends"], trail) if "$extends" in value else {}
        result.update({k: resolve(v, trail) for k, v in value.items() if k != "$extends"})
        return result

    values = {key: resolve(val) for key,val in doc.items() if key not in ("configured","roots")}
    values["roots"] = roots
    model = values["model"]
    if not isinstance(model["pasture_feed_bundle"], Path):
        model["pasture_feed_bundle"] = Path(model["pasture_feed_bundle"])
    for name in ("solve","use_fao_modules","future_last_only","use_linear_model","bioenergy_enabled"):
        if type(model[name]) is not bool:
            raise ValueError(f"model.{name} must be a JSON boolean")
    if not all(type(x) is bool for x in values["initialization"].values()):
        raise ValueError("initialization flags must be JSON booleans")
    years = values["scenario"]["years_future"]
    if (not isinstance(years, list) or not years or not all(type(y) is int for y in years)
            or sorted(set(years)) != years or years[0] <= values["scenario"]["years_hist_end"]):
        raise ValueError("scenario.years_future must contain strictly increasing future years")
    for name, path in values["data_paths"].items():
        if name == "base_reference_dir" and path is None:
            continue
        if not name.endswith(("sspdb_scenario", "_mode")) and not name.startswith("use_") and (not isinstance(path, str) or not Path(path).is_absolute()):
            raise ValueError(f"data_paths.{name} must expand to an absolute path")
    if values["data_paths"]["base_reference_dir"]:
        model["base_reference_dir"] = values["data_paths"]["base_reference_dir"]
    for key, name in values["outputs"].items():
        if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts or name == ".":
            raise ValueError(f"Invalid relative output folder for {key}: {name}")
    for name, cfg in [("model",model), *values["workflows"].items()]:
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected an object for {name}")
        for section in (cfg, cfg.get("variable_effect",{}), cfg.get("mc",{})):
            for key in ("samples","mc_samples","samples_per_level","seed","mc_seed"):
                if key in section and (type(section[key]) is not int or section[key] < int("seed" not in key)):
                    raise ValueError(f"Invalid integer for {name}.{key}")
            for field in ("mc_sheet","mc_sheet_prefer"):
                if field in section and (not isinstance(section[field], str) or not section[field].strip()):
                    raise ValueError(f"Invalid worksheet name: {name}.{field}")
            bounds = section.get("sampling",{}).get("quantile_bounds")
            if bounds is not None and (not isinstance(bounds,(list,tuple)) or len(bounds) != 2
                    or any(type(q) not in (int,float) for q in bounds) or not 0 <= bounds[0] <= bounds[1] <= 1):
                raise ValueError(f"Invalid quantile_bounds for {name}")
            batch = section.get("batch",{})
            if "batch_index" in batch:
                i, count = batch["batch_index"], batch["total_batches"]
                if type(i) is not int or type(count) is not int or not 1 <= i <= count:
                    raise ValueError(f"Invalid batch index or count in {name}")
    for name, spec in values["slurm"].items():
        if isinstance(spec, dict):
            for key in ("cpus","batches","samples"):
                if type(spec[key]) is not int or spec[key] < int(key != "samples"):
                    raise ValueError(f"Invalid slurm.{name}.{key}")
    return values


def settings(section: str, key: str | None = None) -> Any:
    """Never share mutable options between model, worker, batch or merge callers."""
    result = _resolved(_environment())[section]
    return deepcopy(result if key is None else result[key])


def workflow_config(module: str) -> dict:
    return settings("workflows", module)


def freeze_settings(directory: Path, *, time_limits: dict[str, str] | None = None) -> dict[str, str]:
    """A job array and its reduction read one complete, digest-pinned document."""
    doc = deepcopy(_document())
    doc["configured"] = {}
    if time_limits:
        doc["slurm"].update(time_limits)
    doc["roots"] = {name: settings("roots",name) for name in ROOT_ENV}
    target = directory / "run_config.json"
    data = (json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    target.write_bytes(data)
    return {"NZF_CONFIG_FILE": str(target.resolve()), "NZF_CONFIG_SHA256": hashlib.sha256(data).hexdigest(),
            "NZF_MARKET_CALIBRATION": doc["model"]["market_calibration"]}
