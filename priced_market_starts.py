"""Select independently audited land-market coordinates. Never grant solver acceptance."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


def select_priced_start(directory: Path, fingerprint: str, names: list[str], prices: dict,
                        *, allow_nearby: bool) -> tuple[dict[str, float] | None, dict]:
    catalog = directory / "priced_starts.json"
    if not catalog.is_file():
        return None, {"selection": "no_catalog"}
    records = json.loads(catalog.read_text(encoding="utf-8"))
    order = hashlib.sha256("\n".join(names).encode()).hexdigest()
    exact = fingerprint in records
    key = fingerprint
    ratio = 1.
    if not exact:
        levels = set(map(float, prices.values()))
        if not allow_nearby or len(levels) != 1 or min(levels) <= 0:
            return None, {"selection": "no_exact_match"}
        requested = levels.pop()
        compatible = [(abs(float(r["price"]) - requested), k) for k, r in records.items()
                      if r["order"] == order and r["year"] == max(map(int, prices))
                      and abs(float(r["price"]) - requested) < requested]
        if not compatible:
            return None, {"selection": "no_compatible_price"}
        key = min(compatible)[1]
        ratio = float(records[key]["price"]) / requested
    record = records[key]
    path = directory / f"{key}.npz"
    if (record["matrix_fingerprint"] != key or not math.isfinite(ratio) or ratio <= 0 or record["order"] != order
            or set(record["failures"]) != {"linear", "nonlinear", "bounds", "sos"}
            or any(record["failures"].values()) or record["checked"]["bounds"] != len(names)
            or not record["run_id"] or hashlib.sha256(path.read_bytes()).hexdigest() != record["point_sha256"]):
        raise ValueError(f"Invalid priced market start or audit record in {path}")
    with np.load(path, allow_pickle=False) as saved:
        values = saved["value"]
        if (f"{int(saved['fingerprint']) & 0xffffffff:08x}" != key
                or str(saved["name_sha256"]) != order or values.shape != (len(names),)
                or not np.isfinite(values).all()):
            raise ValueError(f"Priced market start differs from audited coordinates in {path}")
    return dict(zip(names, values, strict=True)), {
        "selection": "exact" if exact else "nearby", "fingerprint": key,
        "source_run": record["run_id"], "price_fraction": ratio, "sha256": record["point_sha256"],
    }
