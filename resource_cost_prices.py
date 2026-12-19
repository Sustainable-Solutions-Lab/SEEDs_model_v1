"""Bridge absolute 2017 USD costs to the commodity units of the market calibration."""
from __future__ import annotations
from config_paths import get_data_path

import hashlib
import math
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from config_paths import get_input_base


DEFAULT_REFERENCE = Path(get_data_path('resource_cost_prices_v1_csv'))


def reference_sha256(reference_path: str | Path | None = None) -> str:
    return hashlib.sha256(Path(reference_path or DEFAULT_REFERENCE).read_bytes()).hexdigest()


def load_resource_cost_price_reference(*, base_year: int, native_prices: Mapping[str, float],
                                       price_workbook: str | Path, rho_wood: float,
                                       reference_path: str | Path | None = None) -> pd.DataFrame:
    """Read the exact-year, source-linked conversion for the active native prices."""
    path = Path(reference_path or DEFAULT_REFERENCE)
    frame = pd.read_csv(path, float_precision="round_trip")
    required = {"commodity", "year", "legacy_p0", "source_usd2017", "source_quantity_unit",
                "observation_basis", "price_workbook_sha256"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Resource cost price reference {path} lacks columns {sorted(missing)}")
    if frame.duplicated(["commodity", "year"]).any() or frame[["commodity", "year"]].isna().any().any():
        raise ValueError(f"Resource cost price reference {path} requires unique commodity/year keys")
    if not native_prices:
        raise ValueError("No calibrated native prices available to match the resource cost reference")
    workbook_digest = hashlib.sha256(Path(price_workbook).read_bytes()).hexdigest()
    selected = frame.loc[frame["year"].eq(base_year) & frame["commodity"].isin(native_prices)].copy()
    if missing := set(native_prices).difference(selected["commodity"]):
        raise ValueError(f"Resource cost price reference lacks exact year {base_year} for {sorted(missing)}")
    if not selected["price_workbook_sha256"].eq(workbook_digest).all():
        raise ValueError(f"Resource cost price reference does not match price workbook SHA256 {workbook_digest}")
    if selected["observation_basis"].fillna("").str.strip().eq("").any():
        raise ValueError("Every resource cost price requires its source observation or imputation basis")
    values = selected[["legacy_p0", "source_usd2017"]].to_numpy(dtype=float)
    if not (np.isfinite(values) & (values > 0)).all():
        raise ValueError("Resource cost prices and calibrated native references must be finite and positive")
    matched = np.isclose(selected["legacy_p0"], selected["commodity"].map(native_prices),
                         atol=0, rtol=1e-11)
    if not matched.all():
        raise ValueError(f"Resource cost reference native P0 mismatch for {selected.loc[~matched, 'commodity'].tolist()}")
    # The forestry production account is dry mass; its source series is quoted per cubic metre.
    units = selected["source_quantity_unit"]
    wood = selected["commodity"].eq("Roundwood")
    compatible = (wood & units.isin(["m3", "tDM"])) | (~wood & units.eq("t"))
    if not compatible.all():
        raise ValueError(f"Incompatible resource cost quantity units for {selected.loc[~compatible, 'commodity'].tolist()}")
    selected["model_quantity_unit"] = units.mask(wood, "tDM")
    selected["usd2017_per_model_unit"] = selected["source_usd2017"]
    if units.eq("m3").any():
        if not math.isfinite(rho_wood) or rho_wood <= 0:
            raise ValueError("Roundwood resource cost requires positive dry tonnes per cubic metre")
        selected.loc[units.eq("m3"), "usd2017_per_model_unit"] /= rho_wood
    return selected.sort_values("commodity").reset_index(drop=True)
