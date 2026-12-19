"""Cost-consistent origin mix for the model's aggregate world import pool.

This is an aggregate pool, not an observed bilateral network. Source weights
come from the reconciled historical export ledger; zero exports stay zero.
The initial cost benchmark has no transport/tariff wedge. ESUBM is read from
the existing GTAP-based input, separately from domestic/import ESUBD.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SourceCES:
    regions: tuple[str, ...]
    shares: tuple[float, ...]
    sigma: float
    reference_price: float = 1.0

    def hicks(self, prices: np.ndarray) -> tuple[float, np.ndarray]:
        """Unit cost and tonnes of each origin per import-index unit."""
        log_relative = np.log(np.asarray(prices) / self.reference_price)
        power = 1.0 - self.sigma
        shares = np.asarray(self.shares)
        if abs(power) < 1e-8:
            log_cost = float(shares @ log_relative)
        else:
            terms = np.log(shares) + power * log_relative
            peak = float(terms.max())
            log_cost = (peak + math.log(float(np.exp(terms - peak).sum()))) / power
        cost = self.reference_price * math.exp(log_cost)
        quantities = shares * np.exp(self.sigma * (log_cost - log_relative))
        return cost, quantities

    def derivatives(self, prices: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        """Cost, its gradient, and the Hicksian origin-demand Jacobian."""
        cost, h = self.hicks(prices)
        jacobian = self.sigma * (np.outer(h, h) / cost - np.diag(h / prices))
        return cost, h, jacobian


def source_pools_from_ledger(ledger: pd.DataFrame, elasticities: dict[str, float],
                             *, price_reference: dict[str, float] | None = None
                             ) -> dict[str, SourceCES]:
    """Validate the external calibration once; return typed pool accounts."""
    required = {'region', 'commodity', 'exports', 'imports'}
    if not required.issubset(ledger.columns):
        raise ValueError(f'Source calibration requires columns {sorted(required)}')
    if ledger.duplicated(['region', 'commodity']).any():
        raise ValueError('Source calibration contains duplicate country/commodity accounts')
    flow = ledger[['exports', 'imports']].to_numpy(dtype=float)
    if not np.isfinite(flow).all() or (flow < 0).any():
        raise ValueError('Source calibration requires finite nonnegative trade')
    pools = {}
    for commodity, frame in ledger.groupby('commodity', sort=True):
        total_exports = float(frame.exports.sum())
        total_imports = float(frame.imports.sum())
        if abs(total_exports - total_imports) > 1e-9 * max(1., total_exports, total_imports):
            raise ValueError(f'Unbalanced reference trade for {commodity}')
        if total_exports <= 0:
            raise ValueError(f'No observed export origins for {commodity}; explicit entry calibration required')
        sigma = float(elasticities.get(commodity, math.nan))
        reference = float((price_reference or {}).get(commodity, 1.))
        if not math.isfinite(sigma) or sigma <= 0 or not math.isfinite(reference) or reference <= 0:
            raise ValueError(f'Invalid or missing source elasticity/reference price for {commodity}')
        origins = frame.loc[frame.exports > 0].sort_values('region')
        pools[commodity] = SourceCES(tuple(origins.region.astype(str)),
            tuple(origins.exports.to_numpy(dtype=float) / total_exports), sigma, reference)
    return pools


def nested_physical_mix(account, domestic_price: float, import_price: float,
                        import_mass_factor: float) -> tuple[float, float, float]:
    """Cost, imported physical share, composite units per physical tonne.

The first CES nest consumes import *index units*, not physical tonnes.
Multiplying its import Hicks coefficient by the origin pool's mass factor
preserves both physical mass and expenditure when relative source prices move.
"""
    cost, domestic, imports = account.hicks(domestic_price, import_price)
    physical_factor = domestic + imports * import_mass_factor
    return cost, imports * import_mass_factor / physical_factor, 1. / physical_factor
