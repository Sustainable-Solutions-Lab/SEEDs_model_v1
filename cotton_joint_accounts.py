"""Seed-cotton farm, ginning coproducts and lint trade on a common raw-equivalent basis."""
from __future__ import annotations
from config_paths import get_data_path
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
from config_paths import get_input_base


@dataclass(frozen=True)
class CottonReference:
    conversion: pd.DataFrame
    base: pd.DataFrame


@lru_cache(maxsize=2)
def load_cotton_reference(directory: Path | None = None) -> CottonReference:
    directory = Path(directory) if directory else Path(get_data_path('cotton_joint_20261201'))
    manifest = json.loads((directory/'manifest.json').read_text())
    for name,digest in manifest['files'].items():
        if sha256((directory/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Cotton source table differs from the registered release: {name}')
    conv = pd.read_csv(directory/'conversions.csv').set_index(['country','year'],verify_integrity=True)
    base = pd.read_csv(directory/'base_joint_accounts.csv').set_index('country',verify_integrity=True)
    rates = conv[['lint_t_per_raw_t','seed_t_per_raw_t']]
    factors = conv[['raw_t_per_imported_lint_t','raw_t_per_domestic_lint_t']]
    if (not np.isfinite(rates).all().all() or (rates<=0).any().any() or (rates.sum(axis=1)>1.+1e-12).any()
            or not np.isfinite(factors).all().all() or (factors<1).any().any()):
        raise ValueError('Cotton ginning or embodied-lint conversions violate physical mass bounds')
    if set(base.index)!=set(conv.index.get_level_values('country')):
        raise ValueError('Cotton farm and conversion references cover different countries')
    return CottonReference(conv,base)


def cotton_market_history(reference: CottonReference, nodes, imports, exports, hist_end: int) -> pd.DataFrame:
    """Keep stock, residual and processing discrepancies distinct from annual textile demand."""
    rows=[]
    for node in nodes:
        if node.commodity!='Cotton' or node.year>hist_end:
            continue
        c,year = node.country,int(node.year)
        ref = reference.conversion.loc[c,year]
        key = (c,'Cotton',year)
        qi = ref.cb_lint_import_t if pd.notna(ref.cb_lint_import_t) else imports.get(key)
        qe = ref.cb_lint_export_t if pd.notna(ref.cb_lint_export_t) else exports.get(key)
        # A missing flow is left unobserved in the audit. Its absence contributes
        # no positive volume to the independently reported domestic-use series.
        imported = float(qi)*ref.raw_t_per_imported_lint_t if pd.notna(qi) else 0.
        exported = float(qe)*ref.raw_t_per_domestic_lint_t if pd.notna(qe) else 0.
        farm = float(node.Q0)
        domestic = ref.cb_lint_nonfood_use_t
        if pd.notna(domestic):
            demand = domestic*ref.raw_t_per_domestic_lint_t
            origin = 'FAOSTAT_nonfood_lint_use_to_raw_equivalent'
        elif pd.notna(ref.cb_lint_residual_t):
            # The CB residual is rounded to whole tonnes in these closed rows.
            # Recover an omitted use only from the balance for the same product.
            use_lint = (sum(v for v in (ref.cb_lint_production_t,ref.cb_lint_import_t) if pd.notna(v))
                - sum(v for v in (ref.cb_lint_export_t,ref.cb_lint_stock_change_t,ref.cb_lint_residual_t) if pd.notna(v)))
            if use_lint < -.500001:
                raise ValueError(f'Incomplete lint commodity balance for {key}: {use_lint} t')
            demand = max(use_lint,0.)*ref.raw_t_per_domestic_lint_t
            origin = 'closed_FAOSTAT_lint_balance_residual_rounded_to_tonne'
        elif pd.notna(ref.usda_lint_domestic_use_t):
            domestic = ref.usda_lint_domestic_use_t
            demand = domestic*ref.raw_t_per_domestic_lint_t
            origin = 'USDA_mill_use_calendar_overlap_7_12_previous_5_12_current'
        else:
            # Recover a missing use from its own commodity balance when all
            # nonzero resources have a recorded domestic disposition.
            stock = ref.cb_lint_stock_change_t
            res = ref.cb_lint_residual_t
            adjustment = ((stock if pd.notna(stock) else 0.)+(res if pd.notna(res) else 0.))*ref.raw_t_per_domestic_lint_t
            demand = farm+imported-exported-adjustment
            origin = 'farm_trade_and_observed_stocks_and_residuals'
            if demand < -1e-6:
                if year==hist_end or farm>0:
                    raise ValueError(f'Cotton nonfood use cannot be derived from the raw-equivalent balance for {key}: {demand} t')
                # No domestic harvest, use observation or identifiable stock
                # release: preserve trade and the unresolved pre-baseline use.
                demand=np.nan
                origin='unobserved_prebaseline_use_with_unexplained_lint_exports'
            else:
                demand = max(0.,demand)
        if demand<0 or (not np.isfinite(demand) and origin!='unobserved_prebaseline_use_with_unexplained_lint_exports'):
            raise ValueError(f'Invalid cotton nonfood use for {key}: {demand}')
        rows.append(dict(country=c,year=year,raw_farm_t=farm,lint_import_t=qi,lint_export_t=qe,
            raw_equivalent_import_t=imported,raw_equivalent_export_t=exported,
            nonfood_use_lint_t=domestic,nonfood_use_raw_equivalent_t=demand,
            stock_change_lint_t=ref.cb_lint_stock_change_t,statistical_residual_lint_t=ref.cb_lint_residual_t,
            raw_equivalent_supply_less_use_t=farm+imported-exported-demand,
            demand_basis=origin,raw_t_per_imported_lint_t=ref.raw_t_per_imported_lint_t,
            raw_t_per_domestic_lint_t=ref.raw_t_per_domestic_lint_t,turnout_basis=ref.turnout_basis,
            import_origin_method=ref.import_origin_method))
    return pd.DataFrame(rows)


def cotton_land_inputs(reference: CottonReference, cotton_supply_t: dict, cotton_yield_t_ha: dict,
                       *, base_year=2020) -> pd.DataFrame:
    """One farm hectare and one set of gin outputs per domestic seed-cotton harvest."""
    if base_year != 2020:
        raise ValueError('The released oilcrop/cotton land partition uses the 2020 physical reference')
    rates = reference.conversion.xs(base_year,level='year')
    rows=[]
    years = sorted({int(k[2]) for k in cotton_supply_t if k[1]=='Cotton' and int(k[2])>=base_year})
    for country,account in reference.base.iterrows():
        for year in years:
            key = (country,'Cotton',year)
            quantity = cotton_supply_t.get(key)
            if quantity is None:
                # No market can be inferred at a producer with a recorded base harvest.
                if account.raw_cotton_base_t>0:
                    raise ValueError(f'Missing domestic primary cotton market {key}')
                quantity=0.
            quantity = float(quantity)
            if not np.isfinite(quantity) or quantity<0:
                raise ValueError(f'Invalid domestic seed-cotton harvest for {key}')
            if year==base_year:
                if account.raw_cotton_base_t>0 and not np.isclose(quantity,account.raw_cotton_base_t,rtol=1e-9,atol=.001):
                    raise ValueError(f'Cotton model baseline differs from the primary-farm reference for {key}')
                area = float(account.cotton_area_base_ha) if pd.notna(account.cotton_area_base_ha) else 0.
            elif quantity>0:
                crop_yield = cotton_yield_t_ha.get(key)
                if crop_yield is None or not np.isfinite(crop_yield) or crop_yield<=0:
                    raise ValueError(f'Missing positive physical cotton farm yield for {key}')
                area = quantity/float(crop_yield)
            else:
                area=0.
            gin = rates.loc[country]
            rows.append(dict(country=country,year=year,raw_cotton_t=quantity,cotton_area_ha=area,
                cottonseed_supply_t=quantity*gin.seed_t_per_raw_t,lint_supply_t=quantity*gin.lint_t_per_raw_t,
                seed_t_per_raw_t=gin.seed_t_per_raw_t,lint_t_per_raw_t=gin.lint_t_per_raw_t,
                **account.to_dict()))
    return pd.DataFrame(rows)
