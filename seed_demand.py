"""Country/crop seed input coefficients from unscaled reference-year use."""
from __future__ import annotations
from typing import Any
import math
import pandas as pd



def load_seed_reference_components(paths, universe, *, components=None):
    """Unscaled seed from the same mapped ledger used for food/feed/residual."""
    from S2_0_load_data import build_demand_components_from_fbs
    from item_dictionary import load_item_dictionary
    if components is None:
        components=build_demand_components_from_fbs(paths.fbs_csv,universe,dict_v3_path=paths.dict_v3_path)
    crops={c for c,v in load_item_dictionary(paths.dict_v3_path).property('Item_Cat2').items() if str(v).lower()=='crop'}
    # FBS "Seed" also contains reproductive uses such as eggs for hatching.
    out=components[components.commodity.isin(crops)|components.seed_t.gt(0)].copy()
    out['raw_fbs_seed_t']=out.seed_t
    return out


def calibrate_seed_coefficients(nodes: list[Any], components: pd.DataFrame, *, base_year: int,
                                crop_commodities: set[str], fallback_seed: dict | None = None) -> pd.DataFrame:
    # Keep audit frames on the caller's input. Pandas propagates attrs through
    # masks/comparisons, which otherwise deep-copies the full source ledger for
    # every country/crop lookup. This public constructor shares only values.
    components = pd.DataFrame(components, copy=False)
    base = {(str(n.country), str(n.commodity)): n for n in nodes if int(n.year)==base_year}
    source_lookup = {}
    if 'seed_source' in components:
        first = components.loc[components.year.eq(base_year),
            ['country', 'commodity', 'seed_source']].drop_duplicates(
                ['country', 'commodity'], keep='first')
        # Preserve the first row even when its source is NaN/None; groupby.first
        # would silently select a later nonmissing source and change provenance.
        source_lookup = {(row.country, row.commodity): row.seed_source
                         for row in first.itertuples(index=False)}
    raw = components[components.year.eq(base_year)].groupby(['country','commodity']).seed_t.sum(min_count=1).to_dict() if (
        isinstance(components,pd.DataFrame) and not components.empty and 'seed_t' in components
    ) else {}
    rows=[]
    for (country,commodity),node in base.items():
        seed=raw.get((country,commodity))
        if commodity not in crop_commodities and not (seed is not None and seed>0):continue
        source='FBS_unscaled_seed_t'
        if (country, commodity) in source_lookup:
            source=str(source_lookup[(country, commodity)])
        if seed is None or not math.isfinite(float(seed)):
            seed=(fallback_seed or {}).get((country,commodity))
            source='unscaled_total_use_times_seed_share' if seed is not None else 'missing_seed_account'
        q=float(node.Q0)
        seed=float(seed) if seed is not None else math.nan
        fixed=0.
        if not math.isfinite(seed) or seed < 0:
            coef=math.nan; status='missing_seed_account'
        elif commodity not in crop_commodities:
            coef=0.;fixed=seed;status='fixed_non_crop_reproductive_use'
        elif q > 0:
            coef=seed/q; status='calibrated'
        elif seed == 0:
            coef=math.nan; status='zero_reference_production'
        else:
            coef=math.nan;fixed=seed;status='positive_seed_zero_production'
        rows.append(dict(country=country,commodity=commodity,base_year=base_year,production_t=q,
                         seed_t=seed,seed_coefficient=coef,fixed_seed_t=fixed,source=source,status=status))
    return pd.DataFrame(rows)


def assign_seed_coefficients(nodes: list[Any], audit: pd.DataFrame) -> None:
    """Assign only identified coefficients; missing new production fails closed.

    Zero production and zero seed has no identifiable ratio. It is marked as
    uncalibrated (rather than given zero intensity) and future production is
    disallowed until an explicit coefficient is provided.
    """
    if audit.empty:
        return
    lookup=audit.set_index(['country','commodity']).to_dict('index')
    for n in nodes:
        row=lookup.get((str(n.country),str(n.commodity)))
        if row is None: continue
        n.meta=n.meta or {}
        coefficient=row['seed_coefficient']
        n.meta['seed_coefficient']=float(coefficient) if math.isfinite(coefficient) else 0.0
        n.meta['seed_reference_t']=float(row['seed_t']) if math.isfinite(row['seed_t']) else 0.0
        n.meta['seed_fixed_reference_t']=float(row.get('fixed_seed_t',0.))
        n.meta['seed_coefficient_unidentified']=not math.isfinite(coefficient)
