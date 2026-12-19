"""Source-pinned primary-crop uses inside the historical FBS nonfood ledger.

These quantities partition existing nonfood uses; they are not additional
historical production, final-fuel energy, or a future production upper bound.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd


def load_historical_crop_reference(path, *, base_year, universe, legacy):
    raw=Path(path).read_bytes()
    from io import BytesIO
    frame=pd.read_csv(BytesIO(raw),dtype={'country':str,'commodity':str})
    columns={'country','commodity','year','quantity_t','source','basis'}
    missing=columns-set(frame)
    if missing:raise ValueError('Historical bioenergy crop reference missing columns: '+str(sorted(missing)))
    if frame.empty:raise ValueError('Historical bioenergy crop reference is empty')
    for column in ['country','commodity','source','basis']:
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq('').any():
            raise ValueError('Historical bioenergy crop reference missing '+column)
    for column in ['quantity_t','year']:
        frame[column]=pd.to_numeric(frame[column],errors='raise')
        if not np.isfinite(frame[column]).all():raise ValueError('Nonfinite historical bioenergy '+column)
    if not frame.year.eq(int(base_year)).all():raise ValueError('Historical crop reference must use the actual model base year')
    if frame.quantity_t.lt(0).any():raise ValueError('Negative historical bioenergy primary-crop use')
    if frame.duplicated(['country','commodity']).any():raise ValueError('Duplicate historical bioenergy primary-crop account')
    if not frame.country.isin(universe.countries).all():raise ValueError('Historical crop reference country outside model universe')
    if not frame.commodity.isin(universe.commodities).all():raise ValueError('Historical crop reference commodity outside model universe')
    values={(r.country,r.commodity):float(r.quantity_t) for r in frame.itertuples(index=False)}
    sources=frame.set_index(['country','commodity'])
    rows=[]
    for key in sorted(set(legacy)|set(values)):
        old=float(legacy.get(key,0.));new=values.get(key,0.)
        row=dict(country=key[0],commodity=key[1],year=int(base_year),legacy_primary_use_t=old,
                 reconciled_primary_use_t=new,difference_t=new-old,
                 source='not_identified_in_primary_reference; retained_in_other_nonfood_use',basis='no_primary_BIO_debit')
        if key in sources.index:
            row.update(source=sources.loc[key,'source'],basis=sources.loc[key,'basis'],
                       source_area=sources.at[key,'source_area'] if 'source_area' in sources else None)
        rows.append(row)
    return values,pd.DataFrame(rows),dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),
        reference_year=int(base_year),primary_account_count=len(values),quantity_basis='primary_crop_t_inside_existing_nonfood')


def reconcile_primary_uses(quantities, audit, fbs, year, *, market_fbs=None):
    """Match historical energy estimates to productive FBS uses after observed trade."""
    keys = ['country', 'commodity']
    if audit.empty:
        audit = pd.DataFrame([dict(country=c, commodity=j, reconciled_primary_use_t=v,
                                   legacy_primary_use_t=v, basis='historical_feedstock_bridge')
                              for (c, j), v in quantities.items()])
    frame = audit.rename(columns={'reconciled_primary_use_t': 'source_estimate_t'}).copy()
    fields = ['processing_t', 'other_uses_t', 'losses_t','domestic_supply_t', 'use_total_t', 'fbs_import_t', 'fbs_export_t']
    fields.extend(c for c in ['unclassified_source_t', 'nonfood_balance_basis'] if c in fbs)
    observed = fbs.loc[fbs.year.eq(year), keys + fields]
    frame = frame.merge(observed, on=keys, how='left', validate='one_to_one')
    # FBS domestic supply already includes imports. Only processing, other
    # nonfood uses and an identified unallocated supply surplus can contain BIO.
    def productive_use(accounts):
        components = accounts[['processing_t', 'other_uses_t']].copy()
        surplus = (accounts.domestic_supply_t - accounts.use_total_t).clip(lower=0)
        if 'unclassified_source_t' in accounts:
            surplus = accounts.unclassified_source_t.combine_first(surplus)
        components['unclassified_supply_t'] = surplus
        return components.sum(axis=1, min_count=1)

    cap = productive_use(frame)
    frame['source_eligible_primary_use_t'] = cap
    if market_fbs is not None:
        market = market_fbs.loc[market_fbs.year.eq(year), keys + ['processing_t','other_uses_t','losses_t',
                                 'domestic_supply_t','use_total_t']].set_index(keys, verify_integrity=True)
        market_cap = productive_use(market)
        frame = frame.join(market_cap.rename('market_eligible_primary_use_t'), on=keys)
        frame = frame.join(market.losses_t.rename('market_losses_t'), on=keys)
        cap = np.minimum(frame.source_eligible_primary_use_t, frame.market_eligible_primary_use_t)
    frame['eligible_primary_use_t'] = cap
    frame['local_embedded_t'] = np.minimum(frame.source_estimate_t, cap.fillna(0.))
    assigned = frame.local_embedded_t.copy()
    pending = frame.source_estimate_t - assigned
    # OECD national totals stay within country. Only explicit regional proxies
    # can move between countries. Preserve SUA country-specific oil/crushing ratios.
    block = frame.country.copy()
    regional = frame.basis.str.startswith('OECD_region_remainder', na=False)
    if regional.any():
        block.loc[regional] = frame.loc[regional, 'source_area']
    coarse = ['Barley', 'Millet', 'Oats', 'Rye', 'Sorghum']
    roots = ['Cassava', 'Potatoes', 'Sweetpotato']
    group = frame.commodity.replace(dict.fromkeys(coarse, 'CPC_0114T0119') | dict.fromkeys(roots, 'CPC_0151T0155'))
    movable = frame.basis.str.contains('national_primary_scope_FBS_nonfood_capacity_mix', regex=False, na=False)
    for category in (frame.commodity, group):
        groups = [block, category]
        need = pending.where(movable, 0.)
        room = (cap - assigned).clip(lower=0).where(movable, 0.).fillna(0.)
        total_need = need.groupby(groups).transform('sum')
        total_room = room.groupby(groups).transform('sum')
        transferred = np.minimum(total_need, total_room)
        assigned += room.div(total_room.where(total_room.gt(0))).fillna(0.) * transferred
        pending -= need.div(total_need.where(total_need.gt(0))).fillna(0.) * transferred
    frame['reconciled_primary_use_t'] = assigned
    frame['reallocated_in_t'] = assigned - frame.local_embedded_t
    frame['unmatched_source_t'] = pending
    frame['reallocated_out_t'] = frame.source_estimate_t - frame.local_embedded_t - pending
    frame['difference_t'] = assigned - frame.legacy_primary_use_t
    frame['year'] = year
    totals = frame.groupby([block, group])[['source_estimate_t','reconciled_primary_use_t','unmatched_source_t']].sum()
    if not np.allclose(totals.source_estimate_t, totals.reconciled_primary_use_t + totals.unmatched_source_t,
                       rtol=1e-12, atol=1e-6) or (assigned > cap.fillna(0.) + 1e-6).any():
        raise ValueError('Historical BIO reconciliation violates source totals or productive-use capacity')
    matched = {(r.country, r.commodity): float(r.reconciled_primary_use_t) for r in
               frame.loc[frame.reconciled_primary_use_t.gt(0)].itertuples(index=False)}
    return matched, frame
