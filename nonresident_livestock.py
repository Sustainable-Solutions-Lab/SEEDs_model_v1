"""Explicit imported-for-slaughter scope, independent of resident herd feed.

This is an evidence-driven exception, never a deduction from positive meat
output and absent/zero stock. Throughput does not identify a standing herd.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pasture_luc_accounts import normalize_m49

POLICY = 'imported_slaughter_excluded_from_resident_herd'
META = ['nonresident_policy', 'nonresident_source_id', 'nonresident_source_locator',
        'nonresident_reference_year', 'nonresident_product_scope',
        'nonresident_animal_origin']
OPTIONAL_META = ['nonresident_source_sha256']
KEY = ['M49_Country_Code', 'livestock_commodity']


def _metadata_mask(frame):
    if not set(META) <= set(frame):
        return pd.Series(False, index=frame.index)
    return (frame.nonresident_policy.eq(POLICY) &
        frame.nonresident_source_id.fillna('').astype(str).str.strip().ne('') &
        frame.nonresident_source_locator.fillna('').astype(str).str.strip().ne('') &
        pd.to_numeric(frame.nonresident_reference_year, errors='coerce').eq(2020) &
        frame.nonresident_product_scope.eq('meat') &
        frame.nonresident_animal_origin.eq('imported_for_slaughter'))


def nonresident_scope_mask(accounts):
    """Accept only an explicitly sourced zero-resident, zero-feed account."""
    required = {'stock2020', 'parent_stock2020', 'annual_total_dmi_kg', 'output_t_2020'}
    if not required <= set(accounts):
        return pd.Series(False, index=accounts.index)
    return (_metadata_mask(accounts) & accounts.stock2020.eq(0) &
            accounts.parent_stock2020.eq(0) & accounts.annual_total_dmi_kg.eq(0) &
            accounts.output_t_2020.gt(0))


def apply_nonresident_slaughter_scope(accounts, evidence):
    """Preserve meat mass and replace allocated lifetime feed only with proof.

    Evidence has KEY plus year, resident_stock_head, product_scope,
    animal_origin, source_id, source_locator. Resident stock must already have
    been independently reconciled to an observed zero. This function cannot
    create that zero or convert imported slaughter heads into inventory.
    """
    a, e = accounts.copy(), evidence.copy()
    needed = set(KEY + ['year', 'resident_stock_head', 'product_scope',
                        'animal_origin', 'source_id', 'source_locator'])
    if not needed <= set(e) or e.duplicated(KEY).any() or a.duplicated(KEY).any():
        raise ValueError('Invalid or duplicate nonresident livestock evidence')
    for row in e.itertuples(index=False):
        if (row.year != 2020 or row.resident_stock_head != 0 or
            row.product_scope != 'meat' or row.animal_origin != 'imported_for_slaughter'):
            raise ValueError('Nonresident exception requires dated zero resident stock and imported slaughter')
        if any(pd.isna(v) or not str(v).strip() for v in [row.source_id, row.source_locator]):
            raise ValueError('Nonresident exception requires source and locator')
        mask = (a.M49_Country_Code.map(normalize_m49).eq(normalize_m49(row.M49_Country_Code)) &
                a.livestock_commodity.eq(row.livestock_commodity))
        if mask.sum() != 1:
            raise ValueError('Nonresident evidence does not identify exactly one account')
        idx = a.index[mask][0]
        if (a.at[idx, 'stock2020'] != 0 or a.at[idx, 'parent_stock2020'] != 0 or
                not a.at[idx, 'output_t_2020'] > 0):
            raise ValueError('Nonresident scope requires independently observed zero stock and positive meat')
        a.at[idx, 'annual_total_dmi_kg_before_nonresident_scope'] = a.at[idx, 'annual_total_dmi_kg']
        a.at[idx, 'nonresident_policy'] = POLICY
        a.at[idx, 'nonresident_source_id'] = str(row.source_id)
        a.at[idx, 'nonresident_source_locator'] = str(row.source_locator)
        a.at[idx, 'nonresident_reference_year'] = 2020
        a.at[idx, 'nonresident_product_scope'] = row.product_scope
        a.at[idx, 'nonresident_animal_origin'] = row.animal_origin
        a.at[idx, 'annual_total_dmi_kg'] = 0.
        a.at[idx, 'annual_dmi_kg_per_head'] = np.nan
        a.at[idx, 'feed_dm_kg_per_t_output'] = 0.
        a.at[idx, 'feed_dm_kg_per_kg_output'] = 0.
        # Original source DM is retained for the before/after audit; multiplying
        # it by zero prevents it re-entering recipe/category/land totals.
        a.at[idx, 'year_multiplier'] = 0.
        a.at[idx, 'estimation_method'] = POLICY
        a.at[idx, 'activity_type'] = 'nonresident_slaughter'
        a.at[idx, 'readiness'] = 'nonresident_slaughter_scope_reconciled'
    return a


def nonresident_stock_reference(frame, *, commodity_col='livestock_commodity', stock_col=None):
    """Convert sourced stock metadata into the explicit GLE scenario contract."""
    if not _metadata_mask(frame).any():
        return {}
    stock_col = stock_col or ('stock2020' if 'stock2020' in frame else 'stock_head')
    if stock_col not in frame or commodity_col not in frame:
        raise ValueError('Nonresident stock contract lacks stock or commodity')
    rows = frame.loc[_metadata_mask(frame)].copy()
    if not rows[stock_col].eq(0).all():
        raise ValueError('Nonresident metadata conflicts with positive/missing resident stock')
    keys = ['M49_Country_Code', commodity_col]
    if rows.duplicated(keys).any():
        raise ValueError('Duplicate nonresident stock contract')
    return {(normalize_m49(r['M49_Country_Code']), str(r[commodity_col])): dict(
        policy=POLICY, reference_year=2020, resident_stock_head=0.,
        product_scope='meat', animal_origin='imported_for_slaughter',
        source_id=r['nonresident_source_id'], source_locator=r['nonresident_source_locator'])
        for r in rows.to_dict('records')}


def validated_nonresident_keys(reference):
    """Reject malformed exemptions; policy strings alone are insufficient."""
    keys = set()
    for key, data in (reference or {}).items():
        if (not isinstance(key, tuple) or len(key) != 2 or not isinstance(data, dict) or
            data.get('policy') != POLICY or data.get('reference_year') != 2020 or
            data.get('resident_stock_head') != 0 or data.get('product_scope') != 'meat' or
            data.get('animal_origin') != 'imported_for_slaughter' or
            any(not isinstance(data.get(k), str) or not data[k].strip()
                for k in ['source_id', 'source_locator'])):
            raise ValueError('Invalid sourced nonresident livestock contract')
        keys.add((normalize_m49(key[0]), str(key[1])))
    return keys
