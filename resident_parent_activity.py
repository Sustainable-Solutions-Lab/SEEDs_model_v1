"""Sourced secondary meat output whose resident flock is counted in an egg parent.

Imported slaughter and resident cull meat can share a national meat account.
That food mass is retained. Where a census identifies only a resident layer
system, its whole-flock feed and stock belong to the egg activity once. A meat
output change alone must not manufacture a second resident flock.
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from pasture_luc_accounts import normalize_m49

POLICY = 'whole_resident_flock_accounted_in_egg_parent'
SCOPE = 'layers_only_primary_resident_system'
ACTIVITY = 'resident_secondary_product'
KEY = ['M49_Country_Code', 'livestock_commodity']
META = ['resident_parent_policy', 'resident_parent_commodity',
        'resident_parent_reference_year', 'resident_parent_source_id',
        'resident_parent_source_locator', 'resident_parent_source_sha256',
        'resident_parent_system_scope', 'resident_parent_physical_stock_head']


def _metadata_mask(frame):
    if not set(META) <= set(frame):
        return pd.Series(False, index=frame.index)
    return (frame.resident_parent_policy.eq(POLICY) &
        frame.resident_parent_commodity.eq('Chickens, layers') &
        pd.to_numeric(frame.resident_parent_reference_year, errors='coerce').eq(2020) &
        frame.resident_parent_system_scope.eq(SCOPE) &
        frame.resident_parent_source_id.fillna('').astype(str).str.strip().ne('') &
        frame.resident_parent_source_locator.fillna('').astype(str).str.strip().ne('') &
        frame.resident_parent_source_sha256.fillna('').astype(str).str.fullmatch('[0-9a-f]{64}') &
        pd.to_numeric(frame.resident_parent_physical_stock_head, errors='coerce').gt(0))


def resident_parent_stock_reference(frame, *, commodity_col='livestock_commodity', stock_col=None):
    """Validate the child AND its positive resident parent in the same ledger.

    Currently restricted to the documented chicken meat/egg pairing. The
    metadata is not a generic exemption for positive output with absent stock.
    """
    declared = (frame.resident_parent_policy.fillna('').ne('') if
                'resident_parent_policy' in frame else pd.Series(False, index=frame.index))
    if not declared.any():
        return {}
    if (declared & ~_metadata_mask(frame)).any():
        raise ValueError('Invalid sourced resident parent activity metadata')
    stock_col = stock_col or ('stock2020' if 'stock2020' in frame else 'stock_head')
    if not set(['M49_Country_Code', commodity_col, stock_col]) <= set(frame):
        raise ValueError('Resident parent activity lacks physical stock ledger')
    f = frame.copy()
    f['M49_Country_Code'] = f.M49_Country_Code.map(normalize_m49)
    if f.duplicated(['M49_Country_Code', commodity_col]).any():
        raise ValueError('Duplicate resident parent activity accounts')
    reference = {}
    for row in f.loc[declared].to_dict('records'):
        code, child = row['M49_Country_Code'], row[commodity_col]
        parent = row['resident_parent_commodity']
        p = f.loc[f.M49_Country_Code.eq(code) & f[commodity_col].eq(parent)]
        if (child != 'Chickens, broilers' or row[stock_col] != 0 or len(p) != 1 or
            not np.isclose(float(p.iloc[0][stock_col]), float(row['resident_parent_physical_stock_head']),
                           rtol=1e-10, atol=1e-6)):
            raise ValueError('Resident secondary product requires zero own stock and complete positive egg parent stock')
        reference[(code, child)] = dict(policy=POLICY, parent_commodity=parent,
            reference_year=2020, independent_resident_stock_head=0.,
            parent_physical_stock_head=float(row['resident_parent_physical_stock_head']),
            system_scope=SCOPE, source_id=row['resident_parent_source_id'],
            source_locator=row['resident_parent_source_locator'],
            source_sha256=row['resident_parent_source_sha256'])
    return reference


def validated_resident_parent_keys(reference):
    keys = set()
    for key, data in (reference or {}).items():
        if (not isinstance(key, tuple) or len(key) != 2 or key[1] != 'Chickens, broilers' or
            not isinstance(data, dict) or data.get('policy') != POLICY or
            data.get('parent_commodity') != 'Chickens, layers' or
            data.get('reference_year') != 2020 or data.get('independent_resident_stock_head') != 0 or
            data.get('system_scope') != SCOPE or
            not isinstance(data.get('parent_physical_stock_head'), (float, int)) or
            not np.isfinite(data['parent_physical_stock_head']) or data['parent_physical_stock_head'] <= 0 or
            any(not isinstance(data.get(k), str) or not data[k].strip()
                for k in ['source_id', 'source_locator']) or
            not re.fullmatch('[0-9a-f]{64}', str(data.get('source_sha256', '')))):
            raise ValueError('Invalid sourced resident parent livestock contract')
        keys.add((normalize_m49(key[0]), key[1]))
    return keys


def resident_parent_scope_mask(accounts):
    reference = resident_parent_stock_reference(accounts)
    mask = pd.Series(False, index=accounts.index)
    for key in reference:
        child = accounts.M49_Country_Code.map(normalize_m49).eq(key[0]) & accounts.livestock_commodity.eq(key[1])
        parent = accounts.M49_Country_Code.map(normalize_m49).eq(key[0]) & accounts.livestock_commodity.eq('Chickens, layers')
        c, p = accounts.loc[child].iloc[0], accounts.loc[parent].iloc[0]
        if (c.activity_type != ACTIVITY or c.annual_total_dmi_kg != 0 or
            c.feed_dm_kg_per_t_output != 0 or c.feed_dm_kg_per_kg_output != 0 or c.year_multiplier != 0 or
            not c.output_t_2020 > 0 or not p.output_t_2020 > 0 or
            p.activity_type != 'product' or not p.annual_total_dmi_kg > 0 or
            not p.feed_dm_kg_per_t_output > 0 or
            not np.isclose(c.parent_stock2020, p.stock2020) or
            not np.isclose(p.parent_stock2020, p.stock2020)):
            raise ValueError('Resident secondary product feed must be counted once in a positive egg parent')
        mask |= child
    if 'activity_type' in accounts and (accounts.activity_type.eq(ACTIVITY) & ~mask).any():
        raise ValueError('Resident secondary product lacks sourced parent activity')
    return mask


def apply_resident_parent_activity(accounts, reviews):
    """Reaggregate a reviewed whole resident layer budget; keep all food mass.

    Reviews pin both old feed and allocated stocks. The physical species total
    must equal their sum before transfer. No food/output, source-2015 facts,
    other countries, or additional resident animals are changed.
    """
    a = accounts.copy()
    required = {'M49_Country_Code', 'reference_year', 'resident_species_stock_head',
                'source_id', 'source_locator', 'source_sha256', 'system_scope',
                'old_child_dm_kg', 'old_parent_dm_kg', 'old_child_stock_head', 'old_parent_stock_head'}
    if not required <= set(reviews) or reviews.M49_Country_Code.map(normalize_m49).duplicated().any() or a.duplicated(KEY).any():
        raise ValueError('Invalid or duplicate resident parent review')
    audit = []
    for r in reviews.to_dict('records'):
        if (r['reference_year'] != 2020 or r['system_scope'] != SCOPE or
            not re.fullmatch('[0-9a-f]{64}', str(r['source_sha256'])) or
            any(pd.isna(r[k]) or not str(r[k]).strip() for k in ['source_id', 'source_locator'])):
            raise ValueError('Resident parent review requires dated source-pinned census scope')
        code = normalize_m49(r['M49_Country_Code'])
        idx = {}
        for role, name in [('child','Chickens, broilers'), ('parent','Chickens, layers')]:
            rows = a.index[a.M49_Country_Code.map(normalize_m49).eq(code) & a.livestock_commodity.eq(name)]
            if len(rows) != 1:
                raise ValueError('Resident parent review must identify exactly two product accounts')
            i = rows[0]; idx[role] = i
            if not a.at[i,'output_t_2020'] > 0:
                raise ValueError('Resident parent scope requires retained positive meat and egg output')
            for col, pin in [('annual_total_dmi_kg','dm_kg'), ('stock2020','stock_head')]:
                if not np.isclose(float(a.at[i,col]), float(r[f'old_{role}_{pin}']), rtol=1e-10, atol=1e-6):
                    raise ValueError('Stale resident parent review; rebuild exact before/after')
        c,p = idx['child'],idx['parent']
        total_stock = float(a.at[c,'stock2020'] + a.at[p,'stock2020'])
        total_dm = float(a.at[c,'annual_total_dmi_kg'] + a.at[p,'annual_total_dmi_kg'])
        if (not np.isfinite(total_stock) or total_stock <= 0 or not np.isfinite(total_dm) or total_dm <= 0 or
            not np.isclose(total_stock, float(r['resident_species_stock_head']), rtol=1e-10, atol=1e-6) or
            not np.allclose(a.loc[[c,p],'parent_stock2020'].astype(float), total_stock, rtol=1e-10, atol=1e-6)):
            raise ValueError('Resident parent review cannot change observed total species stock')
        for i in [c,p]:
            audit.append(dict(M49_Country_Code=code, livestock_commodity=a.at[i,'livestock_commodity'],
                old_dm_kg=a.at[i,'annual_total_dmi_kg'], old_allocated_stock_head=a.at[i,'stock2020'],
                new_dm_kg=0. if i==c else total_dm, new_independent_stock_head=0. if i==c else total_stock,
                retained_output_t=a.at[i,'output_t_2020'], source_id=r['source_id'], source_sha256=r['source_sha256']))
            a.at[i,'annual_total_dmi_kg_before_resident_parent'] = a.at[i,'annual_total_dmi_kg']
            a.at[i,'allocated_stock_head_before_resident_parent'] = a.at[i,'stock2020']
            a.at[i,'stock2020'] = 0. if i==c else total_stock
            a.at[i,'annual_total_dmi_kg'] = 0. if i==c else total_dm
            a.at[i,'annual_dmi_kg_per_head'] = np.nan if i==c else total_dm/total_stock
            a.at[i,'feed_dm_kg_per_t_output'] = a.at[i,'annual_total_dmi_kg']/a.at[i,'output_t_2020']
            a.at[i,'feed_dm_kg_per_kg_output'] = a.at[i,'feed_dm_kg_per_t_output']/1000.
            a.at[i,'year_multiplier'] = 0. if i==c else total_dm/a.at[i,'dm_kg_2015']
            a.at[i,'estimation_method'] = POLICY
            a.at[i,'stock_basis'] = 'source_reviewed_resident_system_reaggregation_of_reported_species_total'
        a.at[c,'activity_type'] = ACTIVITY
        a.at[c,'readiness'] = 'resident_parent_activity_link_reconciled'
        values = [POLICY,'Chickens, layers',2020,r['source_id'],r['source_locator'],r['source_sha256'],SCOPE,total_stock]
        for col,value in zip(META,values):
            a.at[c,col] = value
    resident_parent_scope_mask(a)
    return a, pd.DataFrame(audit)
