"""Account for every physical feed pool before solving a recipe.

An unrecognized material is an auditable exclusion, never absent supply or a
zero nutrient value. This ledger counts a shared capacity once, regardless of
how many animal groups can consume it. It does not authorize a new feed grade.
"""
import json

import numpy as np
import pandas as pd


def audit_pool_coverage(capacities, mixes, options, rejections):
    """Return one row per pool with its actual offer/exclusion state.

    ``mixes`` maps pool names to (material, source_kind, positive_weight) tuples.
    ``options`` and ``rejections`` are the actual pre-solve group decisions.
    Unknown supply may be retained in this audit but must not be offered.
    A mapped, known positive pool with no decision raises: silent omissions
    must not survive simply because some other ingredient makes the LP solve.
    """
    c = capacities.copy()
    required = {'pool', 'capacity_dm_kg', 'source_id'}
    if not required <= set(c) or c.pool.isna().any() or c.pool.duplicated().any():
        raise ValueError('Unique named physical pools and source identities required')
    values = pd.to_numeric(c.capacity_dm_kg, errors='raise').to_numpy(float)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError('Invalid physical pool capacity')
    if c.source_id.isna().any() or c.source_id.astype(str).str.strip().eq('').any():
        raise ValueError('Physical pool source identity required')
    o = options.copy()
    r = rejections.copy()
    for frame, cols in [(o, {'group', 'pool'}), (r, {'group', 'pool', 'reason'})]:
        if not cols <= set(frame):
            raise ValueError('Complete group offer/rejection records required')
    if set(o.pool) - set(c.pool):
        raise ValueError('Offered feed has no physical pool capacity')
    for pool, mix in mixes.items():
        if not mix:
            raise ValueError('Empty material mixture: ' + str(pool))
        for material, kind, weight in mix:
            if not isinstance(material, str) or not material.strip() or not isinstance(kind, str) or not kind.strip():
                raise ValueError('Material and source kind must be explicit')
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError('Material mixture weights must be finite and positive')
    rows = []
    for row in c.to_dict('records'):
        pool = row['pool']
        offered = o[o.pool.eq(pool)]
        rejected = r[r.pool.eq(pool)]
        if set(offered.group) & set(rejected.group):
            raise ValueError('Same group/pool is both offered and rejected')
        known = pd.notna(row['capacity_dm_kg'])
        reserved = offered.group.astype(str).str.startswith('reserved_supplement:')
        ordinary = offered[~reserved]
        if len(offered) and not known:
            raise ValueError('Unknown physical capacity cannot be offered')
        if len(ordinary) and pool not in mixes:
            raise ValueError('Basal feed option has no explicit material identity')
        reasons = sorted(set(rejected.reason.dropna().astype(str)))
        if not known:
            status = 'unknown_capacity'
            reasons.append('unknown_supply_capacity_NOT_measured_zero')
        elif not len(offered) and pool not in mixes:
            status = 'unmapped_material_identity'
            reasons.append('physical_supply_known_material_quality_unmapped_NOT_zero')
        elif len(ordinary):
            status = 'offered_to_some_groups'
        elif len(offered):
            status = 'reserved_supplement_without_nutrient_credit'
        elif len(rejected):
            if not reasons:
                raise ValueError('Rejected material needs an explicit reason')
            status = 'excluded_from_all_evaluated_groups'
        elif float(row['capacity_dm_kg']) == 0:
            status = 'known_zero_capacity_no_activity'
        else:
            raise ValueError('Mapped positive pool has no offer/exclusion decision: ' + str(pool))
        rows.append({**row, 'capacity_known': bool(known), 'material_identity_mapped': pool in mixes,
                     'status': status, 'offered_groups': ';'.join(sorted(set(ordinary.group))),
                     'reserved_groups': ';'.join(sorted(set(offered.loc[reserved, 'group']))),
                     'excluded_groups': ';'.join(sorted(set(rejected.group))),
                     'exclusion_reasons': ';'.join(dict.fromkeys(reasons)),
                     'material_mix_json': json.dumps(mixes.get(pool, []), separators=(',', ':')),
                     'capacity_count': 1, 'nutritional_certification': False})
    return pd.DataFrame(rows)
