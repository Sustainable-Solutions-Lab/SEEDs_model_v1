"""Joint process outputs tied to feasible biomass, with explicit feed substitution.

An optional dated contract replaces legacy absolute co-product estimates. This
does not optimize feed recipes or trade. Its feed RHS is incremental above the
explicit fixed downstream inventory; it never creates a second stock or CDR.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from bioenergy_carbon_accounting import _key, _source, KEYS

VERSION = 'bioenergy_joint_coproduct_v1'
BOUNDARY = 'incremental_above_fixed_downstream_inventory'


def _number(record, name, maximum=None):
    value = record.get(name)
    if isinstance(value, bool):
        raise ValueError('Invalid coproduct ' + name)
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError('Missing coproduct ' + name) from None
    if not math.isfinite(result) or result < 0 or maximum is not None and result > maximum:
        raise ValueError('Invalid coproduct ' + name)
    return result


def load_coproduct_contract(path=None):
    if not path:
        return {}, {}
    p = Path(path).resolve()
    raw = p.read_bytes()
    data = json.loads(raw)
    if (data.get('version') != VERSION or data.get('inventory_boundary') != BOUNDARY
            or data.get('mass_unit') != 'tDM/year'
            or data.get('replacement_unit') != 't_target_as_fed/t_coproduct_DM'):
        raise ValueError('Unsupported coproduct version, units or inventory boundary')
    identities = {str(p): hashlib.sha256(raw).hexdigest()}
    activities = {}
    for record in data.get('activities', []):
        _source(record, p.parent, identities)
        key = _key(record)
        if key in activities:
            raise ValueError('Duplicate coproduct activity')
        if (record.get('energy_basis') != 'final' or record.get('lifecycle_boundary')
                != 'whole_process_excludes_downstream_coproduct_use'):
            raise ValueError('Coproduct process requires final energy and explicit lifecycle boundary')
        for name in ('input_carbon_fraction', 'input_nitrogen_fraction'):
            _number(record, name, 1.)
        if float(record['input_carbon_fraction']) + float(record['input_nitrogen_fraction']) > 1. + 1e-12:
            raise ValueError('Input carbon plus nitrogen exceeds dry matter')
        outputs = record.get('outputs')
        if not isinstance(outputs, list) or not outputs:
            raise ValueError('Coproduct activity requires explicit joint outputs')
        names = set()
        for output in outputs:
            _source(output, p.parent, identities)
            name = str(output.get('coproduct_feed_commodity', '')).strip()
            target = str(output.get('target_feed_commodity', '')).strip()
            if not name or name in names or not target:
                raise ValueError('Missing or duplicate coproduct/target identity')
            names.add(name)
            for field in ('dry_yield_tdm_per_tdm', 'carbon_fraction', 'nitrogen_fraction',
                          'target_dry_matter_fraction'):
                _number(output, field, 1.)
            if _number(output, 'target_dry_matter_fraction') <= 0:
                raise ValueError('Coproduct target dry matter must be positive')
            for field in ('lhv_gj_per_tdm', 'replacement_t_per_tdm',
                          'already_counted_inventory_tdm', 'coproduct_me_mj_per_kgdm',
                          'target_me_mj_per_kg_as_fed', 'coproduct_cp_kg_per_kgdm',
                          'target_cp_kg_per_kg_as_fed'):
                _number(output, field)
            for field in ('coproduct_cp_kg_per_kgdm', 'target_cp_kg_per_kg_as_fed'):
                _number(output, field, 1.)
            if float(output['carbon_fraction']) + float(output['nitrogen_fraction']) > 1. + 1e-12:
                raise ValueError('Coproduct carbon plus nitrogen exceeds dry matter')
            if float(output['coproduct_me_mj_per_kgdm']) > float(output['lhv_gj_per_tdm']):
                raise ValueError('Coproduct metabolisable energy exceeds chemical energy')
            if float(output['target_cp_kg_per_kg_as_fed']) > float(output['target_dry_matter_fraction']):
                raise ValueError('Target crude protein exceeds dry matter')
            # Every output needs evidence of its fixed inventory scope, even if
            # explicitly zero. A processing yield is not evidence of new stock.
            inventory = output.get('inventory_source', {})
            _source(inventory, p.parent, identities)
            if inventory.get('scope') != 'fixed_feed_inventory_already_in_model':
                raise ValueError('Coproduct inventory coverage must be explicit')
            _key(dict(record, year=inventory.get('reference_year')))
            if float(inventory['reference_year']) > key[2]:
                raise ValueError('Coproduct inventory reference follows target year')
            coefficient = float(output['replacement_t_per_tdm'])
            # Conservative substitution, not a claim of optimized ration
            # equivalence. Neither DM nor energy/protein can be created.
            for target_value, available, label in (
                (output['target_dry_matter_fraction'], 1., 'dry matter'),
                (output['target_me_mj_per_kg_as_fed'], output['coproduct_me_mj_per_kgdm'], 'metabolisable energy'),
                (output['target_cp_kg_per_kg_as_fed'], output['coproduct_cp_kg_per_kgdm'], 'crude protein'),
            ):
                if coefficient * float(target_value) > float(available) + 1e-12:
                    raise ValueError('Coproduct replacement exceeds ' + label)
            if float(output['target_me_mj_per_kg_as_fed']) <= 0:
                raise ValueError('Coproduct target energy must be positive')
        totals = {field: sum(float(o['dry_yield_tdm_per_tdm']) * float(o[field]) for o in outputs)
                  for field in ('carbon_fraction', 'nitrogen_fraction')}
        if sum(float(o['dry_yield_tdm_per_tdm']) for o in outputs) > 1. + 1e-12:
            raise ValueError('Joint coproduct dry matter exceeds input')
        for field, input_name in [('carbon_fraction', 'input_carbon_fraction'),
                                  ('nitrogen_fraction', 'input_nitrogen_fraction')]:
            if totals[field] > float(record[input_name]) + 1e-12:
                raise ValueError('Joint coproduct ' + field + ' exceeds input')
        activities[key] = record
    if not activities:
        raise ValueError('Configured coproduct contract has no activities')
    return activities, identities


def coproduct_contract_signature(path=None):
    _, identity = load_coproduct_contract(path)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest() if identity else None


def scale_legacy_coproducts(detail):
    """Absolute planned outputs must shrink with actual resource throughput."""
    work = detail.copy()
    if work.empty or 'coproduct_feed_credit_tdm' not in work:
        return work
    credit = pd.to_numeric(work['coproduct_feed_credit_tdm'], errors='coerce')
    if (np.isinf(credit) | credit.lt(0)).any():
        raise ValueError('Invalid legacy coproduct credit')
    positive = credit.gt(0)
    if not positive.any():
        return work
    planned = pd.to_numeric(work['feedstock_demand_tdm'], errors='coerce')
    actual = pd.to_numeric(work.get('feasible_feedstock_demand_tdm', planned), errors='coerce')
    if (positive & (~np.isfinite(planned) | planned.le(0) | ~np.isfinite(actual)
                    | actual.lt(0) | actual.gt(planned + 1e-9) | credit.gt(planned + 1e-9))).any():
        raise ValueError('Legacy coproduct credit lacks valid planned/feasible biomass')
    work['coproduct_planned_credit_tdm'] = credit
    changed = positive & actual.ne(planned)
    work.loc[changed, 'coproduct_feed_credit_tdm'] = credit[changed] * actual[changed] / planned[changed]
    return work


def apply_coproduct_accounting(detail, contract_path=None):
    """Return activity detail, incremental feed handoff, joint ledger, source pins.

    The existing row-level credit is replaced, not added, for matched contract
    activities. Negative changes to fixed inventory fail until that inventory
    itself is updated; silently clipping a loss would leave phantom supply.
    """
    activities, identity = load_coproduct_contract(contract_path)
    work = scale_legacy_coproducts(detail)
    if not activities or work.empty:
        return work, pd.DataFrame(), pd.DataFrame(), identity
    work = work.copy()
    seen = set()
    ledger, handoff = [], []
    for index, row in work.iterrows():
        key = _key(row)
        record = activities.get(key)
        legacy = float(row.get('coproduct_feed_credit_tdm', 0.) or 0.)
        if record is None:
            if legacy > 0:
                raise ValueError('Configured coproduct contract does not cover positive activity ' + str(key))
            continue
        if key in seen:
            raise ValueError('Duplicate coproduct process detail; throughput cannot be counted twice')
        seen.add(key)
        if str(row.get('energy_basis', '')).strip().lower() != 'final':
            raise ValueError('Joint coproduct process requires final delivered energy, not gross primary energy')
        actual = _number(row, 'feasible_feedstock_demand_tdm')
        energy = _number(row, 'feasible_energy_supplied_tj')
        lhv = _number(row, 'lhv_gj_per_tdm')
        coenergy = sum(actual * float(o['dry_yield_tdm_per_tdm']) * float(o['lhv_gj_per_tdm']) for o in record['outputs'])
        if energy * 1000. + coenergy > actual * lhv + 1e-8 * max(1., actual * lhv):
            raise ValueError('Delivered energy plus joint coproduct energy exceeds biomass input')
        input_c = actual * float(record['input_carbon_fraction'])
        input_n = actual * float(record['input_nitrogen_fraction'])
        coproduct_c = coproduct_n = coproduct_dm = incremental_total = 0.
        for output in record['outputs']:
            gross = actual * float(output['dry_yield_tdm_per_tdm'])
            inventory = float(output['already_counted_inventory_tdm'])
            if gross + 1e-9 < inventory:
                raise ValueError('Coproduct throughput falls below fixed feed inventory; update the underlying inventory before solving')
            incremental = max(0., gross - inventory)
            incremental_total += incremental
            carbon, nitrogen = gross * float(output['carbon_fraction']), gross * float(output['nitrogen_fraction'])
            coproduct_c += carbon
            coproduct_n += nitrogen
            coproduct_dm += gross
            values = {name: row.get(name, '') for name in [*KEYS, 'country_name', 'model_commodity']}
            values.update(coproduct_feed_commodity=output['coproduct_feed_commodity'],
                          coproduct_feed_credit_tdm=incremental,
                          target_feed_commodity=output['target_feed_commodity'],
                          solver_credit_t_per_tdm=float(output['replacement_t_per_tdm']),
                          source_contract=VERSION, handoff_status='source_pinned_incremental_joint_process_output',
                          source=output['source_id'], notes=output['source_locator'])
            handoff.append(values)
            ledger.append(dict(values, input_throughput_tdm=actual, gross_coproduct_tdm=gross,
                               already_counted_inventory_tdm=inventory, coproduct_carbon_t=carbon,
                               coproduct_nitrogen_t=nitrogen, source_sha256=output['source_sha256'],
                               inventory_source_sha256=output['inventory_source']['source_sha256']))
        # This is the carbon remaining in energy/loss streams, not an automatic
        # removal. The BECCS accountant still requires capture/storage evidence.
        work.at[index, 'joint_process_input_carbon_t'] = input_c
        work.at[index, 'joint_process_coproduct_carbon_t'] = coproduct_c
        work.at[index, 'joint_process_remaining_carbon_t'] = input_c - coproduct_c
        work.at[index, 'joint_process_input_nitrogen_t'] = input_n
        work.at[index, 'joint_process_coproduct_nitrogen_t'] = coproduct_n
        work.at[index, 'joint_process_remaining_nitrogen_t'] = input_n - coproduct_n
        work.at[index, 'joint_process_coproduct_dry_matter_t'] = coproduct_dm
        work.at[index, 'coproduct_feed_credit_tdm'] = incremental_total
        work.at[index, 'coproduct_accounting_contract'] = VERSION
    # A multi-scenario contract may contain other years, but every configured
    # process in the selected scenario/year must exist in the actual run.
    selected = {(str(r['scenario']), int(r['year'])) for _, r in work.iterrows()}
    if any((key[0], key[2]) in selected and key not in seen for key in activities):
        raise ValueError('Coproduct contract references an absent activity in the selected scenario/year')
    for frame in (pd.DataFrame(ledger), work):
        numeric = frame.select_dtypes(include=[np.number])
        if np.isinf(numeric.to_numpy()).any():
            raise ValueError('Nonfinite joint coproduct accounting')
    return work, pd.DataFrame(handoff), pd.DataFrame(ledger), identity
