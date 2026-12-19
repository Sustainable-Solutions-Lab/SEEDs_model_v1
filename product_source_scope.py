"""Withdraw individually reviewed, unverified product estimates across vintages.

The resulting mass is unknown (NaN), never an official zero. A missing newer
leaf and a zero standing stock do not alone authorize withdrawal. Explicit
review pins the old estimate, its method/flag/source, independent zero-stock
evidence, and the newer source. Aggregate checks protect already observed meat
mass without treating aggregate-minus-leaf as an observation of a missing leaf.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from pasture_luc_accounts import normalize_m49
from dmi_preparation_20261021.dmi_inventory import RAW_PRODUCT_ITEMS
from model_scaffold_scope import FIELDS as SCAFFOLD_FIELDS, validated_model_scaffold_keys

KEY = ['M49_Country_Code', 'commodity', 'year']
POLICY = 'withdraw_unverified_product_estimate'
STATUS = 'unknown_product_excluded_from_resident_production_scope'
FIELDS = [
    'product_scope_policy', 'product_scope_status', 'product_scope_review_id',
    'product_scope_source_id', 'product_scope_source_locator', 'product_scope_reason',
    'product_scope_reference_year', 'product_scope_previous_production_t',
    'product_scope_previous_method', 'product_scope_previous_flag',
    'product_scope_previous_source', 'product_scope_new_leaf_status',
    'product_scope_zero_stock_head', 'product_scope_zero_parent_stock_head',
    'product_scope_zero_stock_method', 'product_scope_zero_stock_source_year',
    'product_scope_zero_stock_source_id', 'product_scope_zero_stock_source_locator',
    'product_scope_withdrawn_estimate_t', 'product_scope_production_is_unknown',
    'product_scope_entry_policy', 'product_scope_verified_replacement_t',
    'product_scope_verified_aggregate_t', 'product_scope_verified_mass_residual_t',
]
FIELDS += SCAFFOLD_FIELDS
ZERO_METHODS = {'official_QCL_physical_inventory', 'national_physical_population',
                'national_inventory_not_occurring', 'dated_physical_population_carry_forward'}
REASONS = {'unverified_aggregate_split_after_exact_leaf_reconciliation',
           'source_vintage_conflict_with_imputed_leaf'}
ENTRY_POLICY = 'exclude_resident_production_until_independently_observed'


def _text(value):
    return '' if pd.isna(value) else str(value).strip()


def _close(a, b):
    try:
        return math.isfinite(float(a)) and math.isfinite(float(b)) and math.isclose(
            float(a), float(b), rel_tol=1e-12, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


def source_flag(row):
    """Keep an unrecorded legacy flag distinct from an official observation."""
    text = _text(row.get('production_reconciliation_source', ''))
    found = re.findall(r'(?:^|[:;])flag=([^:;\s]+)', text)
    explicit = [_text(row.get(name, '')) for name in ['production_source_flag', 'source_flag']]
    flags = set(found + [value for value in explicit if value])
    if len(flags) > 1:
        raise ValueError('Conflicting source flags on a product estimate')
    return next(iter(flags), 'unrecorded')


def _zero_evidence(method, source_year, target_year, source_id, locator):
    if method not in ZERO_METHODS or not _text(source_id) or not _text(locator):
        raise ValueError('Independent zero-stock evidence needs a method, source and locator')
    if not _close(source_year, int(source_year)) or not 1900 <= int(source_year) <= int(target_year):
        raise ValueError('Invalid zero-stock source year')
    if method == 'dated_physical_population_carry_forward':
        if int(source_year) >= int(target_year):
            raise ValueError('Carry-forward must name an earlier source year')
    elif int(source_year) != int(target_year):
        raise ValueError('A zero-stock observation from another year is an explicit carry-forward')


def _source_table(source):
    s = source.copy()
    if 'M49_Country_Code' not in s and 'Area Code (M49)' in s:
        s['M49_Country_Code'] = s['Area Code (M49)']
    needed = {'M49_Country_Code', 'Year', 'Item', 'Element', 'Unit', 'Value',
              'Flag', 'source_id', 'source_row'}
    if not needed <= set(s):
        raise ValueError('Reviewed withdrawal requires the dated, source-located newer observations')
    s.M49_Country_Code = s.M49_Country_Code.map(normalize_m49)
    return s


def _one_source(s, country, year, item, value, flag, source_id, source_row):
    r = s[s.M49_Country_Code.eq(country) & s.Year.eq(year) & s.Item.eq(item) &
          s.Element.eq('Production') & s.Unit.eq('t')]
    if len(r) != 1 or not _close(r.Value.iloc[0], value) or _text(r.Flag.iloc[0]) != _text(flag):
        raise ValueError('Pinned source observation changed or is ambiguous: '+str((country, item, year)))
    if _text(r.source_id.iloc[0]) != _text(source_id) or not _close(r.source_row.iloc[0], source_row):
        raise ValueError('Pinned source row identity changed')
    return r.iloc[0]


def withdraw_unverified_product_estimates(production, inventory, reviews, source_observations):
    """Return a copied production ledger and a row-level withdrawal audit.

    Call after newer exact leaf reconciliation and physical-stock evidence have
    been applied. This never modifies input stocks, imports or consumption.
    Positive/missing subgroup or parent stocks are rejected. Review cannot
    erase a currently observed leaf, a nonresident slaughter account, or an
    official old leaf merely because a different vintage lacks a value.
    """
    p, inv, review = production.copy(), inventory.copy(), reviews.copy()
    required = set(KEY + ['action', 'review_id', 'reason', 'source_id', 'source_locator',
        'expected_previous_production_t', 'expected_previous_method', 'expected_previous_flag',
        'expected_previous_source', 'target_source_item', 'new_leaf_status', 'new_source_id',
        'zero_stock_method', 'zero_stock_source_year', 'zero_stock_source_id',
        'zero_stock_source_locator'])
    if not set(KEY + ['production_t', 'production_reconciliation_method']) <= set(p) or not required <= set(review):
        raise ValueError('Incomplete product-scope ledger or review schema')
    for frame in [p, inv, review]:
        frame.M49_Country_Code = frame.M49_Country_Code.map(normalize_m49)
    if (p.duplicated(KEY).any() or review.duplicated(KEY).any() or
        inv.duplicated(['M49_Country_Code', 'livestock_commodity']).any()):
        raise ValueError('Duplicate product-scope review or inventory keys')
    s = _source_table(source_observations)
    out = p.set_index(KEY); stocks = inv.set_index(['M49_Country_Code','livestock_commodity'])
    # A shared serialization contract includes the separate scaffold policy's
    # columns, without assigning its proof to a zero-stock vintage decision.
    for field in SCAFFOLD_FIELDS:
        if field not in out:out[field]=pd.Series(index=out.index,dtype=object)
    audits = []
    for r in review.to_dict('records'):
        key = (r['M49_Country_Code'], r['commodity'], int(r['year']))
        c, commodity, y = key
        if not _close(r['year'],y):
            raise ValueError('Product review year must be an integer')
        if r['action'] != POLICY or r['reason'] not in REASONS or y not in (2015, 2020):
            raise ValueError('Unsupported product withdrawal action, reason or year')
        for name in ['review_id','source_id','source_locator','target_source_item']:
            if not _text(r[name]): raise ValueError('Product withdrawal requires explicit review provenance')
        if RAW_PRODUCT_ITEMS.get(commodity) != r['target_source_item']:
            raise ValueError('Reviewed source leaf does not map to this model commodity')
        if key not in out.index or key[:2] not in stocks.index:
            raise ValueError('Product withdrawal cannot create an account')
        row, stock = out.loc[key].copy(), stocks.loc[key[:2]].copy()
        if _text(row.get('product_scope_policy', '')) or _text(stock.get('nonresident_policy', '')):
            raise ValueError('Product already has a scope decision; imported slaughter must be preserved')
        old = row.production_t
        if not _close(old, r['expected_previous_production_t']) or not float(old) > 0:
            raise ValueError('Pinned positive previous product value changed')
        method, flag = _text(row.production_reconciliation_method), source_flag(row)
        old_source = _text(row.get('production_reconciliation_source', ''))
        if (method != r['expected_previous_method'] or flag != r['expected_previous_flag'] or
            old_source != _text(r['expected_previous_source'])):
            raise ValueError('Pinned previous product method, flag or source changed')
        aggregate = r['reason'] == 'unverified_aggregate_split_after_exact_leaf_reconciliation'
        if aggregate:
            if method != 'unchanged' or flag != 'unrecorded':
                raise ValueError('Aggregate split withdrawal cannot erase an observed leaf')
        elif flag not in {'I', 'E'} or method not in {
            'same_year_exact_SCL_product_mass_with_source_flag', 'same_year_exact_QCL_leaf_mass_with_source_flag'}:
            raise ValueError('Vintage withdrawal is restricted to explicitly imputed/estimated old leaves')
        if stock.get(f'stock{y}', np.nan) != 0 or stock.get(f'parent_stock{y}', np.nan) != 0:
            raise ValueError('Product withdrawal requires independently established zero subgroup and parent stocks')
        _zero_evidence(r['zero_stock_method'], r['zero_stock_source_year'], y,
                       r['zero_stock_source_id'], r['zero_stock_source_locator'])
        actual_stock_source = _text(stock.get(f'stock_source{y}', ''))
        if (stock.get(f'parent_stock_method{y}') != r['zero_stock_method'] or
            _text(r['zero_stock_source_id']) not in actual_stock_source or
            _text(r['zero_stock_source_locator']) not in actual_stock_source):
            raise ValueError('Zero-stock review does not match the independently prepared inventory')
        if r['zero_stock_method'] == 'dated_physical_population_carry_forward' and (
            f"source_year={int(r['zero_stock_source_year'])}" not in actual_stock_source):
            raise ValueError('Inventory carry-forward source year is not identified')
        if r['new_leaf_status'] not in {'absent_in_new_vintage','leaf_imputation_not_continued_in_new_vintage'}:
            raise ValueError('Withdrawal must retain the newer leaf as unknown, not an official zero')
        newer = s[s.M49_Country_Code.eq(c) & s.Year.eq(y) & s.source_id.eq(r['new_source_id'])]
        if newer.empty or not _text(r['new_source_id']):
            raise ValueError('Newer source vintage does not cover the reviewed country and year')
        leaf = newer[newer.Item.eq(r['target_source_item']) &
                 newer.Element.eq('Production') & newer.Unit.eq('t')]
        if pd.to_numeric(leaf.Value, errors='coerce').notna().any():
            raise ValueError('A numeric newer source leaf must be reconciled, not withdrawn')
        replacement = total = residual = np.nan
        if aggregate:
            fields = ['verified_replacement_commodity','verified_replacement_item',
                'verified_replacement_t','verified_replacement_method','verified_replacement_flag',
                'verified_replacement_source_id','verified_replacement_source_row',
                'verified_aggregate_item','verified_aggregate_t','verified_aggregate_flag',
                'verified_aggregate_source_id','verified_aggregate_source_row']
            if any(name not in r or not _text(r[name]) for name in fields):
                raise ValueError('Legacy aggregate split withdrawal requires pinned replacement and aggregate evidence')
            peer_key = (c, r['verified_replacement_commodity'], y)
            if peer_key not in out.index: raise ValueError('Verified replacement commodity is missing')
            peer = out.loc[peer_key]
            if (not _close(peer.production_t, r['verified_replacement_t']) or
                _text(peer.production_reconciliation_method) != r['verified_replacement_method'] or
                source_flag(peer) != r['verified_replacement_flag']):
                raise ValueError('Newer exact leaf has not been synchronized into candidate production')
            if r['verified_replacement_method'] != 'same_year_exact_QCL_leaf_mass_with_source_flag':
                raise ValueError('Replacement must be an exact newer source leaf')
            peer_source = _text(peer.get('production_reconciliation_source',''))
            if (r['verified_replacement_source_id'] not in peer_source or
                f":row={int(r['verified_replacement_source_row'])}:" not in peer_source):
                raise ValueError('Candidate replacement provenance does not match the pinned newer source row')
            _one_source(s,c,y,r['verified_replacement_item'],r['verified_replacement_t'],
                r['verified_replacement_flag'],r['verified_replacement_source_id'],r['verified_replacement_source_row'])
            _one_source(s,c,y,r['verified_aggregate_item'],r['verified_aggregate_t'],
                r['verified_aggregate_flag'],r['verified_aggregate_source_id'],r['verified_aggregate_source_row'])
            replacement, total = float(r['verified_replacement_t']), float(r['verified_aggregate_t'])
            if not _close(replacement,total):
                raise ValueError('Reviewed replacement does not preserve the pinned observed aggregate mass')
            residual = replacement-total
        meta = dict(product_scope_policy=POLICY, product_scope_status=STATUS,
            product_scope_review_id=r['review_id'], product_scope_source_id=r['source_id'],
            product_scope_source_locator=r['source_locator'], product_scope_reason=r['reason'],
            product_scope_reference_year=y, product_scope_previous_production_t=float(old),
            product_scope_previous_method=method, product_scope_previous_flag=flag,
            product_scope_previous_source=old_source, product_scope_new_leaf_status=r['new_leaf_status'],
            product_scope_zero_stock_head=0., product_scope_zero_parent_stock_head=0.,
            product_scope_zero_stock_method=r['zero_stock_method'],
            product_scope_zero_stock_source_year=int(r['zero_stock_source_year']),
            product_scope_zero_stock_source_id=r['zero_stock_source_id'],
            product_scope_zero_stock_source_locator=r['zero_stock_source_locator'],
            product_scope_withdrawn_estimate_t=float(old), product_scope_production_is_unknown=True,
            product_scope_entry_policy=ENTRY_POLICY, product_scope_verified_replacement_t=replacement,
            product_scope_verified_aggregate_t=total, product_scope_verified_mass_residual_t=residual)
        for name,value in meta.items(): out.at[key,name] = value
        out.at[key,'production_t'] = np.nan
        out.at[key,'production_reconciliation_method'] = POLICY
        out.at[key,'production_reconciliation_gate'] = 'requires_main_model_production_input_sync'
        # Keep model_original_production_t and the previous provenance unchanged.
        audits.append({**r, **dict(zip(KEY,key)), 'action':POLICY, 'applied':True,
            'previous_candidate_production_t':float(old), 'corrected_production_t':np.nan,
            'model_original_production_t':row.get('model_original_production_t',np.nan),
            'physical_production_delta_t':np.nan, **meta})
    return out.reset_index(), pd.DataFrame(audits)


def validated_excluded_product_keys(production, *, reference_year=2020):
    """Return exclusions proven for one reference year; imports stay valid."""
    if 'product_scope_policy' not in production:
        return {}
    scaffold = validated_model_scaffold_keys(production) if reference_year == 2020 else {}
    scoped = production.loc[production.product_scope_policy.eq(POLICY) & production.year.eq(reference_year)]
    if scoped.empty: return scaffold
    old_fields = [name for name in FIELDS if name not in SCAFFOLD_FIELDS]
    if not set(KEY + old_fields + ['production_t','production_reconciliation_method']) <= set(scoped):
        raise ValueError('Incomplete product exclusion metadata')
    if scoped.duplicated(KEY).any(): raise ValueError('Duplicate product exclusion metadata')
    result = {}
    for r in scoped.to_dict('records'):
        if (not pd.isna(r['production_t']) or r['production_reconciliation_method'] != POLICY or
            r['product_scope_status'] != STATUS or r['product_scope_reference_year'] != reference_year or
            r['product_scope_zero_stock_head'] != 0 or r['product_scope_zero_parent_stock_head'] != 0 or
            not r['product_scope_previous_production_t'] > 0 or
            not _close(r['product_scope_withdrawn_estimate_t'],r['product_scope_previous_production_t']) or
            str(r['product_scope_production_is_unknown']).lower() != 'true' or
            r['product_scope_entry_policy'] != ENTRY_POLICY or r['product_scope_reason'] not in REASONS):
            raise ValueError('Product exclusion contradicts unknown mass or zero-resident-stock proof')
        for name in ['product_scope_review_id','product_scope_source_id','product_scope_source_locator',
                     'product_scope_previous_method','product_scope_previous_flag']:
            if not _text(r[name]): raise ValueError('Product exclusion lacks reviewed source provenance')
        _zero_evidence(r['product_scope_zero_stock_method'],r['product_scope_zero_stock_source_year'],reference_year,
            r['product_scope_zero_stock_source_id'],r['product_scope_zero_stock_source_locator'])
        if r['product_scope_reason'] == 'unverified_aggregate_split_after_exact_leaf_reconciliation':
            if (r['product_scope_previous_method'] != 'unchanged' or r['product_scope_previous_flag'] != 'unrecorded' or
                not (_close(r['product_scope_verified_replacement_t'],r['product_scope_verified_aggregate_t']) and
                    _close(r['product_scope_verified_mass_residual_t'],0.))):
                raise ValueError('Product exclusion lost the reviewed known-mass closure')
        elif (r['product_scope_previous_flag'] not in {'I','E'} or
              r['product_scope_previous_method'] not in {'same_year_exact_SCL_product_mass_with_source_flag',
                  'same_year_exact_QCL_leaf_mass_with_source_flag'}):
            raise ValueError('Product exclusion does not identify an old imputed/estimated leaf')
        if r['product_scope_new_leaf_status'] not in {'absent_in_new_vintage','leaf_imputation_not_continued_in_new_vintage'}:
            raise ValueError('Product exclusion must retain a newer missing leaf as unknown')
        result[(normalize_m49(r['M49_Country_Code']),str(r['commodity']))] = {k:r[k] for k in old_fields}
    if set(result)&set(scaffold):raise ValueError('Conflicting product exclusion policies')
    result.update(scaffold)
    return result
