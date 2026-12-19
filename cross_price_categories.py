"""Preserve a source price-category elasticity when expanding its price axis.

The category log-price index uses fixed reference value shares. Thus a common
one-percent movement of all constituent prices has the source elasticity,
independent of the number of mapped commodities. Response-axis proxies remain
unchanged. Category selection precedes disaggregation; no child-level top-N
filter may subsequently remove part of a selected price index.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
import json
from math import fsum, isfinite, isclose
from typing import Mapping

import pandas as pd


@dataclass(frozen=True)
class CrossPriceCategory:
    name: str
    targets: tuple[str, ...]
    elasticity: float
    source_rows: str
    source_columns: tuple[str, ...]



def trace_cross_price_sources(source, records, fills, donor_sets, proxies):
    """Trace cross-price cells to exact weights on distinct original observations.

    Region averages weight donor *parameters* by their recorded multiplicity.
    A donor parameter can itself be a mean or a prior fill. A country proxy
    points to the final donor value. Resolve these in the workbook's order.
    """
    sheets = ('Demand_Cross_mean', 'Supply_Cross_mean')
    values = records.set_index('Source_row')
    if not values.index.is_unique:
        raise ValueError('Duplicate cross-price source observation IDs')
    observed = values.loc[values.Eligible.eq(True), 'Effective_value'].to_dict()
    parameters = {}
    references = {}
    expected = {}
    table_by_ref = {}
    for row in source.loc[source.Sheet.isin(sheets)].itertuples(index=False):
        ref = 'P:' + str(row.Parameter_id)
        ids = tuple(int(i) for i in str(row.Source_rows).split(';'))
        if len(ids) != row.n or ref in parameters:
            raise ValueError(f'Invalid cross-price source parameter: {ref}')
        parameters[ref] = ids
        expected[ref] = float(row.mean)
        table_by_ref[ref] = row.Sheet
        references[(row.Sheet, row.Country, row.Commodity, row.Cross_item)] = ref

    edges = {}
    for row in fills.loc[fills.Sheet.isin(sheets)].itertuples(index=False):
        ref = row.Fill_id
        if ref in edges or not str(ref).startswith('F:'):
            raise ValueError(f'Invalid cross-price fill ID: {ref}')
        edges[ref] = row.Donor_set
        expected[ref] = float(row.Value)
        table_by_ref[ref] = row.Sheet
        references[(row.Sheet, row.Country, row.Commodity, row.Column)] = ref
    used = set(edges.values())
    donors = {}
    for row in donor_sets.loc[donor_sets.Donor_set.isin(used)].itertuples(index=False):
        counts = json.loads(row.Donor_parameter_counts)
        if not counts or any(type(count) is not int or count < 1 for count in counts.values()):
            raise ValueError(f'Invalid cross-price donor counts: {row.Donor_set}')
        donors[row.Donor_set] = counts

    visiting = set()

    @cache
    def contents(ref):
        if ref in visiting:
            raise ValueError(f'Cycle in cross-price fill ledger: {ref}')
        if ref in parameters:
            ids = parameters[ref]
            if any(i not in observed or not isfinite(observed[i]) for i in ids):
                raise ValueError(f'Missing or ineligible source observation in {ref}: {ids}')
            return tuple(sorted((i, Fraction(count, len(ids))) for i, count in Counter(ids).items()))
        visiting.add(ref)
        counts = donors[edges[ref]]
        total = sum(counts.values())
        mixture = defaultdict(Fraction)
        for child, count in counts.items():
            if table_by_ref[child] != table_by_ref[ref]:
                raise ValueError(f'Cross-price donor from a different response matrix: {child} -> {ref}')
            for i, weight in contents(child):
                mixture[i] += weight * Fraction(count, total)
        visiting.remove(ref)
        return tuple(sorted(mixture.items()))

    @cache
    def summarize(weights):
        value = fsum(float(weight) * observed[i] for i, weight in weights)
        equal = all(weight == weights[0][1] for _, weight in weights)
        signature = ';'.join(str(i) if equal else f'{i}@{weight}' for i, weight in weights)
        return value, signature

    resolved = {}
    for ref, stated in expected.items():
        value, signature = summarize(contents(ref))
        if not isclose(value, stated, rel_tol=1.e-10, abs_tol=1.e-12):
            raise ValueError(f'Cross-price donor evidence disagrees with {ref}: {value} vs {stated}')
        resolved[ref] = value, signature

    output = {sheet: {} for sheet in sheets}
    for row in proxies.loc[proxies.Sheet.isin(sheets)].itertuples(index=False):
        key = (row.Sheet, row.Country, row.Commodity, row.Column)
        if row.Status == 'copied':
            ref = row.Donor_reference
            if table_by_ref[ref] != row.Sheet or not isclose(resolved[ref][0], row.Value, rel_tol=1.e-10, abs_tol=1.e-12):
                raise ValueError(f'Cross-price country proxy disagrees with donor: {key}, {ref}')
            references[key] = ref
        else:
            if pd.notna(row.Value) and row.Value != 0:
                raise ValueError(f'Nonzero cross-price country proxy without a donor: {key}')
            references.pop(key, None)
    for (sheet, country, commodity, column), ref in references.items():
        output[sheet].setdefault((country, commodity), {})[column] = resolved[ref]
    return output


def build_price_categories(cells, sources: Mapping[str, tuple[float, str]]):
    """Validate matrix cells once; merge only source-proven duplicate columns."""
    groups = {}
    owners = {}
    for column, targets, value in cells:
        if not isfinite(value):
            raise ValueError(f'Nonfinite cross-price elasticity: {column}={value}')
        if value == 0.:
            continue
        source_mean, source_rows = sources.get(column, (float('nan'), ''))
        # A filled/overridden cell is not attributed to a different old estimate.
        verified = bool(source_rows and abs(value-source_mean) <= 1e-12*max(1., abs(value)))
        if verified:
            value = source_mean
        key = ('source', source_rows, value) if verified else ('column', column, value)
        group = groups.setdefault(key, dict(columns=[], targets=set(), value=value,
                                           source_rows=source_rows if verified else ''))
        group['columns'].append(column)
        for target in targets:
            if target in owners and owners[target] != key:
                raise ValueError(f'Overlapping cross-price categories for {target}: '
                                 f'{owners[target]} and {key}')
            owners[target] = key
            group['targets'].add(target)
    return tuple(CrossPriceCategory('|'.join(sorted(g['columns'])),
        tuple(sorted(g['targets'])), g['value'], g['source_rows'],
        tuple(sorted(g['columns']))) for g in groups.values())


def apply_reference_price_categories(nodes, food_reference, *, base_year, top_n=None,
                                     mode='reference_expenditure'):
    """Apply fixed 2020 food-expenditure/output-value indices at model entry.

    If a category is processed rather than eaten directly, use its observed
    local market absorption. If both local baskets are absent, use the observed
    global basket, explicitly audited.
There is no equal-share fallback and no change to a raw elasticity estimate.
Only future response parameters change; historical controls stay unchanged.
"""
    if mode not in {'reference_expenditure', 'legacy_repeat'}:
        raise ValueError(f'Unsupported cross_price_category_mode: {mode}')
    if mode == 'legacy_repeat':
        return pd.DataFrame(columns=['country', 'commodity', 'year', 'side', 'mode'])
    if top_n is not None and (isinstance(top_n, bool) or int(top_n) != top_n):
        raise ValueError('cross_terms_top_n must be an integer or None')
    reference = {}
    world = {'demand': {}, 'supply': {}}
    for node in nodes:
        if node.year != base_year:
            continue
        key = (node.country, node.commodity)
        if key in reference:
            raise ValueError(f'Duplicate cross-price reference account: {key}')
        price = float(node.P0)
        food = float(food_reference.get(key, 0.))
        output = float(node.Q0)
        absorption = float(node.D0)
        if not all(isfinite(v) for v in (price, food, output, absorption)) or price <= 0 or min(food, output, absorption) < 0:
            raise ValueError(f'Invalid cross-price reference: {key}, {price}, {food}, {output}, {absorption}')
        reference[key] = {'demand': price*food, 'supply': price*output, 'absorption': price*absorption}
        for side, quantity in [('demand', food), ('supply', output)]:
            world[side][node.commodity] = world[side].get(node.commodity, 0.) + price*quantity
    audit = []
    weight_cache = {}
    for node in nodes:
        if node.year <= base_year:
            continue
        for side, attribute in [('demand', 'epsD_row'), ('supply', 'epsS_row')]:
            groups = node.meta.get(side+'_cross_price_groups')
            if groups is None:
                continue  # Hand-created nodes retain their explicitly supplied rows.
            original = dict(getattr(node, attribute, {}) or {})
            ordered = sorted(groups, key=lambda g: (-abs(g.elasticity), g.name))
            selected = {g.name for g in ordered if any(t != node.commodity for t in g.targets)}
            if top_n is not None:
                selected = set([g.name for g in ordered if g.name in selected][:max(0, int(top_n))])
            updated = dict.fromkeys(original, 0.)
            for group in groups:
                cache_key = (node.country, side, group.targets)
                if len(group.targets) == 1:
                    weight_cache[cache_key] = ((1.,), 'single_model_price')
                if cache_key not in weight_cache:
                    basis = 'country_2020_food_expenditure' if side == 'demand' else 'country_2020_output_value'
                    values = [reference.get((node.country, t), {}).get(side, 0.) for t in group.targets]
                    total = fsum(values)
                    if total == 0. and side == 'demand':
                        values = [reference.get((node.country, t), {}).get('absorption', 0.) for t in group.targets]
                        total = fsum(values)
                        basis = 'country_2020_market_absorption_no_food_basket'
                    if total == 0.:
                        basis = 'global_2020_food_expenditure_absent_local_basket' if side == 'demand' else 'global_2020_output_value_absent_local_basket'
                        values = [world[side].get(t, 0.) for t in group.targets]
                        total = fsum(values)
                    if total == 0.:
                        raise ValueError(f'No reference value for cross-price category: {node.country}, {side}, {group.name}')
                    weight_cache[cache_key] = (tuple(v/total for v in values), basis)
                weights, basis = weight_cache[cache_key]
                coefficients = [group.elasticity*w for w in weights]
                if abs(fsum(coefficients)-group.elasticity) > 1e-12*max(1., abs(group.elasticity)):
                    raise ArithmeticError(f'Cross-price category failed conservation: {group.name}')
                for target, weight, coefficient in zip(group.targets, weights, coefficients):
                    keep = group.name in selected and target != node.commodity
                    updated[target] = coefficient if keep else 0.
                    audit.append(dict(country=node.country, commodity=node.commodity, year=node.year,
                        side=side, category=group.name, price_commodity=target,
                        source_elasticity=group.elasticity, source_rows=group.source_rows,
                        source_columns='|'.join(group.source_columns), reference_year=base_year,
                        reference_weight=weight, reference_basis=basis,
                        previous_coefficient=original.get(target, 0.),
                        category_coefficient_before_selection=coefficient,
                        effective_coefficient=updated[target], category_selected=group.name in selected,
                        own_price_excluded=target == node.commodity, mode=mode))
            setattr(node, attribute, updated)
            node.meta[side+'_cross_categories_selected'] = True
    return pd.DataFrame(audit)
