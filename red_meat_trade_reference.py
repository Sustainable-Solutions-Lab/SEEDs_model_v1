"""Align red-meat trade with the carcass-equivalent FBS food account.

FBS parent controls include derived meat products. Dictionary product trade
often contains only fresh/chilled bone-in cuts. Within-parent species shares
remain explicit estimates; missing FBS controls retain the source product flow.
"""
from __future__ import annotations
from typing import Mapping
import numpy as np
import pandas as pd
from item_dictionary import key

RED_MEAT_GROUPS = {
    'Bovine Meat': ('Cattle, non-dairy', 'Buffalo, non-dairy'),
    'Mutton & Goat Meat': ('Sheep, non-dairy', 'Goats, non-dairy'),
    'Pigmeat': ('Swine',),
}


def align_red_meat_trade_reference(
    components: pd.DataFrame,
    imports: Mapping[tuple[str, str, int], float],
    exports: Mapping[tuple[str, str, int], float],
    *,
    base_year: int,
) -> tuple[dict, dict, pd.DataFrame]:
    """Apply finite complete-category controls, preserving scope and provenance."""
    parent = components.attrs.get('parent_ledger', pd.DataFrame()).copy()
    source = components.attrs.get('source_ledger', pd.DataFrame())
    # Pigmeat is already a single dictionary commodity, not a split parent.
    if not source.empty:
        parent = pd.concat([parent, source.loc[source.item_key.eq(key('Pigmeat'))]],
                           ignore_index=True, sort=False)
    if parent.empty:
        raise ValueError('Red-meat trade alignment requires the FBS source ledger')
    parent = parent.loc[parent.year.eq(int(base_year)) & parent.country.isin(components.country.unique()) & parent.item_key.isin(
        {key(p) for p in RED_MEAT_GROUPS})].copy()
    controls = parent.loc[parent.element_key.isin(['import quantity', 'export quantity'])]
    control_keys = ['country', 'item_key', 'element_key']
    controls = controls.drop_duplicates(control_keys + ['value'])
    if controls.duplicated(control_keys).any():
        raise ValueError('Conflicting FBS red-meat trade controls')
    negative = controls.value.notna() & (controls.value.lt(0) | ~np.isfinite(controls.value))
    if negative.any():
        raise ValueError('Invalid FBS red-meat trade control: '
                         + controls.loc[negative].head(5).to_json(orient='records'))
    lookup = controls.set_index(control_keys).value.to_dict()
    food = components.loc[components.year.eq(int(base_year))].set_index(['country', 'commodity']).food_t
    result = {'imports': dict(imports), 'exports': dict(exports)}
    audit = []
    for parent_name, children in RED_MEAT_GROUPS.items():
        countries = parent.loc[parent.item_key.eq(key(parent_name)), 'country'].unique()
        for country in countries:
            food_weights = np.array([food.get((country, child), 0.) for child in children])
            for flow, element in [('imports', 'import quantity'), ('exports', 'export quantity')]:
                source_map = imports if flow == 'imports' else exports
                old = np.array([source_map.get((country, child, int(base_year)), 0.) for child in children], dtype=float)
                if not np.isfinite(old).all() or (old < 0).any():
                    raise ValueError(f'Invalid source product trade: {(country, parent_name, flow)}')
                total = lookup.get((country, key(parent_name), element), np.nan)
                basis = 'original_product_trade_retained'
                status = 'missing_FBS_control_retained_original'
                shares = np.full(len(children), np.nan)
                values = old.copy()
                if np.isfinite(total) and total + 1e-6 < old.sum():
                    # FBS uses rounded thousand-tonne entries. Its displayed
                    # zero is not proof that a positive product flow vanished.
                    status = 'FBS_below_observed_products_retained_original'
                elif np.isfinite(total):
                    status = 'aligned_to_complete_FBS_carcass_scope'
                    if len(children) == 1:
                        shares = np.ones(1); basis = 'direct_same_commodity'
                    elif old.sum() > 0:
                        shares = old / old.sum(); basis = 'estimated_observed_species_product_trade_share'
                    elif np.isfinite(food_weights).all() and food_weights.sum() > 0:
                        shares = food_weights / food_weights.sum(); basis = 'estimated_existing_food_species_share'
                    elif total == 0:
                        shares = np.zeros(len(children)); basis = 'reported_parent_zero'
                    else:
                        status = 'unknown_species_allocation_retained_original'
                    if status == 'aligned_to_complete_FBS_carcass_scope':
                        values = float(total) * shares
                        for child, value in zip(children, values):
                            result[flow][country, child, int(base_year)] = float(value)
                for child, before, after, share in zip(children, old, values, shares):
                    audit.append(dict(country=country, commodity=child, year=int(base_year),
                        parent=parent_name, flow=flow, original_product_weight_t=float(before),
                        parent_carcass_weight_t=total, allocation_share=share,
                        effective_reference_t=float(after), difference_t=float(after-before),
                        allocation_basis=basis, status=status,
                        source='FBS_parent_source_ledger',
                        methodology='https://www.fao.org/4/X9892E/X9892e02.htm'))
    return result['imports'], result['exports'], pd.DataFrame(audit)
