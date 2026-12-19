"""Consume only explicit, evidenced exclusion of unverified resident products."""
from __future__ import annotations
from collections.abc import Collection


def resident_production_excluded(metadata: dict) -> bool:
    flag = metadata.get('resident_production_scope_excluded', False)
    if not flag:
        return False
    if flag is not True or metadata.get('resident_production_scope_policy') != 'excluded_unverified_product':
        raise ValueError('Resident product exclusion requires an explicit validated scope policy')
    for field in ('resident_production_scope_source_id', 'resident_production_scope_source_locator'):
        value = metadata.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Resident product exclusion requires {field}')
    return True


def closed_diet_sales(profile_status: str, food_t: float | None, *, export_sources: Collection[str] | None,
                      country: str, residual_t: float, seed_rate: float, fixed_seed_t: float,
                      feed: bool, processing: bool, energy_t: float, harvest_coproduct: bool) -> bool:
    """Identify a documented zero-food market with no other physical outlet."""
    return (profile_status == 'reported' and food_t == 0. and export_sources is not None
            and country not in export_sources and residual_t == 0. and seed_rate == 0.
            and fixed_seed_t == 0. and not feed and not processing and energy_t == 0.
            and not harvest_coproduct)
