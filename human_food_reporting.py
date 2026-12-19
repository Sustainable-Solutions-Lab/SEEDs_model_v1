"""Read physical human-food accounts without treating total uses as intake."""
from math import isfinite


class MissingHumanFoodAccount(ValueError):
    pass


def _number(value, label):
    value = float(value.X if hasattr(value, 'X') else value)
    if not isfinite(value) or value < 0:
        raise MissingHumanFoodAccount(f'Invalid nonnegative food account {label}: {value}')
    return value


def human_food_quantity(accounts, key):
    """Return tonnes and the explicit solver/reconstruction provenance.

    Legacy results can be reconstructed only when all four nonfood components
    are supplied, including explicit zeroes. Bioenergy is outside Qd and is not
    deducted here. No missing feed/seed/other-use observation is imputed to zero.
    """
    food = accounts.get('human_food_demand') or {}
    if key in food:
        return _number(food[key], ('human_food_demand', key)), 'solver_human_food'
    names = ('Qd', 'feed_demand', 'seed_demand', 'other_nonfood_demand', 'feed_credit')
    missing = [name for name in names if key not in (accounts.get(name) or {})]
    if missing:
        raise MissingHumanFoodAccount(f'Missing human-food decomposition for {key}: {missing}')
    total, feed, seed, other, credit = [_number(accounts[name][key], (name, key)) for name in names]
    if credit > feed + 1e-7 * max(1., feed):
        raise MissingHumanFoodAccount(f'Feed credit exceeds gross feed for {key}')
    return _number(total-feed-seed-other+credit, ('reconstructed human food', key)), 'reconstructed_complete_nonfood_accounts'


def country_seed_demand(nodes, result, historical_end_year):
    """Prefer the solved allocation; legacy fallback retains fixed seed use."""
    seeds = dict(result.get('seed_demand') or {})
    for node in nodes:
        key = str(node.country), str(node.commodity), int(node.year)
        if key[2] <= historical_end_year or key in seeds:
            continue
        meta = node.meta or {}
        coefficient = _number(meta.get('seed_coefficient', 0.), ('seed coefficient', key))
        fixed = _number(meta.get('seed_fixed_reference_t', 0.), ('fixed seed', key))
        if coefficient or fixed:
            seeds[key] = coefficient * _number(result.get('Qs', {}).get(key, 0.), ('Qs', key)) + fixed
    return seeds
