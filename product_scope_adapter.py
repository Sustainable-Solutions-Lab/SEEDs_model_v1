"""Bind reviewed missing-product decisions to solver nodes without changing Qd."""
from product_source_scope import POLICY, validated_excluded_product_keys
from production_scope import resident_production_excluded
from pasture_luc_accounts import normalize_m49


def fill_future_reference_quantities(node, *, historical_supply=None,
                                    historical_demand=None, minimum_baseline=1e-6):
    """Fill one future node and return (Q0, D0) for the caller's drop rule.

    Historical inputs are independently selected scalar quantities. A reviewed
    resident exclusion can retain present or historical consumption, including
    import demand, but cannot derive consumption from the withdrawn product.
    Unreviewed nodes retain the existing positive-reference fallback. If both
    quantities remain nonpositive, return before the fallback; the caller keeps
    its original feed-node retention / zero-node removal policy.
    """
    excluded = resident_production_excluded(getattr(node, 'meta', {}))
    q0 = float(getattr(node, 'Q0', 0.0) or 0.0)
    d0 = float(getattr(node, 'D0', 0.0) or 0.0)
    if excluded:
        q0 = node.Q0 = 0.
    elif q0 <= 0. and historical_supply is not None and historical_supply > 0.:
        q0 = node.Q0 = float(historical_supply)
    if d0 <= 0. and historical_demand is not None and historical_demand > 0.:
        d0 = node.D0 = float(historical_demand)
    if q0 <= 0. and d0 <= 0.:
        return q0, d0
    if q0 <= 0. and not excluded:
        q0 = node.Q0 = max(d0, minimum_baseline)
    if d0 <= 0. and not excluded:
        d0 = node.D0 = max(q0, minimum_baseline)
    return q0, d0


def apply_reviewed_production_scopes(nodes, production):
    # Historical withdrawals apply only to their reviewed year. The 2020
    # decision remains the reference for future supply; never carry a historical
    # exclusion into a later year with an independently observed product.
    years = {2020}
    if 'product_scope_policy' in production:
        years.update(production.loc[production.product_scope_policy.eq(POLICY) &
            production.year.lt(2020), 'year'])
    scopes = {int(year): validated_excluded_product_keys(production, reference_year=int(year))
              for year in sorted(years)}
    audit = []
    for node in nodes:
        # Source tables and nodes can use quoted, padded or numeric M49s.
        # Match the proof validator's canonical key, without changing node IDs.
        key = (normalize_m49(node.country),str(node.commodity))
        scope = scopes.get(min(int(node.year), 2020), {}).get(key)
        if scope is None:
            continue
        meta = dict(getattr(node,'meta',{}) or {})
        meta.update(resident_production_scope_excluded=True,
            resident_production_scope_policy='excluded_unverified_product',
            resident_production_scope_source_id=scope['product_scope_source_id'],
            resident_production_scope_source_locator=scope['product_scope_source_locator'])
        if not resident_production_excluded(meta):
            raise ValueError('Reviewed source exclusion did not reach solver policy')
        audit.append(dict(country=key[0],commodity=key[1],year=int(node.year),
            Q0_before_scope=node.Q0,Q0_model_scope=0.,
            observed_production_status='unknown_not_observed_zero',
            entry_policy=scope['product_scope_entry_policy'],
            source_id=scope['product_scope_source_id'],source_locator=scope['product_scope_source_locator']))
        node.meta = meta
        node.Q0 = 0.
    return audit
