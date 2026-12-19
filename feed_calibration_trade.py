"""Couple existing grouped import headroom to variable biological feed recipes.

Used only in joint recipe design. Production fixed-recipe trade policy is not
changed. The caller has already validated the feed bundle and model identity.
"""
import numpy as np
import pandas as pd


def rebind_joint_trade_feed(model, frame, links, *, quantity_scale=1000.):
    """Use current cap membership; recipe variables are always kt dry matter.

    ``quantity_scale`` is tonnes per model quantity unit. The frame's
    intensity columns describe the fixed recipe actually present in the model.
    """
    if not np.isfinite(quantity_scale) or quantity_scale <= 0:
        raise ValueError('Trade recipe quantity scale must be finite and positive')
    m = model
    primary = frame[frame.source_kind.eq('commodity_feed')]
    audit = []
    for row in m.getConstrs():
        if not row.ConstrName.startswith('trade_cap_region_pos['):
            continue
        expr = m.getRow(row)
        before = {expr.getVar(i).VarName: expr.getCoeff(i) for i in range(expr.size())}
        rhs_before = row.RHS
        members = []
        for name in before:
            if name.startswith('net_import['):
                country, rest = name[11:-1].split(',', 1)
                commodity, year = rest.rsplit(',', 1)
                assert year == '2080' and before[name] == 1.
                members.append((country, commodity))
        assert members, row.ConstrName
        selected = pd.concat([
            primary[primary.M49_Country_Code.eq(country)
                    & primary.feed_commodity.str.replace(' ', '_').eq(commodity)]
            for country, commodity in members
        ])
        if selected.empty:
            continue
        expected = {}
        background = 0.
        for (country, animal), part in selected.groupby(['M49_Country_Code', 'livestock_commodity']):
            if part.activity_type.iloc[0] == 'product':
                name = f'Qs[{country},{animal.replace(" ", "_")},2080]'
                expected[name] = -float(part.primary_wet_tonnes_per_t_product.sum())
            else:
                background += float(part.background_primary_wet_tonnes.sum()) / quantity_scale
        for name, coefficient in expected.items():
            assert np.isclose(before.get(name, 0.), coefficient, rtol=1e-11, atol=1e-10), (row.ConstrName, name)
            m.chgCoeff(row, m.getVarByName(name), 0.)
        row.RHS = rhs_before - background
        reconstructed = {name: value for name, value in before.items() if name not in expected}
        constant = 0.
        for i, option in selected.iterrows():
            dm = float(links.loc[option.M49_Country_Code, option.resource_pool].dm_fraction)
            coefficient = -1000. / (quantity_scale * dm)
            m.chgCoeff(row, m.getVarByName(f'calibration_feed_ktDM_{i}'), coefficient)
            if option.activity_type == 'product':
                name = f'Qs[{option.M49_Country_Code},{option.livestock_commodity.replace(" ", "_")},2080]'
                reconstructed[name] = reconstructed.get(name, 0.) + coefficient * float(option.source_dm_kg_per_t_product) * quantity_scale / 1e6
            else:
                constant += coefficient * float(option.background_source_dm_kg) / 1e6
        difference = max((abs(reconstructed.get(name, 0.) - before.get(name, 0.))
                          for name in set(reconstructed) | set(before)), default=0.)
        assert difference <= 1e-8
        rhs_difference = rhs_before - background - constant - rhs_before
        assert abs(rhs_difference) <= 1e-8
        audit.append(dict(row=row.ConstrName, members=members, options=len(selected),
                          maximum_original_coefficient_difference=difference,
                          original_rhs_difference=rhs_difference,
                          background_wet_kt=background * quantity_scale / 1000.,
                          model_quantity_scale=quantity_scale))
    m.update()
    return audit
