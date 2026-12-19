"""Explicit herd-energy DMI candidates; never fit intake to available resources.

IPCC 2019, Volume 4, Chapter 10, equations 10.8 and 10.14--10.16.
The caller supplies physical herd parameters and their provenance. Product feed
allocation is not a physiological cohort. Regional demographic/digestibility
defaults produce a sensitivity estimate, not an observed national ration.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ['M49_Country_Code', 'livestock_commodity']


def energy_requirement(maintenance, activity, growth, lactation, work, pregnancy,
                       digestibility, *, energy_density=18.45):
    """Return GE MJ/day and DMI kg/day from net-energy components in MJ/day.

    Digestibility is a fraction, not a percentage. A feed energy density of
    18.45 MJ/kg DM is the IPCC explicit default, not digestible/metabolic energy.
    """
    components = np.asarray([maintenance, activity, growth, lactation, work, pregnancy], float)
    if not np.isfinite(components).all() or (components < 0).any():
        raise ValueError('Net-energy requirements must be finite and nonnegative')
    if not np.isfinite(digestibility) or not .40 <= digestibility <= .95:
        raise ValueError('Digestibility must be a fraction within the declared equation domain')
    if not np.isfinite(energy_density) or energy_density <= 0:
        raise ValueError('Feed gross-energy density must be positive')
    de = digestibility * 100
    rem = 1.123 - 4.092e-3 * de + 1.126e-5 * de**2 - 25.4 / de
    reg = 1.164 - 5.16e-3 * de + 1.308e-5 * de**2 - 37.4 / de
    if rem <= 0 or reg <= 0:
        raise ValueError('Nonpositive energy conversion efficiency')
    ge = ((maintenance + activity + lactation + work + pregnancy) / rem + growth / reg) / digestibility
    return float(ge), float(ge / energy_density)


def profile_intake(profile, *, milk_kg_day=None, digestibility_delta=0., energy_density=18.45):
    """Integrate a physical cohort profile once, optionally replacing its milk.

    ``share`` is an annual animal-day share; ``external_feed`` excludes the milk
    intake of calves where maternal milk production already carries its feed.
    When milk is supplied, it is national milk per head of this profile, not per
    product-allocation head. Profile milk weights distribute that observed total.
    """
    p = profile.copy()
    required = ['share', 'maintenance', 'activity', 'growth', 'lactation', 'work',
                'pregnancy', 'digestibility', 'milk_kg_day', 'fat_pct', 'external_feed']
    if p.empty or p[required].isna().any().any():
        raise ValueError('Incomplete physical cohort parameters')
    if p.cohort.duplicated().any() or (p.share < 0).any() or not np.isclose(p.share.sum(), 1., atol=1e-10, rtol=0):
        raise ValueError('Cohort animal-day shares must sum to one without duplicates')
    if not np.isfinite(digestibility_delta):
        raise ValueError('Nonfinite digestibility sensitivity')
    if milk_kg_day is not None:
        if not np.isfinite(milk_kg_day) or milk_kg_day < 0:
            raise ValueError('Missing milk cannot be interpreted as zero')
        old_milk = float((p.share * p.milk_kg_day).sum())
        if old_milk <= 0 and milk_kg_day > 0:
            raise ValueError('No lactating cohort for positive milk production')
        if old_milk > 0:
            p['lactation'] = p.milk_kg_day * (milk_kg_day / old_milk) * (1.47 + .40 * p.fat_pct)
    total = 0.
    for row in p.itertuples():
        if row.external_feed not in (True, False, 0, 1):
            raise ValueError('External feed scope must be explicit')
        if not row.external_feed:
            continue
        _, dmi = energy_requirement(row.maintenance, row.activity, row.growth,
            row.lactation, row.work, row.pregnancy,
            row.digestibility + digestibility_delta, energy_density=energy_density)
        total += row.share * dmi
    return float(total)


def rescale_species_accounts(accounts, targets):
    """Apply independently calculated whole-species totals to feed allocations.

    Preserves physical stocks, product quantities, zero/missing accounts and the
    milk/meat allocation fractions. All current per-output/per-head adapters are
    updated consistently. Historical alternative estimates are retained intact.
    """
    a, t = accounts.copy(), targets.copy()
    keys = ['M49_Country_Code', 'species']
    if a.duplicated(KEY).any() or t.duplicated(keys).any():
        raise ValueError('Duplicate account or herd target')
    if (~np.isfinite(t.target_dmi_kg) | t.target_dmi_kg.le(0)).any():
        raise ValueError('Targets must be independent finite positive estimates')
    if t.source_id.isna().any() or t.source_id.astype(str).str.strip().eq('').any():
        raise ValueError('Each target needs provenance')
    a['annual_total_dmi_kg_before_energy_calibration'] = a.annual_total_dmi_kg
    a['dmi_energy_calibration_factor'] = 1.
    audits = []
    for r in t.itertuples():
        selected = a.M49_Country_Code.eq(r.M49_Country_Code) & a.species.eq(r.species) & a.annual_total_dmi_kg.gt(0)
        prior = float(a.loc[selected, 'annual_total_dmi_kg'].sum())
        if prior <= 0:
            raise ValueError('No prior feed allocation for target herd')
        factor = r.target_dmi_kg / prior
        a.loc[selected, 'annual_total_dmi_kg'] *= factor
        a.loc[selected, 'dmi_energy_calibration_factor'] = factor
        a.loc[selected, 'annual_dmi_kg_per_head'] = a.loc[selected, 'annual_total_dmi_kg'] / a.loc[selected, 'stock2020'].where(a.loc[selected, 'stock2020'].gt(0))
        a.loc[selected, 'feed_dm_kg_per_t_output'] = a.loc[selected, 'annual_total_dmi_kg'] / a.loc[selected, 'output_t_2020'].where(a.loc[selected, 'output_t_2020'].gt(0))
        a.loc[selected, 'feed_dm_kg_per_kg_output'] = a.loc[selected, 'feed_dm_kg_per_t_output'] / 1000
        a.loc[selected, 'estimation_method'] = 'independent_herd_energy_reference_fixed_product_allocation'
        a.loc[selected, 'source_id'] = a.loc[selected, 'source_id'].fillna('').astype(str) + ';' + str(r.source_id)
        a.loc[selected, 'reference_note'] = a.loc[selected, 'reference_note'].fillna('').astype(str) + '; Regional physical herd energy candidate; allocation per product remains nonphysiological; resources not fitted'
        audits.append(dict(M49_Country_Code=r.M49_Country_Code, species=r.species,
            before_dmi_kg=prior, after_dmi_kg=float(a.loc[selected,'annual_total_dmi_kg'].sum()),
            target_dmi_kg=r.target_dmi_kg, factor=factor, source_id=r.source_id))
    return a, pd.DataFrame(audits)
