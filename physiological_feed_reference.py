"""Source-explicit physical-herd nutrient constraints for ration calibration.

This module does not infer physiology from a prior ration or resource capacity.
IPCC net energy is integrated over physical animal-day cohorts, once per herd.
Protein/fibre/fat limits must be supplied with their own applicable sources;
these quality screens are not a claim of amino-acid or mineral adequacy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dmi_energy_calibration import energy_requirement


def profile_energy_budget(profile, *, heads, milk_kg_day=None, days=365.,
                          digestibility_delta=0.):
    """Calculate annual GE/DE and mean physical weight from a cohort profile.

    ``milk_kg_day`` is reported milk per physical profile head, not per feed
    allocation. Missing milk retains the explicitly supplied profile estimate.
    Calf milk is excluded when ``external_feed`` is false. Digestibility is the
    energy digestibility used by IPCC equations 10.14--10.16, not OM or DM DI.
    """
    p = profile.copy()
    required = ['cohort', 'share', 'maintenance', 'activity', 'growth',
                'lactation', 'work', 'pregnancy', 'digestibility',
                'milk_kg_day', 'fat_pct', 'external_feed', 'weight_kg']
    if p.empty or p[required].isna().any().any():
        raise ValueError('Physical cohort parameters are incomplete')
    if p.cohort.duplicated().any() or (p.share < 0).any() or not np.isclose(p.share.sum(), 1., rtol=0, atol=1e-10):
        raise ValueError('Physical cohort shares must sum to one')
    if not np.isfinite([heads, days, digestibility_delta]).all() or heads < 0 or days <= 0:
        raise ValueError('Invalid physical inventory or animal-day duration')
    if (p.weight_kg <= 0).any():
        raise ValueError('Physical body weight must be positive')
    if milk_kg_day is not None:
        if not np.isfinite(milk_kg_day) or milk_kg_day < 0:
            raise ValueError('Missing milk is not observed zero milk')
        old = float((p.share * p.milk_kg_day).sum())
        if old <= 0 and milk_kg_day > 0:
            raise ValueError('Positive milk needs a lactating physical cohort')
        if old > 0:
            p['lactation'] = p.milk_kg_day * (milk_kg_day / old) * (1.47 + .40 * p.fat_pct)
    rows = []
    for r in p.itertuples():
        if r.external_feed not in (True, False, 0, 1):
            raise ValueError('External feed scope must be explicit')
        de = r.digestibility + digestibility_delta
        # Milk-fed calves are outside the forage equation domain and their
        # maternal milk production already carries the external feed burden.
        ge = 0.
        if r.external_feed:
            ge, _ = energy_requirement(r.maintenance, r.activity, r.growth,
                r.lactation, r.work, r.pregnancy, de)
        animal_days = heads * days * r.share
        active = float(bool(r.external_feed))
        rows.append(dict(cohort=r.cohort, animal_days=animal_days,
            gross_energy_MJ=animal_days * ge * active,
            digestible_energy_MJ=animal_days * ge * de * active,
            net_energy_maintenance_MJ=animal_days * (r.maintenance + r.activity + r.lactation + r.work + r.pregnancy) * active,
            net_energy_growth_MJ=animal_days * r.growth * active,
            external_weight_kg_days=animal_days * r.weight_kg * active,
            energy_digestibility=de, external_feed=bool(r.external_feed)))
    details = pd.DataFrame(rows)
    ge = float(details.gross_energy_MJ.sum())
    de = float(details.digestible_energy_MJ.sum())
    return dict(gross_energy_MJ=ge, digestible_energy_MJ=de,
        energy_digestibility=de/ge if ge > 0 else np.nan,
        net_energy_maintenance_MJ=float(details.net_energy_maintenance_MJ.sum()),
        net_energy_growth_MJ=float(details.net_energy_growth_MJ.sum()),
        external_weight_kg_days=float(details.external_weight_kg_days.sum()),
        animal_days=heads*days, cohorts=details)


def combine_energy_budgets(budgets):
    """Combine disjoint physical profiles, never overlapping product accounts."""
    if not budgets:
        raise ValueError('At least one disjoint physical profile is required')
    out = {key: sum(float(b[key]) for b in budgets) for key in
           ['gross_energy_MJ', 'digestible_energy_MJ', 'external_weight_kg_days', 'animal_days',
            'net_energy_maintenance_MJ', 'net_energy_growth_MJ']}
    out['energy_digestibility'] = out['digestible_energy_MJ']/out['gross_energy_MJ'] if out['gross_energy_MJ'] > 0 else np.nan
    return out


def nutrient_constraints(options, *, group, annual_dmi_kg, energy_budget,
                         quality_bounds, digestibility_half_width=.05):
    """Return option coefficients and fixed-DMI bounds for the existing LP.

    Options need GE, DE (MJ/kgDM), CP/NDF/fat (kg/kgDM) as requested by
    ``quality_bounds``. The caller supplies each quality limit and source_id.
    Energy-DI bounds protect the conversion efficiency assumption used in the
    physical energy calculation. They are sensitivity parameters, not an
    uncertainty interval. No prior-ration nutrient concentration is consulted.
    """
    o = options.copy()
    if o.empty or not o.group.eq(group).all():
        raise ValueError('Exactly one whole-herd group is required')
    if not np.isfinite(annual_dmi_kg) or annual_dmi_kg <= 0:
        raise ValueError('Whole-herd DMI must be positive')
    for col in ['gross_energy', 'digestible_energy']:
        if col not in o or (~np.isfinite(o[col]) | o[col].lt(0)).any():
            raise ValueError('Missing or invalid primary nutrient: ' + col)
    if (o.digestible_energy > o.gross_energy).any():
        raise ValueError('Digestible energy cannot exceed gross energy')
    q = float(energy_budget['energy_digestibility'])
    requirement = float(energy_budget['digestible_energy_MJ']) / annual_dmi_kg
    if not np.isfinite([q, requirement, digestibility_half_width]).all() or not 0 <= digestibility_half_width <= .2 or requirement <= 0:
        raise ValueError('Invalid physical energy budget')
    lo, hi = max(.40, q-digestibility_half_width), min(.95, q+digestibility_half_width)
    # Existing LP requires nonnegative nutrient coefficients. Adding the same
    # constant to each ingredient preserves a mean/ratio inequality exactly.
    offset = max(1., float(o.gross_energy.max()))
    o['energy_DI_lower'] = o.digestible_energy - lo * o.gross_energy + offset
    o['energy_DI_upper'] = hi * o.gross_energy - o.digestible_energy + offset
    source = 'IPCC2019_V4Ch10_Eq10.14-10.16;physical_animal_day_energy_budget'
    bounds = [dict(group=group, nutrient='digestible_energy', lower=requirement,
        upper=max(requirement, float(o.digestible_energy.max())), source_id=source),
        dict(group=group, nutrient='energy_DI_lower', lower=offset,
             upper=max(offset, float(o.energy_DI_lower.max())), source_id=source),
        dict(group=group, nutrient='energy_DI_upper', lower=offset,
             upper=max(offset, float(o.energy_DI_upper.max())), source_id=source)]
    for row in quality_bounds:
        if not str(row.get('source_id', '')).strip():
            raise ValueError('Quality bounds require applicable source provenance')
        nutrient = row['nutrient']
        if nutrient not in o or (~np.isfinite(o[nutrient]) | o[nutrient].lt(0)).any():
            raise ValueError('Missing or invalid primary nutrient: ' + nutrient)
        low, high = float(row['lower']), float(row['upper'])
        if not np.isfinite([low, high]).all() or low < 0 or low > high:
            raise ValueError('Invalid sourced quality bound')
        bounds.append(dict(group=group, nutrient=nutrient, lower=low,
                           upper=high, source_id=row['source_id']))
    return o, pd.DataFrame(bounds)
