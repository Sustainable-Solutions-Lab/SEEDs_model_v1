"""Source-explicit annual sheep/goat energy ledger (IPCC 2019 V4 Ch10).

This evaluates physical activities, never feed supplies. A component lower
bound is conditional on supplied animal days and representative body weights;
it is not a complete DMI estimate or a publishable national observation.
Milk transferred from a dam to its young is counted at the dam once. Missing
young feed partition, growth or reproduction is never silently replaced by 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dmi_energy_calibration import energy_requirement

MILK_ENERGY_MJ_KG = {'Goats': 3., 'Sheep': 4.6}
COMPONENTS = ('maintenance', 'activity', 'growth', 'lactation', 'pregnancy', 'wool')


def _number(value, name, *, positive=False):
    value = float(value)
    if not np.isfinite(value) or value < 0 or (positive and value <= 0):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')
    return value


def _source(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} requires an explicit source or named assumption')


def maintenance_coefficient(species, age_class, sex_class):
    """Table 10.4: the 15% intact-male adjustment applies to sheep rows.

    Goats have their own .315 coefficient; no extra bovine male coefficient
    or lactating-cow multiplier is transferred to them.
    """
    if species not in MILK_ENERGY_MJ_KG or age_class not in ('young', 'adult'):
        raise ValueError('Explicit sheep/goat age class required')
    if sex_class not in ('female', 'intact_male', 'castrate'):
        raise ValueError('Explicit sex/castration assumption required')
    if species == 'Goats':
        return .315
    coefficient = .236 if age_class == 'young' else .217
    return coefficient * (1.15 if sex_class == 'intact_male' else 1.)


def growth_energy(species, sex_class, start_weight_kg, end_weight_kg,
                  *, trajectories, source_id):
    """Annual MJ for explicit completed growth trajectories (Eq10.7).

    Start is weaning (the point at which milk supplies half of energy), end
    is one year or earlier slaughter. ``trajectories`` is an annual activity
    count, not standing young stock. Do not divide by 365 here: the daily
    equation's annual sum cancels that denominator. Older replacement growth
    requires a separate sourced extension rather than mislabelling Eq10.7.
    """
    _source(source_id, 'Growth trajectory')
    start = _number(start_weight_kg, 'Start body weight', positive=True)
    end = _number(end_weight_kg, 'End body weight', positive=True)
    count = _number(trajectories, 'Annual trajectories')
    maintenance_coefficient(species, 'young', sex_class)
    if end < start:
        raise ValueError('Growth endpoint cannot precede start weight')
    a, b = (5., .33) if species == 'Goats' else {
        'female': (2.1, .45), 'intact_male': (2.5, .35), 'castrate': (4.4, .32)
    }[sex_class]
    return count * (end-start) * (a + b*(start+end)/2.)


def nursing_milk_from_gain(birth_to_weaning_gain_kg, *, recorded_fed_milk_kg,
                           source_id):
    """Eq10.10 young milk minus milk already in net-production statistics.

    FAO net milk excludes directly suckled milk but includes milk milked and
    then fed to livestock (FBS Handbook VII.1.1.2-3). The latter must therefore
    be supplied explicitly, even when a reviewed scenario sets it to zero.
    Otherwise adding all 5*gain to reported production can double count it.
    """
    _source(source_id, 'Birth-to-weaning growth')
    total = 5.*_number(birth_to_weaning_gain_kg, 'Total preweaning liveweight gain')
    recorded = _number(recorded_fed_milk_kg, 'Already recorded milk fed to young')
    if recorded > total:
        raise ValueError('Recorded fed milk exceeds the estimated young milk requirement')
    return total-recorded


def milk_energy_ledger(species, reported_milk_kg, *, nursing_milk_kg,
                       reported_scope, source_id, require_complete=True):
    """Preserve measured milk; resolve internal nursing without double count.

    ``nursing_milk_kg`` means directly suckled milk, not milk already milked and
    recorded as production before being fed to young. ``excludes_nursing``
    adds this separately estimated suckled milk; ``includes_nursing``
    keeps the reported total. ``unknown`` gives only a component lower bound.
    The caller must separately resolve the young's solid-feed energy share.
    """
    _source(source_id, 'Milk ledger')
    if species not in MILK_ENERGY_MJ_KG:
        raise ValueError('Sheep or goat milk required')
    reported = _number(reported_milk_kg, 'Reported annual milk')
    if reported_scope not in ('includes_nursing', 'excludes_nursing', 'unknown'):
        raise ValueError('Explicit reported milk scope required')
    unresolved = nursing_milk_kg is None or reported_scope == 'unknown'
    nursing = None if nursing_milk_kg is None else _number(nursing_milk_kg, 'Nursing milk')
    if require_complete and unresolved:
        raise ValueError('Nursing milk quantity and reported milk scope remain unresolved')
    if reported_scope == 'includes_nursing' and nursing is not None and nursing > reported:
        raise ValueError('Internal nursing cannot exceed an inclusive milk total')
    total = reported
    if reported_scope == 'excludes_nursing' and nursing is not None:
        total += nursing
    return dict(reported_milk_kg=reported, nursing_milk_kg=nursing,
                reported_scope=reported_scope, dam_milk_total_kg=total,
                net_energy_MJ=total*MILK_ENERGY_MJ_KG[species],
                complete=not unresolved, source_id=source_id)


def pregnancy_energy(maintenance_MJ_day, annual_pregnancies, *,
                      single_fraction, twin_fraction, triple_plus_fraction,
                      source_id):
    """Eq10.13: 147-day gestation is already annualised in Table10.7.

    Annual pregnancies are explicit events, not a fertility fraction mistaken
    for an annual rate. No second 147/365 multiplier is applied.
    """
    _source(source_id, 'Pregnancy activity')
    fractions = np.array([single_fraction, twin_fraction, triple_plus_fraction], float)
    if not np.isfinite(fractions).all() or (fractions < 0).any() or not np.isclose(fractions.sum(), 1., rtol=0, atol=1e-12):
        raise ValueError('Birth-type fractions must be nonnegative and sum to one')
    coefficient = float(fractions @ np.array([.077, .126, .150]))
    return (365.*_number(maintenance_MJ_day, 'Dam maintenance')
            *_number(annual_pregnancies, 'Annual pregnancies')*coefficient)


def energy_budget(cohorts, *, species, reported_milk_kg, milk_source_id,
                  reported_milk_scope, nursing_milk_kg=None,
                  growth_MJ=None, growth_source_id=None,
                  pregnancy_MJ=None, pregnancy_source_id=None,
                  wool_kg=None, wool_source_id=None,
                  energy_digestibility, require_complete=True):
    """Integrate the six annual net-energy components, retaining missingness.

    Cohorts require physical animal_days, body weight, age/sex class, activity
    coefficient (MJ/kg/day), external_feed_fraction and source_id. The external
    fraction refers to the maintenance/activity NE supplied by non-milk feeds,
    not a ration mass fraction. For a conditional lower bound, missing young
    partition omits their maintenance/activity and records that omission.
    Adults must be entirely inside the external-feed account. Growth must cover
    all external-feed growth (including older replacements) with its own source.
    Values of zero are accepted only with explicit provenance, never inferred.
    """
    if species not in MILK_ENERGY_MJ_KG:
        raise ValueError('Sheep or goats required')
    p = cohorts.copy()
    required = ['cohort', 'animal_days', 'weight_kg', 'age_class', 'sex_class',
                'activity_coefficient', 'external_feed_fraction', 'source_id']
    if p.empty or any(c not in p for c in required) or p.cohort.duplicated().any():
        raise ValueError('Unique, explicit physical cohorts required')
    totals = dict.fromkeys(COMPONENTS, 0.)
    omitted, detail = [], []
    for r in p.itertuples():
        _source(r.source_id, 'Physical cohort')
        _source(r.cohort, 'Cohort identifier')
        days = _number(r.animal_days, 'Animal days')
        bw = _number(r.weight_kg, 'Body weight', positive=True)
        cfi = maintenance_coefficient(species, r.age_class, r.sex_class)
        maintenance = cfi*bw**.75
        fraction = r.external_feed_fraction
        if pd.isna(fraction):
            if r.age_class != 'young':
                raise ValueError('Adult external-feed scope cannot be missing')
            omitted.append('young_external_feed_partition:'+r.cohort)
            factor = 0.
        else:
            factor = _number(fraction, 'External-feed NE fraction')
            if factor > 1 or (r.age_class == 'adult' and factor != 1.):
                raise ValueError('Invalid external-feed scope for physical age class')
        if pd.isna(r.activity_coefficient):
            omitted.append('activity:'+r.cohort)
            activity = 0.
        else:
            activity = _number(r.activity_coefficient, 'Activity coefficient')*bw
        nm, na = maintenance*days*factor, activity*days*factor
        totals['maintenance'] += nm
        totals['activity'] += na
        detail.append(dict(cohort=r.cohort, animal_days=days,
            maintenance_coefficient=cfi, maintenance_MJ_day=maintenance,
            activity_MJ_day=activity, external_feed_fraction=fraction,
            maintenance_MJ=nm, activity_MJ=na, source_id=r.source_id))
    milk = milk_energy_ledger(species, reported_milk_kg,
        nursing_milk_kg=nursing_milk_kg, reported_scope=reported_milk_scope,
        source_id=milk_source_id, require_complete=False)
    totals['lactation'] = milk['net_energy_MJ']
    if not milk['complete']:
        omitted.append('milk_scope_or_nursing_quantity')
    for component, quantity, source in [('growth', growth_MJ, growth_source_id),
            ('pregnancy', pregnancy_MJ, pregnancy_source_id),
            ('wool', wool_kg, wool_source_id)]:
        if quantity is None:
            omitted.append(component)
        else:
            _source(source, component)
            value = _number(quantity, component)
            totals[component] = value*24. if component == 'wool' else value
    if require_complete and omitted:
        raise ValueError('Incomplete whole-herd energy: '+', '.join(omitted))
    # Annual totals use the same linear-in-NE conversion as daily Eq10.16.
    ge, dmi = energy_requirement(totals['maintenance'], totals['activity'],
        totals['growth']+totals['wool'], totals['lactation'], 0.,
        totals['pregnancy'], energy_digestibility)
    return dict(species=species, net_energy_MJ=totals,
        gross_energy_MJ=ge, digestible_energy_MJ=ge*energy_digestibility,
        reference_DMI_kg_at_18_45_MJ_kg=dmi,
        energy_digestibility=float(energy_digestibility),
        animal_days=float(p.animal_days.sum()), cohorts=pd.DataFrame(detail),
        milk_ledger=milk, omitted_components=omitted,
        coverage=('complete_component_ledger' if not omitted else 'conditional_component_lower_bound'),
        publishable=False)
