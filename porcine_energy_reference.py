"""Pig annual ME from explicitly disjoint physical cohorts, FAO GLEAM 3.

Equations 3.43--3.48, Tables 3.12--3.14 (printed pp. 59--61).
No feed supply, available land or desired calibration result enters this module.
Suckling piglets receive milk through the sow lactation budget and must not be
charged a second external feed budget. Purchased creep feed is a separate input.
"""
import numpy as np
import pandas as pd

PIG_SOURCE = "FAO_GLEAM3_3p6p2_Equations3p43to3p48"
_TISSUE = {"backyard": .60, "intermediate": .65, "industrial": .70}
_CLASSES = {"sow_idle", "sow_gestating", "sow_lactating", "boar",
            "replacement", "replacement_gestating", "replacement_lactating",
            "growing"}


def pig_energy_budget(profile):
    """Integrate ME over supplied animal-days and total liveweight gain.

    Required columns are system, cohort_class, body_weight_kg, animal_days,
    liveweight_gain_kg and source_id. Weight is the phase-average weight (Table
    3.13), not birth weight. Reproductive phases additionally require litter_size;
    lactating rows require birth_weight_kg, weaning_weight_kg, lactation_days and
    piglet_mortality_fraction. Explicit replacement pregnancy/lactation days
    already select the reproductive subset: do not divide these by AFC again.
    This function cannot certify that a supplied cohort list covers a whole herd;
    the herd builder must independently demonstrate that coverage.
    """
    p = profile.copy()
    required = ["system", "cohort_class", "body_weight_kg", "animal_days",
                "liveweight_gain_kg", "source_id"]
    if p.empty or not set(required).issubset(p):
        raise ValueError("Complete physical pig cohorts are required")
    if p[required].isna().any().any() or p.source_id.astype(str).str.strip().eq("").any():
        raise ValueError("Missing physical input or provenance")
    if not p.system.isin(_TISSUE).all() or not p.cohort_class.isin(_CLASSES).all():
        raise ValueError("Unknown pig system or physical cohort")
    q = p[["body_weight_kg", "animal_days", "liveweight_gain_kg"]].to_numpy(float)
    if (~np.isfinite(q) | (q < 0)).any() or (p.body_weight_kg.le(0) & p.animal_days.gt(0)).any():
        raise ValueError("Invalid physical pig quantity")
    if (p.liveweight_gain_kg.gt(0) & (~p.cohort_class.str.startswith("replacement") & p.cohort_class.ne("growing"))).any():
        raise ValueError("Growth belongs to replacement or growing cohorts")
    if (p.liveweight_gain_kg.gt(0) & p.animal_days.eq(0)).any():
        raise ValueError("Positive growth requires positive animal-days")
    rows = []
    for r in p.itertuples():
        activity = 1.125 if r.system == "backyard" else 1.
        maintenance = .4435 * float(r.body_weight_kg)**.75 * activity * r.animal_days
        gestation = lactation = 0.
        if r.cohort_class.endswith(("gestating", "lactating")):
            litter = float(getattr(r, "litter_size", np.nan))
            if not np.isfinite(litter) or litter <= 0:
                raise ValueError("Reproductive phase needs a positive sourced litter size")
            if r.cohort_class.endswith("gestating"):
                gestation = .14985 * litter * r.animal_days
            else:
                vals = [float(getattr(r, n, np.nan)) for n in
                        ("birth_weight_kg", "weaning_weight_kg", "lactation_days", "piglet_mortality_fraction")]
                birth, wean, duration, mortality = vals
                if not np.isfinite(vals).all() or not (0 < birth < wean and duration > 0 and 0 <= mortality < 1):
                    raise ValueError("Invalid sourced lactation inputs")
                daily = litter * (1 - .5 * mortality) * (.02059 * (wean - birth) * 1000 / duration - .3766 / .67)
                if daily < 0:
                    raise ValueError("Lactation regression outside its physical domain")
                lactation = daily * r.animal_days
        tissue = _TISSUE[r.system]
        protein = r.liveweight_gain_kg * tissue * .23 * 54.
        fat = r.liveweight_gain_kg * (1 - tissue) * .90 * 52.3
        rows.append([activity, maintenance, gestation, lactation, protein, fat])
    columns = ["activity_coefficient", "maintenance_ME_MJ", "gestation_ME_MJ",
               "lactation_ME_MJ", "protein_growth_ME_MJ", "fat_growth_ME_MJ"]
    p[columns] = rows
    p["total_ME_MJ"] = p[columns[1:]].sum(axis=1)
    if not np.isfinite(p.total_ME_MJ).all():
        raise ValueError("Pig energy overflow")
    p["coefficient_source_id"] = PIG_SOURCE
    result = {col: float(p[col].sum()) for col in columns[1:]}
    result.update(metabolizable_energy_MJ=float(p.total_ME_MJ.sum()),
                  animal_days=float(p.animal_days.sum()),
                  liveweight_gain_kg=float(p.liveweight_gain_kg.sum()),
                  cohorts=p, source_id=PIG_SOURCE)
    return result


def sow_cycle_profile(*, sow_years, system, body_weight_kg, litters_per_year,
                      litter_size, birth_weight_kg, weaning_weight_kg,
                      gestation_days, lactation_days, piglet_mortality_fraction,
                      source_id):
    """Disjoint annual sow phases with explicit sourced cycle parameters.

    sow_years is integrated annual sow inventory, not annual farrowing events.
    A cycle exceeding 365 sow-days is rejected rather than rescaled.
    """
    vals = [sow_years, body_weight_kg, litters_per_year, litter_size,
            birth_weight_kg, weaning_weight_kg, gestation_days, lactation_days,
            piglet_mortality_fraction]
    if not np.isfinite(vals).all() or sow_years < 0 or min(vals[1:8]) <= 0:
        raise ValueError("Invalid sow cycle quantities")
    if not 0 <= piglet_mortality_fraction < 1 or weaning_weight_kg <= birth_weight_kg:
        raise ValueError("Invalid piglet cycle quantities")
    gest = litters_per_year * gestation_days
    lact = litters_per_year * lactation_days
    idle = 365. - gest - lact
    if idle < 0:
        raise ValueError("Sow reproductive phases exceed a physical year")
    weights = [body_weight_kg,
               body_weight_kg + (litter_size * birth_weight_kg + .15 * body_weight_kg) / 2,
               body_weight_kg * 1.075]
    return pd.DataFrame([dict(system=system, cohort_class=c,
        body_weight_kg=w, animal_days=d * sow_years, liveweight_gain_kg=0.,
        litter_size=litter_size, birth_weight_kg=birth_weight_kg,
        weaning_weight_kg=weaning_weight_kg, lactation_days=lactation_days,
        piglet_mortality_fraction=piglet_mortality_fraction, source_id=source_id)
        for c, w, d in zip(["sow_idle", "sow_gestating", "sow_lactating"],
                           weights, [idle, gest, lact])])
