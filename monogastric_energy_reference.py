"""Independent poultry maintenance/growth/egg energy from physical animal-days.

FAO GLEAM 3 model description, section 3.6.3, equations 3.49--3.52 and
Tables 3.15--3.16 (printed pp. 62--64). Coefficients derive from Sakomura
(2004). The caller supplies disjoint physical cohorts or day-level rows. Annual
DOC placements are never multiplied by 365 as if they were standing inventory.
This module does not read feed capacities or derive herd size from feed supply.
"""
import numpy as np
import pandas as pd

POULTRY_SOURCE='FAO_GLEAM3_Model_Description_3p6p3_Equations3p49to3p52_Tables3p15to3p16'

def poultry_energy_budget(profile):
    """Return annual metabolizable-energy need from explicit physical inputs.

    Required columns: system (backyard/layers/broilers), cohort_class
    (adult/laying/replacement/growing/broiler), body_weight_kg, animal_days,
    liveweight_gain_kg, egg_mass_kg, source_id. Growth and eggs are TOTAL mass
    for each row, not per-animal daily rates. To integrate a growth curve, pass
    a row for each day with mean live weight, surviving animal-days, and mass
    gains, including explicitly accounted animals that die. Breeder cohorts
    must be supplied separately. Missing background cohorts are never invented.

    GLEAM assumes 20 C for industrial systems. Backyard temperature must be
    supplied as temperature_C; feathering_score defaults to the documented 1.
    No ingredient quality, concentration guideline or resource cap enters this
    independent annual budget. CP/amino acids/minerals require separate checks.
    """
    p=profile.copy()
    required=['system','cohort_class','body_weight_kg','animal_days','liveweight_gain_kg','egg_mass_kg','source_id']
    if not set(required).issubset(p.columns) or p.empty:raise ValueError('Complete physical poultry cohort inputs are required')
    if p[required].isna().any().any() or p.source_id.astype(str).str.strip().eq('').any():raise ValueError('Missing physical input or provenance')
    numeric=['body_weight_kg','animal_days','liveweight_gain_kg','egg_mass_kg']
    v=p[numeric].to_numpy(float)
    if (~np.isfinite(v)|(v<0)).any() or (p.body_weight_kg.le(0)&p.animal_days.gt(0)).any():raise ValueError('Invalid physical poultry quantities')
    if not p.system.isin(['backyard','layers','broilers']).all():raise ValueError('Unrecognized poultry production system')
    if not p.cohort_class.isin(['adult','laying','replacement','growing','broiler']).all():raise ValueError('Unrecognized poultry physical cohort')
    if (p.egg_mass_kg.gt(0)&~p.cohort_class.isin(['adult','laying'])).any():raise ValueError('Egg production assigned to a non-laying physical cohort')
    if (p.cohort_class.eq('broiler')&~p.system.eq('broilers')).any():raise ValueError('Broiler growth coefficient requires broiler system')
    maintenance=[];growth=[];temperatures=[];activity=[];sources=[]
    for r in p.itertuples():
        explicit=getattr(r,'temperature_C',np.nan)
        if r.system=='backyard':
            if not np.isfinite(explicit):raise ValueError('Backyard temperature needs explicit national/climatic provenance')
            t=float(explicit);act=1.25
        else:t=20. if not np.isfinite(explicit) else float(explicit);act=1.
        adult=r.cohort_class in ['adult','laying']
        if r.system=='backyard':
            if adult:temp=.693-.0099*t;cg=.0279
            else:
                feather=float(getattr(r,'feathering_score',1.))
                if not np.isfinite(feather) or not 0<=feather<=1:raise ValueError('Invalid feathering score')
                lct=24.54-5.65*feather;temp=.386+.03*(lct-t) if t<lct else .386+.0037*(t-lct);cg=.02117
        elif r.system=='layers':
            temp=.693-.0099*t if adult else .390;cg=.0279 if adult else .02117
        elif adult:temp=.806-.026*t+.0005*t*t;cg=.03185
        elif r.cohort_class=='broiler':temp=1.287-.065*t+.0013*t*t;cg=.01655
        else:temp=.727-.00786*t;cg=.01045
        if temp<=0:raise ValueError('Temperature is outside the documented regression physical domain')
        maintenance.append(temp*r.body_weight_kg**.75*act*r.animal_days)
        growth.append(cg*1000*r.liveweight_gain_kg)
        temperatures.append(t);activity.append(act);sources.append(POULTRY_SOURCE)
    p['temperature_used_C']=temperatures;p['activity_coefficient']=activity;p['maintenance_ME_MJ']=maintenance;p['growth_ME_MJ']=growth
    # 10.03 kJ/g egg is numerically 10.03 MJ/kg egg, not 0.01003 MJ/kg.
    p['egg_ME_MJ']=10.03*p.egg_mass_kg;p['total_ME_MJ']=p[['maintenance_ME_MJ','growth_ME_MJ','egg_ME_MJ']].sum(axis=1);p['coefficient_source_id']=sources
    return dict(metabolizable_energy_MJ=float(p.total_ME_MJ.sum()),maintenance_ME_MJ=float(p.maintenance_ME_MJ.sum()),growth_ME_MJ=float(p.growth_ME_MJ.sum()),egg_ME_MJ=float(p.egg_ME_MJ.sum()),animal_days=float(p.animal_days.sum()),liveweight_gain_kg=float(p.liveweight_gain_kg.sum()),egg_mass_kg=float(p.egg_mass_kg.sum()),cohorts=p,source_id=POULTRY_SOURCE)
