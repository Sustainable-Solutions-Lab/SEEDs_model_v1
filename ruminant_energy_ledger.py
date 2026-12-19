"""Validate named whole-herd external-feed energy sensitivity inputs.

This adapter does not certify demographic proxies. Failed independent activity
checks remain visible in every supplied row and in diagnostic provenance.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from pasture_luc_accounts import normalize_m49

KEY=['M49_Country_Code','species','diet_energy_DI']


def validate_energy_ledger(frame,accounts):
    required=set(KEY+['gross_energy_MJ','digestible_energy_MJ','external_weight_kg_days',
        'animal_days','physical_parent_heads','coverage','source_id','source_locator',
        'source_sha256','reference_year','independent_output_checks_passed','intake_upper_bound_status'])
    if not required<=set(frame):raise ValueError('Whole-herd energy ledger lacks scope, checks or source fields')
    f=frame.copy();f.M49_Country_Code=f.M49_Country_Code.map(normalize_m49)
    if f.duplicated(KEY).any():raise ValueError('Duplicate whole-herd energy budget')
    if not f.species.isin(['Goats','Sheep']).all():raise ValueError('Explicit external-feed ledger supports sheep/goats only')
    if not f.coverage.eq('whole_external_feed').all() or not f.reference_year.eq(2020).all():
        raise ValueError('Energy ledger must identify the complete 2020 external-feed herd boundary')
    for field in ['source_id','source_locator']:
        if f[field].isna().any() or f[field].astype(str).str.strip().eq('').any():raise ValueError('Energy ledger requires source evidence')
    if not f.source_sha256.astype(str).map(lambda x:bool(re.fullmatch('[0-9a-f]{64}',x))).all():
        raise ValueError('Energy ledger requires a source hash')
    numeric=['diet_energy_DI','gross_energy_MJ','digestible_energy_MJ','external_weight_kg_days','animal_days','physical_parent_heads']
    values=f[numeric].to_numpy(float)
    if not np.isfinite(values).all() or (values<=0).any() or not f.diet_energy_DI.between(.4,.85).all():
        raise ValueError('Invalid whole-herd physical energy values')
    if not np.allclose(f.digestible_energy_MJ,f.diet_energy_DI*f.gross_energy_MJ,rtol=1e-10,atol=1e-3):
        raise ValueError('Gross and digestible energy do not use the same diet-quality scenario')
    if not f.independent_output_checks_passed.isin([True,False]).all():
        raise ValueError('Independent activity checks must be explicit, never missing')
    for (code,species),g in f.groupby(['M49_Country_Code','species']):
        a=accounts[accounts.M49_Country_Code.map(normalize_m49).eq(code)&accounts.species.eq(species)]
        heads=pd.to_numeric(a.parent_stock2020,errors='coerce').dropna().unique()
        if len(heads)!=1 or heads[0]<=0 or not np.allclose(g.physical_parent_heads,heads[0],rtol=1e-10,atol=1e-5):
            raise ValueError('Whole-herd energy must retain the same observed physical species total')
        # Total animal-days include suckling animals, even where maternal milk
        # is removed from the external-feed energy demand to prevent doublecount.
        if not np.allclose(g.animal_days,g.physical_parent_heads*365.,rtol=1e-10,atol=1e-3):
            raise ValueError('Whole-herd annual animal-days do not close to the physical population')
    return f


def energy_budget_for(frame,country,species,quality):
    herd=frame[frame.M49_Country_Code.eq(normalize_m49(country))&frame.species.eq(species)]
    if herd.empty:return None
    row=herd[np.isclose(herd.diet_energy_DI,quality,rtol=0,atol=1e-12)]
    if len(row)!=1:raise ValueError('Named whole-herd energy ledger lacks the requested diet-quality scenario')
    return row.iloc[0].to_dict()


def energy_implied_mass_upper(gross_energy_MJ,material_gross_energies):
    """Redundant finite LP bound from energy identity, NOT voluntary intake.

    If each eligible basal feed supplies at least g MJ/kg, total DM cannot
    exceed required gross energy / g. No resource quantities enter this bound.
    """
    values=np.asarray(material_gross_energies,dtype=float)
    if not len(values) or not np.isfinite(values).all() or (values<=0).any():
        raise ValueError('Energy-derived mass bound requires positive known basal gross energies')
    if not np.isfinite(gross_energy_MJ) or gross_energy_MJ<=0:raise ValueError('Positive energy budget required')
    return float(gross_energy_MJ/values.min())
