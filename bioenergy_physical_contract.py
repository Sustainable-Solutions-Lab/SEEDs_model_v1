"""Physical quantity contracts shared by bioenergy conversion and diagnostics.

Primary energy is biomass lower-heating-value input. Final energy is the
converted output. A final conversion efficiency must never be applied a second
time to a target already expressed as primary biomass energy.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def normalize_energy_basis(value, *, default=None):
    """Normalize an explicit basis; a default is only for a declared legacy API."""
    if value is None or pd.isna(value) or isinstance(value,str) and not value.strip():
        if default is None:raise ValueError('Bioenergy energy_basis is missing')
        value=default
    if not isinstance(value,str) or value.strip().lower() not in {'primary','final'}:
        raise ValueError('Unsupported bioenergy energy_basis: '+str(value))
    return value.strip().lower()


def energy_basis_series(frame, *, default_basis='final'):
    """Absent legacy columns are final; an explicit missing/invalid field fails."""
    if 'energy_basis' not in frame:
        return pd.Series(normalize_energy_basis(default_basis),index=frame.index,name='energy_basis')
    return frame['energy_basis'].map(normalize_energy_basis)


def _numeric(frame,name):
    raw=frame[name]
    values=pd.to_numeric(raw,errors='coerce')
    provided=raw.notna()
    if (provided & (values.isna() | np.isinf(values))).any() or raw.map(lambda x:isinstance(x,(bool,np.bool_))).any():
        raise ValueError('Invalid nonfinite/nonnumeric bioenergy physical field: '+name)
    return values


def validate_physical_parameters(frame):
    """Reject invalid inputs before clipping; retain genuine unknowns as NaN.

    This checks physical validity, not data completeness. It creates no default
    fuel quality, storage capacity, or resource amount. Completeness remains the
    responsibility of the existing preparation/acceptance gates.
    """
    intervals={'conversion_efficiency':(0.,1.),'dry_matter_fraction':(0.,1.),
        'sustainable_fraction':(0.,1.),'share':(0.,1.),'lhv_gj_per_tdm':(0.,None),'upstream_primary_energy_gj_per_tdm':(0.,None)}
    for name,(lower,upper) in intervals.items():
        if name not in frame:continue
        value=_numeric(frame,name)
        if (value.lt(lower)|(value.gt(upper) if upper is not None else False)).any():
            raise ValueError('Out-of-range bioenergy physical parameter: '+name)
        if name in {'dry_matter_fraction','lhv_gj_per_tdm','upstream_primary_energy_gj_per_tdm'} and value.eq(0).any():
            raise ValueError('Bioenergy physical parameter must be positive: '+name)
    for name in ['energy_target_tj','feedstock_demand_t','feedstock_demand_tdm',
                 'resource_available_t','resource_available_tdm','competing_use_t','competing_use_tdm']:
        if name in frame and _numeric(frame,name).lt(0).any():
            raise ValueError('Negative bioenergy physical quantity: '+name)
    if 'energy_basis' in frame:energy_basis_series(frame)
    return frame


def usable_energy_gj_per_tdm(frame, *, default_basis='final'):
    """Return primary LHV or final LHV×efficiency with the original row index."""
    validate_physical_parameters(frame)
    basis=energy_basis_series(frame,default_basis=default_basis)
    if 'lhv_gj_per_tdm' not in frame:raise ValueError('Missing bioenergy LHV field')
    lhv=_numeric(frame,'lhv_gj_per_tdm')
    efficiency=(_numeric(frame,'conversion_efficiency') if 'conversion_efficiency' in frame
                else pd.Series(np.nan,index=frame.index))
    primary=lhv
    if 'upstream_primary_energy_gj_per_tdm' in frame:
        upstream=_numeric(frame,'upstream_primary_energy_gj_per_tdm')
        if (upstream.notna() & upstream.lt(lhv)).any():
            raise ValueError('Upstream primary energy cannot be smaller than product LHV')
        primary=upstream.combine_first(lhv)
    return primary.where(basis.eq('primary'),lhv*efficiency).rename('usable_energy_gj_per_tdm')


def validate_aggregation_energy_basis(frame, *, default_basis='final'):
    """No scenario-year total may sum primary and final TJ without conversion.

    Different years may legitimately use different observation conventions;
    historical final-energy observations and future primary-energy targets are
    therefore not forced into the same basis. A caller aggregating over years
    would still require its own explicit cross-year conversion.
    """
    basis=energy_basis_series(frame,default_basis=default_basis)
    group=[name for name in ('scenario','year') if name in frame]
    work=frame[group].copy();work['_basis']=basis
    if group:
        count=work.groupby(group,dropna=False)._basis.nunique()
        invalid=count[count.gt(1)]
        if not invalid.empty:
            raise ValueError('Mixed primary/final bioenergy in a scenario-year requires explicit energy conversion: '+str(invalid.index.tolist()[:5]))
    elif basis.nunique()>1:
        raise ValueError('Mixed primary/final bioenergy requires explicit energy conversion')
    return basis
