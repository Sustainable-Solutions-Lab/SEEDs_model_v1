"""Source-pinned annual BECCS accounting, not endogenous geological storage.

Snapshots are independent annual accounts. Neither a capture coefficient nor an
annual injection allowance establishes a cumulative multi-year storage model.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

VERSION='beccs_annual_accounting_v1'
KEYS=['scenario','M49_Country_Code','year','feedstock','carrier']
LEDGER_COLUMNS=[*KEYS,'storage_site_id','retention_horizon_years','carbon_potential_tco2',
    'captured_tco2','injected_tco2','retained_tco2','not_captured_tco2',
    'captured_not_injected_tco2','storage_loss_tco2','carbon_closure_residual_tco2',
    'energy_before_capture_tj','energy_penalty_tj','energy_delivered_tj',
    'energy_supply_boundary','external_energy_import_tj','fossil_displacement_energy_tj',
    'energy_penalty_emissions_ktco2e','source_id','source_locator','source_sha256',
    'annual_injection_capacity_tco2','available_storage_capacity_tco2','shared_site_injection_tco2']


def _finite(value,name,lower=0.,upper=None):
    if isinstance(value,bool):raise ValueError('Invalid BECCS '+name)
    try:value=float(value)
    except (TypeError,ValueError):raise ValueError('Missing numeric BECCS '+name)
    if not math.isfinite(value) or value<lower or upper is not None and value>upper:
        raise ValueError('Invalid BECCS '+name)
    return value


def _source(record,base,identities):
    if record.get('source_review_status')!='reviewed_source_backed':
        raise ValueError('BECCS parameters require a reviewed source contract')
    if any(not isinstance(record.get(k),str) or not record[k].strip()
           for k in ('source_id','source_locator','source_path','source_sha256')):
        raise ValueError('Missing BECCS source provenance')
    path=(base/record['source_path']).resolve()
    if not path.is_file():raise ValueError('Missing BECCS source file: '+str(path))
    actual=hashlib.sha256(path.read_bytes()).hexdigest()
    if actual!=record['source_sha256']:raise ValueError('BECCS source content differs from declared pin')
    identities[str(path)]=actual


def _key(record):
    from pasture_luc_accounts import normalize_m49
    year=_finite(record.get('year'),'year',1.)
    if int(year)!=year:raise ValueError('BECCS year must be an integer')
    names=[str(record.get(c,'')).strip() for c in ('scenario','feedstock','carrier')]
    if not all(names):raise ValueError('BECCS allocation requires scenario/feedstock/carrier')
    return names[0],normalize_m49(record.get('M49_Country_Code')),int(year),names[1],names[2]


def load_storage_contract(path):
    if not path:return {},{},{}
    p=Path(path).resolve();raw=p.read_bytes();data=json.loads(raw)
    if data.get('version')!=VERSION or data.get('accounting_period')!='independent_annual_snapshots':
        raise ValueError('Unsupported BECCS contract version or time-accounting boundary')
    identities={str(p):hashlib.sha256(raw).hexdigest()};sites={};allocations={}
    for row in data.get('sites',[]):
        _source(row,p.parent,identities)
        year=_finite(row.get('year'),'site year',1.)
        if int(year)!=year:raise ValueError('BECCS site year must be an integer')
        key=(str(row.get('storage_site_id','')).strip(),int(year))
        if not key[0] or key in sites:raise ValueError('Duplicate or absent BECCS site/year')
        if row.get('capacity_unit')!='tCO2' or row.get('injection_rate_unit')!='tCO2/year':
            raise ValueError('BECCS storage capacity units must be explicit')
        for name in ('annual_injection_capacity_tco2','available_storage_capacity_tco2'):
            _finite(row.get(name),name)
        sites[key]=dict(row)
    for row in data.get('allocations',[]):
        _source(row,p.parent,identities);key=_key(row)
        if key in allocations:raise ValueError('Duplicate BECCS activity allocation')
        if row.get('energy_penalty_unit')!='GJ/tCO2_captured' or row.get('energy_emission_factor_unit')!='kgCO2e/GJ':
            raise ValueError('BECCS capture/transport/storage energy units must be explicit')
        for name in ('biogenic_carbon_fraction','injected_fraction','storage_retention_fraction'):
            _finite(row.get(name),name,0.,1.)
        horizon=_finite(row.get('retention_horizon_years'),'retention horizon years',1.)
        if int(horizon)!=horizon:raise ValueError('BECCS retention horizon must be integral years')
        if row.get('energy_scope')!='capture_transport_injection':
            raise ValueError('BECCS energy scope must cover capture, transport and injection')
        penalty=_finite(row.get('energy_penalty_gj_per_tco2_captured'),'energy penalty')
        if penalty<=0:raise ValueError('Positive BECCS capture requires an explicit positive energy penalty')
        energy_ef=_finite(row.get('energy_emission_factor_kgco2e_per_gj'),'energy emission factor')
        if row.get('energy_accounting_basis')!='final':
            raise ValueError('BECCS energy accounting currently requires explicit final energy basis')
        boundary=row.get('energy_supply_boundary')
        if boundary not in {'on_site_biomass_diversion','external_energy_import'}:
            raise ValueError('BECCS energy supply boundary must be explicit')
        if boundary=='on_site_biomass_diversion' and energy_ef!=0.:
            raise ValueError('On-site diversion requires explicit zero additional energy emissions; mixed energy sources require separate accounting')
        site=(str(row.get('storage_site_id','')),key[2])
        if site not in sites:raise ValueError('BECCS allocation has no dated storage site capacity')
        allocations[key]=dict(row)
    return sites,allocations,identities


def apply_annual_beccs_accounting(detail,contract_path=None):
    """Return activity details and a carbon/energy ledger; never infer storage.

    Positive capture without a matched contract remains visible as gross capture
    potential and unassessed storage. All capture energy is charged even if only
    part of the captured stream is injected. Shared site capacities sum across
    all feedstocks/carriers before any removal can be called source-backed.
    """
    work=detail.copy().reset_index(drop=True);sites,allocations,identity=load_storage_contract(contract_path)
    if work.empty:return work,pd.DataFrame(columns=LEDGER_COLUMNS),identity
    dry=pd.to_numeric(work['feasible_feedstock_demand_tdm'],errors='coerce').combine_first(
        pd.to_numeric(work['feedstock_demand_tdm'],errors='coerce'))
    gross_energy=pd.to_numeric(work['feasible_energy_supplied_tj'],errors='coerce').combine_first(
        pd.to_numeric(work['energy_supplied_tj'],errors='coerce'))
    ef=pd.to_numeric(work['beccs_capture_kgco2_per_tdm'],errors='coerce')
    positive=dry.gt(0)
    if (np.isinf(dry) | dry.lt(0) | (dry.isna() & ef.gt(0))).any():
        raise ValueError('Invalid BECCS biomass activity')
    if (positive & (np.isinf(ef) | ef.lt(0))).any():raise ValueError('Invalid BECCS gross capture coefficient')
    work['beccs_gross_capture_ktco2']=dry*ef/1e6
    work['beccs_geological_removal_ktco2']=np.where(ef.eq(0),0.,np.nan)
    work['beccs_capture_energy_penalty_tj']=np.where(ef.eq(0),0.,np.nan)
    work['beccs_capture_energy_emissions_ktco2e']=np.where(ef.eq(0),0.,np.nan)
    work['beccs_storage_status']=np.where(ef.eq(0),'explicit_zero_capture',np.where(
        ef.isna(),'unknown_capture_factor','missing_storage_contract'))
    work['energy_before_capture_tj']=gross_energy
    work['fossil_displacement_energy_tj']=gross_energy
    work['beccs_energy_supply_boundary']=np.where(ef.eq(0),'explicit_zero_capture','unassessed')
    work['beccs_external_energy_import_tj']=np.where(ef.eq(0),0.,np.nan)
    work['unmet_energy_before_capture_tj']=pd.to_numeric(work.get('unmet_energy_tj',pd.Series(np.nan,index=work.index)),errors='coerce')
    rows=[]
    for index,row in work.iterrows():
        if not positive.loc[index] or not ef.loc[index]>0:continue
        key=_key(row);allocation=allocations.get(key)
        if allocation is None:continue
        if str(row.get('energy_basis','')).strip().lower()!='final':
            raise ValueError('Positive BECCS capture requires final activity energy; primary energy needs source-backed conversion first')
        captured=_finite(dry.loc[index]*ef.loc[index]/1000.,'captured CO2')
        potential=_finite(float(dry.loc[index])*float(allocation['biogenic_carbon_fraction'])*44./12.,'biogenic carbon input')
        if pd.notna(row.get('joint_process_input_carbon_t',np.nan)):
            joint_input=_finite(row['joint_process_input_carbon_t'],'joint process carbon input')*44./12.
            if not math.isclose(joint_input,potential,rel_tol=1e-9,abs_tol=1e-6):
                raise ValueError('BECCS and joint coproduct contracts disagree on input carbon')
            potential=_finite(row['joint_process_remaining_carbon_t'],'carbon remaining after coproduct allocation')*44./12.
        tolerance=1e-6+1e-9*max(captured,potential,1.)
        if captured>potential+tolerance:raise ValueError('BECCS capture exceeds biogenic carbon input')
        injected=captured*float(allocation['injected_fraction'])
        retained=injected*float(allocation['storage_retention_fraction'])
        penalty=_finite(captured*float(allocation['energy_penalty_gj_per_tco2_captured'])/1000.,'capture energy')
        energy=_finite(gross_energy.loc[index],'gross delivered energy')
        if penalty>energy+1e-9:raise ValueError('BECCS capture energy exceeds gross supplied energy')
        penalty_emissions=_finite(penalty*1000.*float(allocation['energy_emission_factor_kgco2e_per_gj'])/1e6,'capture energy emissions')
        work.at[index,'beccs_geological_removal_ktco2']=retained/1000.
        work.at[index,'beccs_capture_energy_penalty_tj']=penalty
        work.at[index,'beccs_capture_energy_emissions_ktco2e']=penalty_emissions
        work.at[index,'beccs_storage_status']='source_pinned_annual_storage_account'
        boundary=allocation['energy_supply_boundary']
        external_energy=penalty if boundary=='external_energy_import' else 0.
        displacement_energy=energy if boundary=='external_energy_import' else energy-penalty
        work.at[index,'beccs_energy_supply_boundary']=boundary
        work.at[index,'beccs_external_energy_import_tj']=external_energy
        work.at[index,'fossil_displacement_energy_tj']=displacement_energy
        for field in ('energy_supplied_tj','feasible_energy_supplied_tj'):
            work.at[index,field]=energy-penalty
        target=pd.to_numeric(pd.Series([row.get('energy_target_tj')]),errors='coerce').iloc[0]
        if np.isfinite(target):
            work.at[index,'energy_gap_tj']=target-(energy-penalty)
            work.at[index,'unmet_energy_tj']=max(0.,target-(energy-penalty))
        rows.append(dict(zip(KEYS,key),storage_site_id=allocation['storage_site_id'],
            retention_horizon_years=allocation['retention_horizon_years'],
            carbon_potential_tco2=potential,captured_tco2=captured,injected_tco2=injected,
            retained_tco2=retained,not_captured_tco2=potential-captured,
            captured_not_injected_tco2=captured-injected,storage_loss_tco2=injected-retained,
            carbon_closure_residual_tco2=potential-((potential-captured)+(captured-injected)+(injected-retained)+retained),
            energy_before_capture_tj=energy,energy_penalty_tj=penalty,energy_delivered_tj=energy-penalty,
            energy_supply_boundary=boundary,external_energy_import_tj=external_energy,
            fossil_displacement_energy_tj=displacement_energy,energy_penalty_emissions_ktco2e=penalty_emissions,
            source_id=allocation['source_id'],source_locator=allocation['source_locator'],source_sha256=allocation['source_sha256']))
    ledger=pd.DataFrame(rows,columns=LEDGER_COLUMNS)
    if not ledger.empty:
        for key,group in ledger.groupby(['scenario','storage_site_id','year']):
            site=sites[key[1],int(key[2])];injected=_finite(group.injected_tco2.sum(),'shared injection')
            for field in ('annual_injection_capacity_tco2','available_storage_capacity_tco2'):
                capacity=float(site[field])
                if injected>capacity+1e-6+1e-9*max(capacity,1.):
                    raise ValueError('BECCS shared storage capacity exceeded: '+str(key)+' '+field)
            mask=ledger.index.isin(group.index)
            for field in ('annual_injection_capacity_tco2','available_storage_capacity_tco2'):
                ledger.loc[mask,field]=float(site[field])
            ledger.loc[mask,'shared_site_injection_tco2']=injected
    return work,ledger,identity


def storage_contract_signature(path):
    """Hash the contract and every pinned parameter source, rereading each time."""
    if not path:
        return None
    _, _, identity = load_storage_contract(path)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
