
"""Physical primary wood and industrial co-product accounting for BIO.

Roundwood continues in its independent own-price market. The energy target
replaces the historical fuel-use fraction of ordinary demand; it is not added
on top of the same fuelwood again. Charcoal consumes upstream wood once.
Black liquor comes from industrial processing, not an extra primary harvest.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import pandas as pd
from pasture_luc_accounts import normalize_m49
from response_excluded import IndependentDemandPartition

WOOD='fuelwood_forest_biomass'
CHAR='charcoal_woody_biomass'
LIQUOR='black_liquor_forest_industrial_residue'
SOLID='solid_wood_processing_residue'

@dataclass(frozen=True)
class WoodSupplyContract:
    sha256: str
    charcoal_wood_input_tdm_per_tdm: float
    black_liquor_tds_per_t_pulp: float
    rows: dict
    primary_wood_lhv_gj_per_tdm: float
    fixed_residue_targets: bool = False

def wood_supply_signature(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None

def load_wood_supply_contract(path):
    raw=Path(path).read_bytes();data=json.loads(raw)
    if data.get('schema') not in {'bioenergy_wood_supply_v2','bioenergy_wood_supply_sci_v1'}:raise ValueError('Unsupported wood supply contract')
    charcoal=float(data['charcoal_wood_input_tdm_per_tdm'])
    liquor=float(data['black_liquor_tds_per_t_pulp'])
    if not math.isfinite(charcoal) or charcoal<1 or not math.isfinite(liquor) or liquor<=0:
        raise ValueError('Invalid sourced wood conversion factors')
    wood_lhv=float(data['primary_wood_lhv_gj_per_tdm'])
    if not math.isfinite(wood_lhv) or wood_lhv<=0:raise ValueError('Invalid sourced primary wood LHV')
    rows={}
    for original in data['rows']:
        r=dict(original);c=normalize_m49(r['country'])
        for n in ('ordinary_demand_fraction','chemical_pulp_t_per_industrial_tdm'):r[n]=float(r[n])
        if (not c or c in rows or not r['source'] or not r['basis']
            or not math.isfinite(r['ordinary_demand_fraction']) or not 0<=r['ordinary_demand_fraction']<=1
            or not math.isfinite(r['chemical_pulp_t_per_industrial_tdm']) or r['chemical_pulp_t_per_industrial_tdm']<0):
            raise ValueError('Invalid country wood supply contract: '+str(original))
        solid = r.get("solid_residue_tdm_per_industrial_tdm")
        if solid is not None and (not math.isfinite(solid) or not 0 <= solid <= 1):
            raise ValueError("Invalid solid wood residue coefficient for "+c)
        rows[c]=r
    return WoodSupplyContract(hashlib.sha256(raw).hexdigest(),charcoal,liquor,rows,wood_lhv,data["schema"]=="bioenergy_wood_supply_sci_v1")

def prepare_wood_energy_quantities(detail,contract):
    """Keep primary targets upstream of charcoal conversion, not at its product.

    Product LHV stays unchanged. The separately named upstream coefficient
    records primary wood energy per dry tonne of charcoal. Final targets
    instead use product LHV and downstream efficiency as before.
    """
    from bioenergy_physical_contract import usable_energy_gj_per_tdm
    out=detail.copy();mask=out.feedstock.eq(CHAR)
    out.loc[mask,'upstream_primary_energy_gj_per_tdm']=(contract.charcoal_wood_input_tdm_per_tdm
                                                       *contract.primary_wood_lhv_gj_per_tdm)
    energy_per_mass=usable_energy_gj_per_tdm(out)
    original=out.loc[mask,'feedstock_demand_tdm'].copy()
    out.loc[mask,'feedstock_demand_tdm']=out.loc[mask,'energy_target_tj']*1000./energy_per_mass[mask]
    out.loc[mask,'feedstock_demand_t']=out.loc[mask,'feedstock_demand_tdm']/out.loc[mask,'dry_matter_fraction']
    out.loc[mask,'energy_supplied_tj']=out.loc[mask,'feedstock_demand_tdm']*energy_per_mass[mask]/1000.
    out.loc[mask,'energy_gap_tj']=out.loc[mask,'energy_target_tj']-out.loc[mask,'energy_supplied_tj']
    audit=out.loc[mask,['M49_Country_Code','year','energy_basis','energy_target_tj',
                         'lhv_gj_per_tdm','upstream_primary_energy_gj_per_tdm']].copy()
    audit['old_charcoal_product_tdm']=original
    audit['charcoal_product_tdm']=out.loc[mask,'feedstock_demand_tdm']
    audit['primary_wood_input_tdm']=audit.charcoal_product_tdm*contract.charcoal_wood_input_tdm_per_tdm
    audit['primary_energy_input_tj']=audit.primary_wood_input_tdm*contract.primary_wood_lhv_gj_per_tdm/1000.
    audit['charcoal_product_energy_tj']=audit.charcoal_product_tdm*audit.lhv_gj_per_tdm/1000.
    audit['charcoal_conversion_loss_tj']=audit.primary_energy_input_tj-audit.charcoal_product_energy_tj
    audit['contract_sha256']=contract.sha256
    return out,audit


def wood_demand_partitions(detail,contract,*,year,material_replacement=None):
    target=detail[detail.year.eq(year)&detail.feedstock.isin([WOOD,CHAR,LIQUOR,SOLID])]
    grouped=target.groupby(['M49_Country_Code','feedstock']).feedstock_demand_tdm.sum()
    if not set(target.M49_Country_Code)<=set(contract.rows):raise ValueError('Wood source contract misses energy countries')
    partitions={};rows=[]
    for c,r in contract.rows.items():
        direct=float(grouped.get((c,WOOD),0.));charcoal=float(grouped.get((c,CHAR),0.))
        wood=direct+charcoal*contract.charcoal_wood_input_tdm_per_tdm
        replacement = (material_replacement or {}).get(c,0.)
        partitions[c,'Roundwood',year]=IndependentDemandPartition(r['ordinary_demand_fraction'],wood+replacement,r['source'])
        rows.append(dict(country=c,year=year,direct_wood_tdm=direct,charcoal_product_tdm=charcoal,
            charcoal_primary_input_tdm=charcoal*contract.charcoal_wood_input_tdm_per_tdm,
            charcoal_conversion_loss_tdm=charcoal*(contract.charcoal_wood_input_tdm_per_tdm-1),
            primary_energy_wood_tdm=wood,material_replacement_tdm=replacement,
            solid_residue_target_tdm=float(grouped.get((c,SOLID),0.)),black_liquor_target_tds=float(grouped.get((c,LIQUOR),0.)),
            ordinary_demand_fraction=r['ordinary_demand_fraction'],source=r['source'],basis=r['basis']))
    return partitions,pd.DataFrame(rows)

def audit_wood_supply(energy_inputs,contract,production,demand,*,year):
    rows=[]
    for r in energy_inputs.itertuples(index=False):
        key=(r.country,'Roundwood',year)
        if key not in production or key not in demand:
            if r.primary_energy_wood_tdm or r.black_liquor_target_tds or r.solid_residue_target_tdm:
                raise ValueError('Positive BIO wood demand has no independent market account: '+str(key))
            continue
        q=float(production[key]);d=float(demand[key]);ordinary=d-r.primary_energy_wood_tdm-r.material_replacement_tdm
        tolerance=1e-5+1e-9*max(q,d,1.)
        pulp=ordinary*contract.rows[r.country]['chemical_pulp_t_per_industrial_tdm']
        liquor=pulp*contract.black_liquor_tds_per_t_pulp
        solid_rate=contract.rows[r.country].get("solid_residue_tdm_per_industrial_tdm")
        solid=max(0.,ordinary)*solid_rate if solid_rate is not None else float("nan")
        if r.solid_residue_target_tdm>0 and solid_rate is None:
            raise ValueError("Missing solid wood residue evidence for "+r.country)
        rows.append(dict(country=r.country,year=year,roundwood_production_tdm=q,
            material_replacement_tdm=r.material_replacement_tdm,solid_residue_available_tdm=solid,
            solid_residue_target_tdm=r.solid_residue_target_tdm,
            solid_residue_gap_tdm=max(0.,r.solid_residue_target_tdm-solid) if solid_rate is not None else float("nan"),
            ordinary_industrial_demand_tdm=ordinary,energy_primary_wood_tdm=r.primary_energy_wood_tdm,
            net_import_tdm=d-q,charcoal_conversion_loss_tdm=r.charcoal_conversion_loss_tdm,
            chemical_pulp_t=pulp,black_liquor_available_tds=liquor,black_liquor_demand_tds=r.black_liquor_target_tds,
            black_liquor_gap_tds=max(0.,r.black_liquor_target_tds-liquor),
            primary_mass_residual_tdm=q+(d-q)-ordinary-r.primary_energy_wood_tdm-r.material_replacement_tdm,
            contract_sha256=contract.sha256,
            passed=min(q,ordinary)>=-tolerance and (contract.fixed_residue_targets or r.black_liquor_target_tds<=liquor+tolerance)))
    frame=pd.DataFrame(rows)
    net=float(frame.net_import_tdm.sum());total=float(frame.roundwood_production_tdm.sum())
    if abs(net)>1e-3+1e-6*max(total,1.):raise ValueError('Independent wood trade fails global mass balance')
    return frame


def clear_physical_wood_supply(detail,contract,predictor,*,year,output_dir=None):
    """Clear independent wood demand with activity-bounded black-liquor use.

    AR6 fixes the country's combined wood-chain energy, not the historical
    black-liquor share. A shortfall of that process co-product is replaced by
    primary wood within the same energy total; no extra pulp is manufactured
    just to make black liquor. The original fuel-mix target remains in audit.
    """
    from bioenergy_physical_contract import usable_energy_gj_per_tdm
    original=detail.copy();current=original.copy();iterations=[]
    destination=Path(output_dir) if output_dir else None
    if destination:destination.mkdir(parents=True,exist_ok=True)
    if contract.fixed_residue_targets:
        # A diverted solid byproduct may already have a material customer. Backfill
        # each served tonne once; replacement is excluded from co-product generation.
        served = {}
        for step in range(40):
            partitions, inputs = wood_demand_partitions(original,contract,year=year,material_replacement=served)
            solved = predictor(partitions)
            ledger = audit_wood_supply(inputs,contract,solved['Qs'],solved['Qd'],year=year)
            allocated = ledger[["solid_residue_target_tdm","solid_residue_available_tdm"]].min(axis=1)
            updated = dict(zip(ledger.country,allocated))
            error = max((abs(v-served.get(c,0.))/max(1.,v) for c,v in updated.items()),default=0.)
            iterations.append(dict(iteration=step,maximum_relative_change=error))
            if destination:
                ledger.to_csv(destination/'wood_physical_last_ledger.csv',index=False)
            if error <= 1e-9 and ledger.passed.all():
                audit = ledger[["country","year","solid_residue_target_tdm","solid_residue_available_tdm",
                                "solid_residue_gap_tdm","black_liquor_demand_tds","black_liquor_available_tds",
                                "black_liquor_gap_tds","material_replacement_tdm"]].copy()
                return dict(prediction=solved,detail=original,ledger=ledger,allocation_audit=audit,
                            iterations=pd.DataFrame(iterations))
            served = updated
        raise ValueError("SCI industrial wood and material replacement failed to clear: "+str(destination))
    for step in range(40):
        partitions,inputs=wood_demand_partitions(current,contract,year=year)
        solved=predictor(partitions)
        ledger=audit_wood_supply(inputs,contract,solved['Qs'],solved['Qd'],year=year)
        available=ledger.set_index('country').black_liquor_available_tds.to_dict()
        updated=original.copy();changes=[]
        target=original[original.year.eq(year)&original.feedstock.eq(LIQUOR)]
        for country,rows in target.groupby('M49_Country_Code',sort=False):
            required=float(rows.feedstock_demand_tdm.sum())
            if required<=0.:continue
            keep=min(1.,max(0.,float(available.get(country,0.)))/required)
            displaced=float(rows.energy_target_tj.sum())*(1.-keep)
            updated.loc[rows.index,'energy_target_tj']=rows.energy_target_tj*keep
            updated.loc[rows.index,'feedstock_demand_tdm']=rows.feedstock_demand_tdm*keep
            updated.loc[rows.index,'feedstock_demand_t']=rows.feedstock_demand_t*keep
            wood=updated.year.eq(year)&updated.M49_Country_Code.eq(country)&updated.feedstock.eq(WOOD)
            if displaced>0.:
                if not wood.any():raise ValueError('No sourced primary-wood route for physical co-product shortfall: '+country)
                weights=original.loc[wood,'energy_target_tj']
                weights=weights/weights.sum() if weights.sum()>0. else weights*0.+1./len(weights)
                updated.loc[wood,'energy_target_tj']=original.loc[wood,'energy_target_tj']+displaced*weights
                energy_per_mass=usable_energy_gj_per_tdm(updated.loc[wood])
                updated.loc[wood,'feedstock_demand_tdm']=updated.loc[wood,'energy_target_tj']*1000./energy_per_mass
                updated.loc[wood,'feedstock_demand_t']=updated.loc[wood,'feedstock_demand_tdm']/updated.loc[wood,'dry_matter_fraction']
            changes.append(dict(country=country,year=year,original_black_liquor_tds=required,
                physical_black_liquor_available_tds=float(available.get(country,0.)),
                allocated_black_liquor_tds=required*keep,replaced_by_primary_wood_tj=displaced,
                original_country_wood_chain_tj=float(original[original.year.eq(year)&original.M49_Country_Code.eq(country)&original.feedstock.isin([WOOD,CHAR,LIQUOR,SOLID])].energy_target_tj.sum())))
        next_partitions,_=wood_demand_partitions(updated,contract,year=year)
        error=max((abs(next_partitions[k].fixed_quantity_t-v.fixed_quantity_t)/max(1.,v.fixed_quantity_t)
                   for k,v in partitions.items()),default=0.)
        iterations.append(dict(iteration=step,maximum_relative_wood_demand_change=error,
                               price=float(solved['Pc']['Roundwood',year])))
        if destination:
            pd.DataFrame(iterations).to_csv(destination/'wood_physical_iterations.csv',index=False)
            ledger.to_csv(destination/'wood_physical_last_ledger.csv',index=False)
        if error<=1e-12 and ledger.passed.all():
            original_totals=original.groupby(['M49_Country_Code','year']).energy_target_tj.sum()
            current_totals=current.groupby(['M49_Country_Code','year']).energy_target_tj.sum()
            if ((current_totals-original_totals).abs()>1e-7+1e-10*original_totals.abs()).any():
                raise ValueError('Physical wood allocation changed the country energy target')
            current['energy_supplied_tj']=current.feedstock_demand_tdm*usable_energy_gj_per_tdm(current)/1000.
            current['energy_gap_tj']=current.energy_target_tj-current.energy_supplied_tj
            return dict(prediction=solved,detail=current,ledger=ledger,
                        allocation_audit=pd.DataFrame(changes),iterations=pd.DataFrame(iterations))
        current=updated
    raise ValueError('Physical wood co-product allocation did not converge within 40 steps; last ledger retained at '+str(destination))

def finalize_physical_wood_bundle(bundle,solved,*,beccs_contract_path=None):
    """Refresh only verified wood-chain quantities before full BIO assessment."""
    from S3_3_bioenergy import _energy_balance,_resource_balance,_target_feasibility,_emissions_handoff
    if not solved.get('bioenergy_wood_validation',{}).get('passed'):
        raise ValueError('Physical wood postprocessing requires a verified independent market')
    physical=pd.DataFrame(solved['bioenergy_wood_ledger'])
    if physical.empty or not physical.passed.eq(True).all():raise ValueError('Unverified physical wood ledger')
    updated=pd.DataFrame(solved['bioenergy_wood_detail'])
    current=bundle.scenario_detail
    mask=current.feedstock.isin([WOOD,CHAR,LIQUOR,SOLID])
    wood=updated[updated.feedstock.isin([WOOD,CHAR,LIQUOR,SOLID])].copy()
    keys=['M49_Country_Code','year','feedstock','carrier']
    if current[mask].duplicated(keys).any() or wood.duplicated(keys).any():
        raise ValueError('Ambiguous physical wood activity rows')
    original_totals=current.groupby(['M49_Country_Code','year']).energy_target_tj.sum()
    ledger=physical.set_index(['country','year'])
    for key,rows in wood.groupby(['M49_Country_Code','year','feedstock'],sort=False):
        r,t,j=key;account=ledger.loc[(r,t)];amount=float(rows.feedstock_demand_tdm.sum())
        available=(float(account.black_liquor_available_tds) if j==LIQUOR else
                   float(account.solid_residue_available_tdm) if j==SOLID else amount)
        keep=min(1.,available/amount) if amount>0 else 1.
        wood.loc[rows.index,'resource_available_tdm']=available
        wood.loc[rows.index,'resource_available_t']=available/rows.dry_matter_fraction
        wood.loc[rows.index,'sustainable_fraction']=1.
        wood.loc[rows.index,'competing_use_tdm']=0.
        wood.loc[rows.index,'competing_use_t']=0.
        wood.loc[rows.index,'sustainable_supply_tdm']=available
        wood.loc[rows.index,'feasible_feedstock_demand_tdm']=rows.feedstock_demand_tdm*keep
        wood.loc[rows.index,'feasible_feedstock_demand_t']=rows.feedstock_demand_t*keep
        wood.loc[rows.index,'feasible_energy_supplied_tj']=rows.energy_supplied_tj*keep
        wood.loc[rows.index,'resource_gap_t']=rows.feedstock_demand_t*(1-keep)
        wood.loc[rows.index,'resource_gap_tdm']=rows.feedstock_demand_tdm*(1-keep)
        wood.loc[rows.index,'unmet_energy_tj']=rows.energy_target_tj*(1-keep)
        wood.loc[rows.index,'energy_supplied_tj']=rows.energy_target_tj*keep
        wood.loc[rows.index,'energy_gap_tj']=rows.energy_target_tj*(1-keep)
        wood.loc[rows.index,'resource_use_ratio']=amount/available if available>0. else 0.
        wood.loc[rows.index,'resource_status']='resource_overdraw' if keep<1-1e-10 else 'within_verified_independent_wood_allocation'
        wood.loc[rows.index,'solver_supply_control']='independent_wood_verified'
    detail=pd.concat([current[~mask],wood],ignore_index=True)
    totals=detail.groupby(['M49_Country_Code','year']).energy_target_tj.sum()
    if ((totals-original_totals).abs()>1e-7+1e-10*original_totals.abs()).any():
        raise ValueError('Physical wood finalization changed country energy totals')
    from bioenergy_carbon_accounting import apply_annual_beccs_accounting
    detail,storage,identity=apply_annual_beccs_accounting(detail,beccs_contract_path)
    bundle.beccs_storage_audit=storage
    bundle.beccs_source_identity=identity
    bundle.scenario_detail=detail
    bundle.energy_balance=_energy_balance(detail)
    bundle.resource_balance=_resource_balance(detail)
    bundle.target_feasibility=_target_feasibility(detail)
    bundle.emissions_handoff=_emissions_handoff(detail)
    bundle.wood_physical_ledger=physical
    bundle.wood_allocation_audit=pd.DataFrame(solved['bioenergy_wood_allocation'])
