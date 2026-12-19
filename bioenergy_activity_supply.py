"""Conservative noncrop supply from observed energy use and current activity.

Known gross residue generation is not wholly available. The observed historical
energy-use share is held fixed; other uses retain the complementary share.
For processing residues, actual feed and other-residue energy are also reserved.
National AR6 other-biomass totals are preserved through explicit primary-wood
replacement, which must subsequently clear the independent physical wood market.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import pandas as pd
from pasture_luc_accounts import normalize_m49

ANIMAL = 'animal_waste_biogas'
WASTE = 'biogas_waste_feedstock'
WOOD = 'fuelwood_forest_biomass'
MIXED = 'mixed_crop_residue'

@dataclass(frozen=True)
class ActivitySupplyContract:
    sha256: str
    rows: dict

def activity_supply_signature(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None

def load_activity_supply_contract(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if data.get('schema') != 'bioenergy_activity_supply_v1':
        raise ValueError('Unsupported noncrop activity source contract')
    rows = {}
    for original in data['rows']:
        row = dict(original)
        country = normalize_m49(row['country'])
        key = country, row['feedstock']
        if not country or key in rows or key[1] not in {ANIMAL, WASTE} or not row['source'] or not row['basis']:
            raise ValueError('Invalid noncrop source identity: ' + str(key))
        for field in ('historical_energy_tdm', 'reference_gross_tdm'):
            row[field] = float(row[field])
            if not math.isfinite(row[field]) or row[field] < 0:
                raise ValueError('Invalid noncrop reference amount: ' + str(key))
        components = []
        for component in row['components']:
            c = dict(component)
            c['gross_tdm'] = float(c['gross_tdm'])
            if not c['source'] or not math.isfinite(c['gross_tdm']) or c['gross_tdm'] < 0:
                raise ValueError('Invalid noncrop component: ' + str(key))
            activities = []
            for activity in c['activities']:
                activity = dict(activity)
                for field in ('reference_quantity_t', 'weight'):
                    activity[field] = float(activity[field])
                if (not activity['commodity'] or not math.isfinite(activity['reference_quantity_t'])
                    or activity['reference_quantity_t'] <= 0 or not math.isfinite(activity['weight'])
                    or not 0 < activity['weight'] <= 1):
                    raise ValueError('Invalid noncrop activity mapping: ' + str(key))
                activities.append(activity)
            if activities and not math.isclose(sum(x['weight'] for x in activities), 1., abs_tol=1e-10):
                raise ValueError('Noncrop component activity weights do not sum to one')
            c['activities'] = tuple(activities)
            components.append(c)
        if not math.isclose(sum(c['gross_tdm'] for c in components), row['reference_gross_tdm'], rel_tol=1e-10, abs_tol=1e-6):
            raise ValueError('Noncrop components differ from the reference total: ' + str(key))
        if row['basis'] == 'observed_energy_fixed_no_gross_source':
            if components or row['reference_gross_tdm'] != 0:
                raise ValueError('Explicit fixed-use fallback cannot claim a gross source')
        elif row['basis'] != 'activity_scaled_observed_energy_share':
            raise ValueError('Unknown noncrop activity basis')
        row['components'] = tuple(components)
        rows[key] = row
    return ActivitySupplyContract(hashlib.sha256(raw).hexdigest(), rows)

def allocate_activity_supply(detail, contract, production, yield_multipliers, static_feed, *, fixed_residue_targets=False):
    """Use current activity once; no iterative optimization or extra food output."""
    from bioenergy_physical_contract import usable_energy_gj_per_tdm
    out = detail.copy()
    audit = []
    feed = {}
    for row in static_feed:
        key = row['country'], int(row['year'])
        feed[key] = feed.get(key, 0.) + float(row['feed_dm_kg']) / 1000.
    selected = detail[detail.feedstock.isin([ANIMAL, WASTE])]
    for (country, year, feedstock), group in selected.groupby(['M49_Country_Code', 'year', 'feedstock'], sort=False):
        source = contract.rows[country, feedstock]
        reference = source['reference_gross_tdm']
        gross = 0.
        for component in source['components']:
            ratio = 1.
            if component['activities']:
                ratio = 0.
                for activity in component['activities']:
                    key = country, activity['commodity'], int(year)
                    if key not in production:
                        raise ValueError('Missing current noncrop parent production: ' + str(key))
                    factor = float(production[key]) / activity['reference_quantity_t']
                    if component['stock_basis']:
                        factor /= yield_multipliers[key]
                    ratio += activity['weight'] * factor
            gross += component['gross_tdm'] * ratio
        observed = source['historical_energy_tdm']
        fraction = min(1., observed / reference) if reference > 0 else 0.
        predicted = gross * fraction
        reserve = gross * (1. - fraction)
        feed_use = feed.get((country, int(year)), 0.) if feedstock == WASTE else 0.
        other_energy = float(detail.loc[detail.M49_Country_Code.eq(country) & detail.year.eq(year)
                                       & detail.feedstock.eq(MIXED), 'feedstock_demand_tdm'].sum()) if feedstock == WASTE else 0.
        competing = max(reserve, feed_use + other_energy)
        available = max(0., gross - competing)
        fallback = source['basis'] == 'observed_energy_fixed_no_gross_source'
        if fallback:
            available = observed
        demand = float(group.feedstock_demand_tdm.sum())
        keep = min(1., available / demand) if demand > 0 else 1.
        displaced = float(group.energy_target_tj.sum()) * (1. - keep)
        if not fixed_residue_targets:
            out.loc[group.index, 'energy_target_tj'] = group.energy_target_tj * keep
            out.loc[group.index, 'feedstock_demand_tdm'] = group.feedstock_demand_tdm * keep
            out.loc[group.index, 'feedstock_demand_t'] = group.feedstock_demand_t * keep
        weights = group.feedstock_demand_tdm / demand if demand > 0 else group.feedstock_demand_tdm * 0. + 1. / len(group)
        out.loc[group.index, 'resource_available_tdm'] = weights * available
        out.loc[group.index, 'resource_available_t'] = weights * available / group.dry_matter_fraction
        out.loc[group.index, 'sustainable_fraction'] = 1.
        out.loc[group.index, ['competing_use_tdm','competing_use_t']] = 0.
        out.loc[group.index, 'sustainable_supply_tdm'] = weights * available
        out.loc[group.index, 'feasible_feedstock_demand_tdm'] = group.feedstock_demand_tdm * keep
        out.loc[group.index, 'feasible_feedstock_demand_t'] = group.feedstock_demand_t * keep
        out.loc[group.index, 'feasible_energy_supplied_tj'] = group.energy_target_tj * keep
        out.loc[group.index, ['resource_gap_t','resource_gap_tdm','unmet_energy_tj']] = 0.
        out.loc[group.index, 'resource_use_ratio'] = demand*keep/available if available>0. else 0.
        out.loc[group.index, 'resource_status'] = 'within_audited_activity_energy_allocation'
        out.loc[group.index, 'solver_supply_control'] = 'noncrop_activity_verified'
        wood = out.M49_Country_Code.eq(country) & out.year.eq(year) & out.feedstock.eq(WOOD)
        if not fixed_residue_targets and displaced > 0:
            if not wood.any():
                raise ValueError('Other-biomass energy has no sourced wood replacement route: ' + country)
            wood_weights = out.loc[wood, 'energy_target_tj']
            wood_weights = wood_weights / wood_weights.sum() if wood_weights.sum() > 0 else wood_weights * 0. + 1. / len(wood_weights)
            out.loc[wood, 'energy_target_tj'] += displaced * wood_weights
            out.loc[wood, 'feedstock_demand_tdm'] = out.loc[wood, 'energy_target_tj'] * 1000. / usable_energy_gj_per_tdm(out.loc[wood])
            out.loc[wood, 'feedstock_demand_t'] = out.loc[wood, 'feedstock_demand_tdm'] / out.loc[wood, 'dry_matter_fraction']
        if fixed_residue_targets:
            out.loc[group.index,'unmet_energy_tj'] = group.energy_target_tj*(1-keep)
            out.loc[group.index,'resource_gap_tdm'] = group.feedstock_demand_tdm*(1-keep)
            out.loc[group.index,'resource_gap_t'] = group.feedstock_demand_t*(1-keep)
            if keep<1-1e-10:
                out.loc[group.index,'resource_status'] = 'resource_overdraw'
        audit.append(dict(country=country, year=int(year), feedstock=feedstock,
            unmet_residue_energy_tj=displaced if fixed_residue_targets else 0.,
            reference_gross_tdm=reference, current_known_gross_tdm=gross,
            historical_energy_use_tdm=observed, historical_energy_share=fraction,
            activity_scaled_energy_share_tdm=predicted, reserved_other_uses_tdm=reserve,
            feed_reservation_tdm=feed_use, other_residue_energy_reservation_tdm=other_energy,
            energy_available_tdm=available, requested_energy_material_tdm=demand,
            allocated_energy_material_tdm=demand * keep, replaced_by_primary_wood_tj=0. if fixed_residue_targets else displaced,
            observed_use_fixed_fallback=fallback, reference_energy_exceeds_known_gross_tdm=max(0., observed-reference),
            competing_demands_exceed_known_subset_tdm=max(0., feed_use+other_energy-gross),
            source=source['source'], basis=source['basis'], contract_sha256=contract.sha256,
            passed=demand*keep <= available+1e-6+1e-10*available))
    old_totals = detail.groupby(['M49_Country_Code', 'year']).energy_target_tj.sum()
    new_totals = out.groupby(['M49_Country_Code', 'year']).energy_target_tj.sum()
    if ((new_totals-old_totals).abs() > 1e-7+1e-10*old_totals.abs()).any():
        raise ValueError('Noncrop allocation changes country total energy')
    out['energy_supplied_tj'] = out.feedstock_demand_tdm*usable_energy_gj_per_tdm(out)/1000.
    if fixed_residue_targets:
        fixed=out.feedstock.isin([ANIMAL,WASTE])
        out.loc[fixed,'energy_supplied_tj']=out.loc[fixed,'feasible_energy_supplied_tj']
    out['energy_gap_tj'] = out.energy_target_tj-out.energy_supplied_tj
    return out, pd.DataFrame(audit)

def finalize_activity_bundle(bundle, result, *, beccs_contract_path=None):
    """Install audited quantities before wood and complete BIO postsolve gates."""
    from S3_3_bioenergy import _energy_balance, _resource_balance, _target_feasibility, _emissions_handoff
    if not result.get('bioenergy_activity_validation', {}).get('passed'):
        raise ValueError('Noncrop postprocessing requires a verified source allocation')
    audit = pd.DataFrame(result['bioenergy_activity_ledger'])
    if audit.empty or not audit.passed.eq(True).all():
        raise ValueError('Noncrop source allocation audit is not accepted')
    from bioenergy_carbon_accounting import apply_annual_beccs_accounting
    detail = pd.DataFrame(result['bioenergy_activity_detail'])
    if 'bioenergy_processing_tdm' in result:
        # SCI has already installed the solved country processing and residue
        # origins. Only the two independently audited waste accounts come from
        # the activity calculation on the pre-market wood bundle.
        keys = ['M49_Country_Code', 'year', 'feedstock', 'carrier']
        current = bundle.scenario_detail
        selected = current.feedstock.isin([ANIMAL, WASTE])
        audited = detail.loc[detail.feedstock.isin([ANIMAL, WASTE])]
        expected = pd.MultiIndex.from_frame(current.loc[selected, keys])
        actual = pd.MultiIndex.from_frame(audited[keys])
        if not expected.is_unique or not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
            raise ValueError('SCI waste activity rows differ from the solved portfolio')
        detail = pd.concat([current.loc[~selected], audited], ignore_index=True)
    detail, storage, identity = apply_annual_beccs_accounting(detail, beccs_contract_path)
    bundle.scenario_detail = detail
    bundle.beccs_storage_audit = storage
    bundle.beccs_source_identity = identity
    bundle.noncrop_activity_audit = audit
    # Rebuild through the same bundle helper as physical wood so effective
    # resource caps and emissions follow allocated quantities, not old targets.
    bundle.energy_balance = _energy_balance(bundle.scenario_detail)
    bundle.resource_balance = _resource_balance(bundle.scenario_detail)
    bundle.target_feasibility = _target_feasibility(bundle.scenario_detail)
    bundle.emissions_handoff = _emissions_handoff(bundle.scenario_detail)
