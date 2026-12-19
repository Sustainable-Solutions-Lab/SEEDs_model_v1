"""Source-account preparation and exhaustive diagnostics for candidate feed inputs.

This module never declares scientific review complete. Quantities are derived
from the frozen DMI ledger, not from renormalized legacy source shares. Missing
definitions remain explicit, including when their total DM is already known.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import tempfile
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from dmi_reference import load_reference, apply_production_reference, file_hash
from pasture_luc_accounts import normalize_m49

VERSION = 'feed_land_preparation_20261022_v2'
KEYS = ['M49_Country_Code', 'livestock_commodity']
KINDS = {'pasture', 'commodity_feed', 'cultivated_forage', 'crop_residue', 'coproduct'}
# Absolute kg DM tolerances accompany relative tolerances; no share correction.
DM_ATOL, DM_RTOL = 1e-4, 1e-9


def read_csv(root, name):
    frame = pd.read_csv(Path(root) / name, low_memory=False,
                        dtype={'M49_Country_Code': str})
    if 'M49_Country_Code' in frame:
        frame['M49_Country_Code'] = frame.M49_Country_Code.map(
            lambda x: normalize_m49(x) if pd.notna(x) else None)
    return frame


def write_csv(frame, output, name):
    path = Path(output) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    content = frame.to_csv(index=False, lineterminator='\n').encode('utf-8-sig')
    write_bytes(path, content)


def write_bytes(path, content):
    """Idempotent writes; preserve an existing different file before replacing it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        before = path.read_bytes()
        if before == content:
            return
        digest = hashlib.sha256(before).hexdigest()
        backup = path.parent / '_previous' / digest / path.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            backup.write_bytes(before)
    path.write_bytes(content)
    if path.read_bytes() != content:
        raise IOError(f'Write verification failed: {path}')


def write_json(data, output, name):
    write_bytes(Path(output) / name,
                json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode('utf8'))


def build_source_accounts(reference, categories, crosswalk):
    """Preserve the DMI source allocation, including unresolved positive amounts."""
    selected = reference.intake.copy()
    if selected.duplicated(KEYS).any() or crosswalk.source_category.duplicated().any():
        raise ValueError('Duplicate account or category definition')
    mapping = crosswalk.set_index('source_category').to_dict('index')
    eligible = categories.merge(selected[KEYS], on=KEYS, how='inner', validate='many_to_one')
    if (eligible.dm_kg_2020.notna() & (~np.isfinite(eligible.dm_kg_2020) | eligible.dm_kg_2020.lt(0))).any():
        raise ValueError('Active DMI source categories contain invalid DM')
    counts=eligible.groupby(KEYS).dm_kg_2020.agg(['count','size'])
    if ((counts['count']>0) & (counts['count']<counts['size'])).any():
        raise ValueError('Partially missing source composition cannot be summed as zero')
    # A proxy product may have a known total and an entirely empty category set.
    # Preserve that account below as unresolved_total, rather than losing its DM.
    eligible=eligible[eligible.dm_kg_2020.notna()].copy()
    unknown = set(eligible.feed_category) - set(mapping)
    if unknown:
        raise ValueError(f'Unmapped new source categories: {sorted(unknown)}')
    grouped = eligible.groupby(KEYS + ['feed_category'], dropna=False).dm_kg_2020.sum()
    sums = eligible.groupby(KEYS).dm_kg_2020.sum()
    rows, audits = [], []
    for account in selected.itertuples(index=False):
        key = (account.M49_Country_Code, account.livestock_commodity)
        total = float(account.reference_total_dm_kg)
        available = key in sums.index
        actual = float(sums.get(key, 0.))
        closed = available and bool(np.isclose(actual, total, atol=DM_ATOL, rtol=DM_RTOL))
        if available and not closed:
            raise ValueError(f'Category DM does not close to frozen DMI: {key}: {actual} != {total}')
        classified = 0.
        if available:
            items = grouped.loc[key].items()
        else:
            items = [('__unresolved_total__', total)]
        for category, dm in items:
            if dm == 0:
                continue
            definition = mapping.get(category, {})
            kind = definition.get('candidate_source_kind', 'unresolved_total')
            if kind in KINDS:
                classified += dm
            rows.append(dict(zip(KEYS, key), source_kind=kind, source_item='GLEAM:' + category,
                dm_share=float(dm / total), annual_dm_kg=float(dm), reference_year=2020,
                source_year=2015 if available else account.source_year,
                source_id='dmi_2020/feed_category_accounts_2020.csv' if available else str(account.source_id),
                activity_type=account.activity_type, herd_account_id=account.herd_account_id,
                definition_status='kind_identified_ingredient_pending' if kind in KINDS else 'definition_pending',
                mapping_requirement=definition.get('mapping_requirement', 'source_composition_not_prepared'),
                reference_note='2020 estimate from the same product/background allocation as total DMI; not a second diet model'))
        audits.append(dict(zip(KEYS, key), total_dm_kg=total, category_dm_kg=actual if available else np.nan,
            category_residual_kg=actual-total if available else np.nan,
            category_closure=closed, known_source_kind_dm_kg=classified,
            unresolved_source_kind_dm_kg=total-classified,
            source_composition_status='source_categories_closed' if closed else 'composition_not_prepared'))
    source = pd.DataFrame(rows).sort_values(KEYS + ['source_kind', 'source_item']).reset_index(drop=True)
    if not np.allclose(source.groupby(KEYS).dm_share.sum(), 1., atol=1e-9, rtol=0):
        raise ValueError('Generated source accounts do not conserve total DM')
    return source, pd.DataFrame(audits)


def prepare_sources(bundle, output):
    reference = load_reference(bundle)
    resolved = Path(bundle) / 'resolved_inputs'
    if (resolved / 'manifest.json').exists():
        return prepare_resolved_sources(bundle, output, reference)
    categories = read_csv(bundle, 'dmi_2020/feed_category_accounts_2020.csv')
    crosswalk = read_csv(bundle, 'supplemental/gleam3_category_crosswalk.csv')
    source, audit = build_source_accounts(reference, categories, crosswalk)
    write_csv(source, output, 'feed_sources.csv')
    write_csv(audit, output, 'source_account_closure.csv')
    write_csv(crosswalk, output, 'source_category_definitions.csv')
    # Legacy profiles describe all former crop feed, not necessarily GLEAM Grains.
    # Retain their numbers for review; do not erase soy/cassava and renormalize.
    comm = read_csv(bundle, 'commodity_feed.csv').merge(reference.intake[KEYS], on=KEYS,
                                                        how='inner', validate='many_to_one')
    if comm.duplicated(KEYS+['feed_commodity']).any():raise ValueError('Duplicate commodity profile ingredient')
    if (~np.isfinite(comm.dm_share) | comm.dm_share.lt(0) | ~np.isfinite(comm.dm_fraction) |
        comm.dm_fraction.le(0) | comm.dm_fraction.gt(1)).any():
        raise ValueError('Invalid commodity DM share or DM fraction')
    write_csv(comm, output, 'commodity_feed.csv')
    mix = comm.groupby(KEYS).agg(share_sum=('dm_share', 'sum'),
        invalid_dm_fraction=('dm_fraction', lambda x: bool((~np.isfinite(x) | x.le(0) | x.gt(1)).any())),
        profile_source=('source_id', lambda x: ';'.join(sorted(set(x.astype(str)))))).reset_index()
    mix['share_closed'] = np.isclose(mix.share_sum, 1., atol=1e-9, rtol=0)
    mix['definition_status'] = 'legacy_full_crop_profile_not_validated_for_GLEAM_Grains'
    write_csv(mix, output, 'commodity_profile_review.csv')
    country = source.groupby(['M49_Country_Code', 'source_kind']).annual_dm_kg.sum().reset_index()
    write_csv(country, output, 'source_country_totals.csv')
    return reference, source, audit


def resolved_table(bundle, name):
    """Only reuse source-resolved inputs bound to this exact frozen DMI ledger."""
    root=Path(bundle)/'resolved_inputs'
    if not (root/'manifest.json').exists():return None
    meta=json.loads((root/'manifest.json').read_text(encoding='utf8'))
    if meta['dmi_accounts_sha256']!=file_hash(Path(bundle)/'dmi_2020/intake_accounts_2020.csv'):
        raise ValueError('Resolved feed/land inputs belong to a different DMI ledger; rebuild S0_68')
    from provenance_paths import source_sha256
    for path,expected in meta.get('resource_source_hashes',{}).items():
        if source_sha256(path)!=expected:raise ValueError('Independent feed resource source changed; rebuild S0_69 and S0_68: '+path)
    implementation=meta.get('resource_implementation_sha256')
    if implementation and file_hash(Path(__file__).parent/'feed_resource_ledger.py')!=implementation:
        raise ValueError('Resource preparation changed; rebuild S0_69 and S0_68')
    for code_name,expected in meta.get('calibration_implementation_hashes',{}).items():
        if file_hash(Path(__file__).parent/code_name)!=expected:
            raise ValueError('Feed reference calibration changed; rebuild S0_70 and S0_68: '+code_name)
    if name not in meta['outputs']:return None
    if file_hash(root/name)!=meta['outputs'][name]:raise ValueError('Resolved input changed after review: '+name)
    return read_csv(root,name)


def prepare_resolved_sources(bundle, output, reference):
    source=resolved_table(bundle,'feed_sources.csv')
    comm=resolved_table(bundle,'commodity_feed.csv')
    if source is None or comm is None:raise ValueError('Resolved source bundle is incomplete')
    keys=set(map(tuple,reference.intake[KEYS].itertuples(index=False,name=None)))
    actual=source.groupby(KEYS).annual_dm_kg.sum()
    expected=reference.intake.set_index(KEYS).reference_total_dm_kg
    if set(actual.index)!=keys or not np.allclose(actual.reindex(expected.index),expected,atol=DM_ATOL,rtol=DM_RTOL):
        raise ValueError('Resolved source quantities do not match the current DMI reference')
    if source.duplicated(KEYS+['source_kind','source_item']).any():raise ValueError('Duplicate resolved source pool')
    if not np.allclose(source.groupby(KEYS).dm_share.sum(),1,atol=1e-9,rtol=0):raise ValueError('Resolved source shares do not close')
    audit=pd.DataFrame({'total_dm_kg':expected,'category_dm_kg':actual}).reset_index()
    audit['category_residual_kg']=audit.category_dm_kg-audit.total_dm_kg
    audit['category_closure']=True
    known=source[source.source_kind.isin(KINDS)].groupby(KEYS).annual_dm_kg.sum()
    audit['known_source_kind_dm_kg']=[known.get((c,l),0.) for c,l in audit[KEYS].itertuples(index=False,name=None)]
    audit['unresolved_source_kind_dm_kg']=audit.total_dm_kg-audit.known_source_kind_dm_kg
    audit['source_composition_status']='ingredient_recipe_closed_resource_boundary_separate'
    for frame,name in [(source,'feed_sources.csv'),(audit,'source_account_closure.csv'),(comm,'commodity_feed.csv')]:write_csv(frame,output,name)
    mix=comm.groupby(KEYS).agg(share_sum=('dm_share','sum'),profile_source=('source_id',lambda x:';'.join(sorted(set(x))))).reset_index()
    mix['share_closed']=np.isclose(mix.share_sum,1,atol=1e-9,rtol=0)
    mix['invalid_dm_fraction']=False
    if not mix.share_closed.all() or (~comm.dm_fraction.gt(0)|comm.dm_fraction.gt(1)).any():raise ValueError('Invalid resolved commodity feed profile')
    mix['definition_status']='dictionary_bound_resolved_primary_feed'
    write_csv(mix,output,'commodity_profile_review.csv')
    write_csv(source.groupby(['M49_Country_Code','source_kind']).annual_dm_kg.sum().reset_index(),output,'source_country_totals.csv')
    write_csv(read_csv(bundle,'supplemental/gleam3_category_crosswalk.csv'),output,'source_category_definitions.csv')
    return reference,source,audit


def residue_bounds(residue, sources):
    """Feed+bedding is an upper bound, never an observed edible feed amount."""
    r = residue[residue.M49_Country_Code.notna()].copy()
    if r.M49_Country_Code.duplicated().any():
        raise ValueError('Duplicate national residue balance')
    cols = ['residue_production_t_DM', 'feed_and_bedding_t_DM', 'burned_t_DM',
            'other_off_field_t_DM', 'retained_on_field_t_DM']
    if (~np.isfinite(r[cols]) | r[cols].lt(0)).any().any():
        raise ValueError('Invalid residue source quantity')
    r['recomputed_balance_residual_t_DM'] = r[cols[0]] - r[cols[1:]].sum(axis=1)
    if not np.allclose(r[cols[0]], r[cols[1:]].sum(axis=1), atol=1e-4, rtol=1e-9):
        raise ValueError('Residue source mass balance does not close')
    r['edible_feed_lower_bound_kg_DM'] = 0.
    r['edible_feed_upper_bound_kg_DM'] = r.feed_and_bedding_t_DM * 1000
    demand = sources[sources.source_kind.eq('crop_residue')].groupby('M49_Country_Code').annual_dm_kg.sum()
    r['identified_residue_feed_demand_kg_DM'] = r.M49_Country_Code.map(demand).fillna(0)
    r['exceeds_feed_and_bedding_upper_bound'] = (r.identified_residue_feed_demand_kg_DM >
        r.edible_feed_upper_bound_kg_DM * (1 + DM_RTOL) + DM_ATOL)
    r['positive_cross_source_difference_kg_DM'] = (r.identified_residue_feed_demand_kg_DM - r.edible_feed_upper_bound_kg_DM).clip(lower=0)
    # Source NetCDF title/long_name: "Global crop residue management for cereals"
    # and "Total production ... due to cultivation of cereals". The accompanying
    # RPR parameter table also lists non-cereals, but that does not expand the NC.
    r['supply_crop_scope']='cereals_only_per_source_NetCDF_metadata'
    r['demand_crop_scope']='GLEAM_crop_residues_including_non_cereal_ingredients'
    r['is_confirmed_resource_violation']=False
    r['constraint_ready']=False
    r['resource_status'] = np.where(r.exceeds_feed_and_bedding_upper_bound,
        'cross_source_difference_requires_matching_crop_scope_not_infeasibility', 'feed_bedding_split_and_parent_crop_pending')
    return r


def processing_coefficients(parameters):
    p = parameters.copy()
    valid = (np.isfinite(p.dm_fraction) & p.dm_fraction.gt(0) & p.dm_fraction.le(1) &
             np.isfinite(p.processing_mass_fraction) & p.processing_mass_fraction.gt(0) &
             p.processing_mass_fraction.le(1))
    p['kg_DM_per_t_processed_input'] = np.where(valid,
        1000 * p.dm_fraction * p.processing_mass_fraction, np.nan)
    p['coefficient_denominator'] = 'tonne_of_raw_material_entering_this_specific_processing_route'
    p['processing_status'] = np.where(valid, 'coefficient_prepared_throughput_route_trade_other_uses_pending',
                                      'invalid_source_parameter')
    p['multiply_by_total_crop_production_allowed'] = False
    return p


def prepare_resources(bundle, output, sources=None):
    if sources is None:
        sources = read_csv(output, 'feed_sources.csv')
    r = residue_bounds(read_csv(bundle, 'supplemental/residue_use_2020_country.csv'), sources)
    write_csv(r, output, 'residue_resource_bounds.csv')
    p = processing_coefficients(read_csv(bundle, 'supplemental/govoni_feed_material_parameters.csv'))
    write_csv(p, output, 'processing_route_coefficients.csv')
    # Copy existing supply without fabricating throughput, feed/bedding or losses.
    resolved=resolved_table(bundle,'nonmarket_supply.csv')
    write_csv(resolved if resolved is not None else read_csv(bundle, 'nonmarket_supply.csv'), output, 'nonmarket_supply.csv')
    origins=resolved_table(bundle,'feed_origin_land.csv')
    if origins is not None:write_csv(origins,output,'feed_origin_land.csv')
    from pasture_feed_contract import NONMARKET_KINDS
    needs = sources[sources.source_kind.isin(NONMARKET_KINDS)]
    needs = needs.groupby(['M49_Country_Code','source_kind','source_item']).annual_dm_kg.sum().reset_index()
    needs['required_definition'] = needs.source_kind.map({
        'crop_residue': 'parent_crop_and_edible_share_of_feed_bedding',
        'coproduct': 'ingredient_processing_route_throughput_trade_competing_uses',
        'cultivated_forage': 'crop_domestic_vs_imported_quantity_losses_and_yield',
        'external_supplement':'user_authorized_frozen_2020_supply_with_source_provenance',
        'food_waste':'user_authorized_frozen_2020_existing_swill_no_additional_recovery_credit',
        'nonpasture_grazing':'shared_outside_G_capacity_and_land_cover_coupling',
        'unrepresented_primary_feed':'primary_leaf_capacity_outside_model_commodity_scope'})
    write_csv(needs, output, 'nonmarket_resource_requirements.csv')
    return r, p


def prepare_yields(bundle, output):
    f = read_csv(bundle, 'supplemental/cultivated_forage_yield_candidates_2020.csv')
    f['recomputed_harvested_yield_kg_DM_ha'] = f.yield_at_EU_humidity_t_ha * f.dm_fraction * 1000
    f['DM_conversion_valid'] = np.isclose(f.harvested_yield_kg_DM_ha,
        f.recomputed_harvested_yield_kg_DM_ha, atol=1e-6, rtol=1e-9)
    if not f.DM_conversion_valid.all():
        raise ValueError('Eurostat harvested-yield DM conversion failed')
    f['consumed_yield_kg_DM_ha'] = np.nan
    f['consumed_yield_status'] = 'harvest_to_intake_losses_and_land_occupation_not_resolved'
    resolved_forage=resolved_table(bundle,'cultivated_forage_yields_resolved.csv')
    if resolved_forage is None:
        write_csv(f, output, 'cultivated_forage_yields.csv')
    else:
        write_csv(f, output, 'cultivated_forage_harvest_recalculation.csv')
        write_csv(resolved_forage, output, 'cultivated_forage_yields.csv')
    y = resolved_table(bundle, 'pasture_yield.csv')
    if y is None:y = read_csv(bundle, 'pasture_yield.csv')
    y['effective_intake_kg_DM_ha'] = np.nan
    gross = y.yield_basis.eq('gross_agb') & y.utilization_fraction.gt(0) & y.utilization_fraction.le(1)
    effective = y.yield_basis.eq('effective_intake') & (y.utilization_fraction.isna() | y.utilization_fraction.eq(1))
    y.loc[gross, 'effective_intake_kg_DM_ha'] = y.loc[gross, 'yield_value_kg_DM_ha'] * y.loc[gross, 'utilization_fraction']
    y.loc[effective, 'effective_intake_kg_DM_ha'] = y.loc[effective, 'yield_value_kg_DM_ha']
    y['effective_status'] = np.where(y.effective_intake_kg_DM_ha.gt(0),
        'effective_yield_numeric_available_requires_source_review', 'effective_intake_definition_or_value_pending')
    if resolved_table(bundle,'pasture_yield.csv') is not None:
        y.loc[y.effective_intake_kg_DM_ha.gt(0),'effective_status']='source_reviewed_reference_estimate_assumptions_retained'
    write_csv(y, output, 'pasture_yield.csv')
    land = read_csv(bundle, 'land.csv')
    lui = read_csv(bundle, 'supplemental/spatial/luicube_grazing_harvest_proxy.csv')
    unique = lui[lui.mapping_status.eq('unique_model_country') & lui.M49_Country_Code.notna()].copy()
    if unique.M49_Country_Code.duplicated().any():
        raise ValueError('Duplicate country in LUIcube single-country mapping')
    unique = unique.merge(land[['M49_Country_Code','grassland_ha']], on='M49_Country_Code', how='left', validate='one_to_one')
    unique['source_minus_FAO_permanent_pasture_ha'] = unique.source_grazing_area_ha - unique.grassland_ha
    unique['area_ratio_source_to_FAO'] = unique.source_grazing_area_ha / unique.grassland_ha.where(unique.grassland_ha.gt(0))
    unique['effective_intake_kg_DM_ha'] = np.nan
    write_csv(unique, output, 'pasture_boundary_reconciliation.csv')
    write_csv(lui[~lui.index.isin(lui[lui.mapping_status.eq('unique_model_country') & lui.M49_Country_Code.notna()].index)],
              output, 'pasture_unallocated_spatial_units.csv')
    return f, y


def prepare_afforestation(bundle, output):
    aff = resolved_table(bundle, 'afforestation.csv')
    if aff is None:aff = read_csv(bundle, 'afforestation.csv')
    land = read_csv(bundle, 'land.csv').set_index('M49_Country_Code')
    if land.index.duplicated().any():
        raise ValueError('Duplicate national land reference')
    aff['source_stock_ha'] = [land.loc[c, 'cropland_ha' if k=='C' else 'grassland_ha']
                             for c,k in zip(aff.M49_Country_Code, aff.source_class)]
    if ((aff.eligible_area_ha < 0) | (aff.eligible_area_ha > aff.source_stock_ha + 1e-4)).any():
        raise ValueError('Afforestation area outside source-stock bound')
    aff['eligibility_status'] = np.where(aff.eligible_area_ha.notna(),
        'known_zero_source_stock' if aff.source_stock_ha.eq(0).all() else 'numeric_requires_source_review',
        'source_land_suitability_exclusions_intersection_pending')
    aff.loc[aff.source_stock_ha.eq(0) & aff.eligible_area_ha.eq(0), 'eligibility_status'] = 'known_zero_source_stock'
    if resolved_table(bundle,'afforestation.csv') is not None:
        aff.loc[aff.eligible_area_ha.notna(),'eligibility_status']='spatially_intersected_conservative_present_climate_policy'
    write_csv(aff, output, 'afforestation.csv')
    tcc = read_csv(bundle, 'supplemental/spatial/tcc_country_diagnostics.csv')
    lc = read_csv(bundle, 'supplemental/spatial/copernicus_country_class_areas_2020.csv')
    # These national marginal totals cannot recover a joint spatial intersection.
    # Preserve shared units once instead of exploding their countries string.
    tcc['use_as_eligible_afforestation_area'] = False
    tcc['missing_operation'] = 'pixel_level_C_G_suitability_and_ecological_exclusions_intersection'
    if resolved_table(bundle,'afforestation.csv') is not None:
        tcc['missing_operation']='none_for_policy_area_see_resolved_inputs_afforestation_not_TCC_marginals'
    write_csv(tcc, output, 'afforestation_spatial_coverage.csv')
    write_csv(lc, output, 'landcover_source_areas.csv')
    return aff


def issue_id(*parts):
    return hashlib.sha256('|'.join(str(x) for x in parts).encode()).hexdigest()[:20]


def validate_prepared_schema(bundle: Path, output: Path) -> str:
    """Validate the pending coherent tables, not the previous active supply."""
    from pasture_feed_contract import SCHEMAS, load_bundle
    bundle,output=Path(bundle),Path(output)
    with tempfile.TemporaryDirectory(prefix='schema_check_',dir=output) as temporary:
        check=Path(temporary)
        assert check.resolve().is_relative_to(output.resolve())
        for name in [*SCHEMAS,'manifest.json','feed_origin_land.csv']:
            source=output/name if (output/name).is_file() else bundle/name
            if source.is_file():shutil.copy2(source,check/name)
        if (bundle/'dmi_2020').is_dir():shutil.copytree(bundle/'dmi_2020',check/'dmi_2020')
        try:
            load_bundle(check,require_ready=False)
        except (ValueError,KeyError,TypeError) as exc:
            return str(exc)
    return 'passed'


def diagnose(bundle, output, reference, sources, source_audit):
    """Collect independent scientific/input gates; do not fail on deployment status."""
    issues = []
    review_path=Path(bundle)/'resolved_inputs/manifest.json'
    component_review=json.loads(review_path.read_text(encoding='utf8')).get('scientific_review',{}) if review_path.exists() else {}
    capacity_audit=resolved_table(bundle,'resource_capacity_audit.csv')
    audited_pools=set() if capacity_audit is None else set(zip(capacity_audit.M49_Country_Code,capacity_audit.source_kind,capacity_audit.source_item))
    def add(file, code, activity, field, classification, module, reason, evidence, action, blocking=True):
        issues.append(dict(issue_id=issue_id(file,code,activity,field,reason), file=file,
            M49_Country_Code=code, livestock_commodity=activity, field=field,
            classification=classification, affected_module=module, reason=reason,
            source_evidence=evidence, remaining_action=action, blocking=bool(blocking),
            external_download_required=False))
    from nonresident_livestock import nonresident_scope_mask
    nonresident_keys=set(map(tuple,reference.accounts.loc[nonresident_scope_mask(reference.accounts),KEYS].to_numpy()))
    from resident_parent_activity import resident_parent_scope_mask
    parent_link_keys=set(map(tuple,reference.accounts.loc[resident_parent_scope_mask(reference.accounts),KEYS].to_numpy()))
    for row in reference.accounts.itertuples(index=False):
        c,l = row.M49_Country_Code,row.livestock_commodity
        if row.activity_type=='product' and row.output_t_2020>0 and not row.annual_total_dmi_kg>0:
            add('dmi_2020/intake_accounts_2020.csv',c,l,'annual_total_dmi_kg','processing_pending','feed',
                'positive_output_without_DMI','S01;S03;S05;S25;S26',
                'resolve_species_specific_product_or_annual_herd_feed_basis')
        if row.activity_type=='output_unresolved':
            add('dmi_2020/intake_accounts_2020.csv',c,l,'activity_type','definition_pending','feed;emissions',
                'output_unresolved_cannot_be_background','dmi_2020/stock_reference_2015_2020.csv',
                'reconcile_product_and_physical_herd_scope')
        elif row.readiness=='unresolved' and not (row.activity_type=='product' and row.output_t_2020>0):
            add('dmi_2020/intake_accounts_2020.csv',c,l,'activity_scope','definition_pending','feed;emissions',
                'active_or_herd_scope_requires_resolution','dmi_2020/intake_accounts_2020.csv',
                'resolve_activity_evidence_and_total_DMI_without_automatic_background_conversion')
        if row.output_t_2020>0 and not row.stock2020>0 and (c,l) not in nonresident_keys | parent_link_keys:
            add('dmi_2020/stock_reference_2015_2020.csv',c,l,'stock2020','definition_pending','emissions',
                'physical_stock_unresolved_DMI_may_remain_usable','dmi_2020/stock_corrections_2020.csv',
                'verify_inventory_slaughter_and_product_conversion')
        if row.readiness=='no_activity_evidence':
            add('dmi_2020/intake_accounts_2020.csv',c,l,'activity_evidence','definition_pending','future_entry',
                'no_activity_evidence_not_zero_or_required_active_DMI','dmi_2020/intake_accounts_2020.csv',
                'require_activity_parameters_only_if_future_entry_enabled',False)
        if row.readiness=='inactive':
            add('dmi_2020/intake_accounts_2020.csv',c,l,'activity_evidence','not_applicable','feed',
                'documented_inactive_reference','dmi_2020/intake_accounts_2020.csv','none',False)
        if row.annual_total_dmi_kg>0 and (str(getattr(row,'proxy_review_required','')).lower()=='true' or
                                       'proxy' in str(row.estimation_method)):
            reviewed=bool(component_review.get('positive_product_DMI'))
            add('dmi_2020/intake_accounts_2020.csv',c,l,'source_proxy','proxy_review','feed',
                'declared_proxy_reviewed_as_estimate' if reviewed else 'declared_proxy_requires_scientific_review',str(row.source_id),
                'retain_declared_sensitivity_and_source_limitations' if reviewed else 'review_species_region_year_and_allocation_assumptions',not reviewed)
    for row in reference.egg_gaps.itertuples(index=False):
        add('dmi_2020/production_reference_2015_2020.csv',row.M49_Country_Code,row.commodity,
            'production_scope','definition_pending','production;feed','hen_egg_2020_quantity_unresolved',
            str(row.production_reconciliation_source),'check_FAOSTAT_Eurostat_hen_only_mass_or_counts')
    for row in sources.itertuples(index=False):
        if row.source_kind=='commodity_feed' and row.mapping_requirement=='named_primary_commodity_bound_to_dictionary_DM':
            continue
        if (row.M49_Country_Code,row.source_kind,row.source_item) in audited_pools:
            continue # Report the actual shared capacity once, below.
        add('feed_sources.csv',row.M49_Country_Code,row.livestock_commodity,row.source_item,
            'definition_pending' if row.source_kind not in KINDS else 'processing_pending','feed;land',
            row.mapping_requirement,row.source_id,'resolve_source_or_ingredient_before_model_release')
    for row in read_csv(output,'commodity_profile_review.csv').itertuples(index=False):
        if row.definition_status=='dictionary_bound_resolved_primary_feed':continue
        add('commodity_feed.csv',row.M49_Country_Code,row.livestock_commodity,'ingredient_profile',
            'definition_pending','feed;commodity','legacy_profile_scope_differs_from_GLEAM_categories',
            row.profile_source,'reconcile_named_ingredients_without_renormalizing_away_missing_categories')
    for row in read_csv(output,'nonmarket_resource_requirements.csv').itertuples(index=False):
        if (row.M49_Country_Code,row.source_kind,row.source_item) in audited_pools:continue
        add('nonmarket_supply.csv',row.M49_Country_Code,row.source_item,'resource_supply',
            'processing_pending','resource;land',row.required_definition,
            'residue_resource_bounds.csv;processing_route_coefficients.csv;cultivated_forage_yields.csv',
            'bind_demand_to_named_resource_pool_and_shared_competing_uses')
    if capacity_audit is not None:
        for row in capacity_audit.itertuples(index=False):
            if row.source_kind in ('pasture','commodity_feed'):continue
            missing=pd.isna(row.exogenous_available_dm_kg)
            shortage=float(row.shortfall_dm_kg) if pd.notna(row.shortfall_dm_kg) else 0.
            if missing or shortage>max(.001,1e-9*row.annual_dm_kg):
                add('nonmarket_supply.csv',row.M49_Country_Code,row.source_item,'resource_capacity',
                    'source_quantity_pending' if missing else 'reference_resource_shortfall','resource;feed',
                    'independent_capacity_missing' if missing else f'reference_feed_exceeds_independent_capacity_by_{shortage:.9g}_kgDM',
                    'resolved_inputs/resource_capacity_audit.csv','reconcile_source_scope_trade_and_ration_under_the_independent_resource_bound')
        origins=resolved_table(bundle,'feed_origin_land.csv')
        cover_countries=set() if origins is None else set(origins.loc[origins.account_policy.eq('existing_cover_per_DM'),'M49_Country_Code'])
        needs_cover=set(capacity_audit.loc[capacity_audit.source_kind.eq('nonpasture_grazing'),'M49_Country_Code'])
        if needs_cover-cover_countries:
            add('nonmarket_supply.csv','','outside_G_forage','source_land_cover','definition_pending','land;resource',
                'fixed_reference_outside_G_capacity_requires_dynamic_land_cover_coupling',
                'resolved_inputs/resource_capacity_audit.csv','constrain_source_cover_under_LUC_before_whole_model_release')
    supply=read_csv(output,'nonmarket_supply.csv')
    if 'competing_uses_status' in supply:
        active=set(zip(sources.M49_Country_Code,sources.source_kind,sources.source_item))
        for row in supply[supply.competing_uses_status.notna()].itertuples(index=False):
            if (row.M49_Country_Code,row.source_kind,row.source_item) not in active:continue
            if row.competing_uses_status!='resolved':
                add('nonmarket_supply.csv',row.M49_Country_Code,row.source_item,'competing_uses',
                    'definition_pending','resource;feed',row.competing_uses_status,row.source_id,
                    'resolve_recovery_grade_and_competing_uses_before_treating_reference_as_available_feed')
            if getattr(row,'export_excess_dm_kg',0)>.001:
                add('nonmarket_supply.csv',row.M49_Country_Code,row.source_item,'processing_trade_balance',
                    'reference_resource_shortfall','resource;trade','exports_exceed_identified_production_and_imports',
                    row.source_id,'reconcile_grade_reexports_and_domestic_processing_coverage')
    if 'reference_export_shortfall_dm_kg' in supply:
        for row in supply[supply.reference_export_shortfall_dm_kg.gt(.001)].itertuples(index=False):
            add('nonmarket_supply.csv',row.M49_Country_Code,row.source_item,'forage_exports',
                'reference_resource_shortfall','resource;land',
                f'fixed_forage_exports_exceed_domestic_reference_capacity_by_{row.reference_export_shortfall_dm_kg:.9g}_kgDM',
                row.trade_source_id,'reconcile_domestic_production_reexports_and_source_yield_without_dropping_export_land')
    for row in read_csv(output,'residue_resource_bounds.csv').itertuples(index=False):
        if row.exceeds_feed_and_bedding_upper_bound:
            add('nonmarket_supply.csv',row.M49_Country_Code,'crop_residue','source_balance',
                'definition_pending','resource','all_residue_DMI_exceeds_cereal_only_reference_not_confirmed_infeasibility',
                'residue_resource_bounds.csv','compare_only_matching_parent_crop_coverage; individual_resource_capacity_checks_remain_binding',False)
    # Yield requirements are conditional on unresolved pasture allocation.
    possible_grazing = set(sources.loc[sources.source_kind.isin(['pasture','unresolved_grass_and_browse','unresolved_total']), 'M49_Country_Code'])
    for row in read_csv(output,'pasture_yield.csv').itertuples(index=False):
        if row.M49_Country_Code in possible_grazing and not row.effective_intake_kg_DM_ha>0:
            add('pasture_yield.csv',row.M49_Country_Code,'','effective_intake_yield','definition_pending','land',
                'conditional_on_positive_permanent_pasture_source','pasture_boundary_reconciliation.csv',
                'resolve_pasture_share_then_same_boundary_intake_yield')
    for row in read_csv(output,'afforestation.csv').itertuples(index=False):
        if pd.isna(row.eligible_area_ha):
            add('afforestation.csv',row.M49_Country_Code,row.source_class,'eligible_area_ha',
                'processing_pending','afforestation','source_spatial_intersection_incomplete',
                'afforestation_spatial_coverage.csv','intersect_C_G_potential_forest_and_ecological_exclusions')
    # Execute the actual adapter to close old input-sync instructions, not just inspect labels.
    original = reference.production.copy()
    original['production_t'] = original.model_original_production_t
    applied = apply_production_reference(original, reference)
    chk = applied.merge(reference.production[['M49_Country_Code','commodity','year','production_t']],
        on=['M49_Country_Code','commodity','year'],suffixes=('_applied','_prepared'),validate='one_to_one')
    chk['matches'] = np.isclose(chk.production_t_applied, chk.production_t_prepared,
                               atol=1e-6,rtol=1e-9,equal_nan=True)
    if not chk.matches.all():
        raise ValueError('Actual production adapter failed the frozen reference replay')
    write_csv(chk,output,'production_sync_validation.csv')
    result = pd.DataFrame(issues).drop_duplicates('issue_id').sort_values('issue_id').reset_index(drop=True)
    write_csv(result,output,'required_data_gaps.csv')
    old = read_csv(bundle,'required_data_gaps.csv')
    selected = set(map(tuple,reference.intake[KEYS].itertuples(index=False,name=None)))
    inactive = set(map(tuple,reference.accounts.loc[reference.accounts.readiness.isin(['inactive','no_activity_evidence']),KEYS].itertuples(index=False,name=None)))
    migrated=[]
    scoped=result.fillna({'M49_Country_Code':'','livestock_commodity':''})
    links_by_country=scoped.groupby(['file','M49_Country_Code']).issue_id.agg(';'.join).to_dict()
    links_by_activity=scoped.groupby(['file','M49_Country_Code','livestock_commodity']).issue_id.agg(';'.join).to_dict()
    for i,row in old.iterrows():
        key=(row.M49_Country_Code,row.livestock_commodity)
        classification='processing_pending'; reason='superseded_by_current_account_and_field_diagnostics'
        if row['file']=='intake.csv' and key in selected:
            classification='resolved_stale_state';reason='complete_DMI_ledger_loaded_and_coefficient_total_closure_validated'
        elif key in inactive:
            classification='not_applicable';reason='not_an_accepted_active_feed_account_future_entry_separate'
        code=str(row.M49_Country_Code) if pd.notna(row.M49_Country_Code) else ''
        links=(links_by_activity.get((row['file'],code,row.livestock_commodity),'') if pd.notna(row.livestock_commodity)
               else links_by_country.get((row['file'],code),''))
        migrated.append(dict(old_issue_id=issue_id('legacy',i,*row.fillna('').astype(str).tolist()),
            old_row=i+2, file=row['file'],M49_Country_Code=row.M49_Country_Code,
            livestock_commodity=row.livestock_commodity,field=row.field,old_reason=row.reason,
            classification=classification,closing_or_migration_reason=reason,
            current_issue_ids=links,
            old_issue_is_external_dataset_request=False))
    write_csv(pd.DataFrame(migrated),output,'legacy_issue_migration.csv')
    summary=dict(version=VERSION,status='candidate_incomplete',
        numerical_validation='completed_with_explicit_open_definitions',
        scientific_review='not_completed', global_BASE_solved=False,
        DMI_adapter=dict(implemented=True,accepted_accounts=len(reference.intake),
            product_accounts=int(reference.intake.activity_type.eq('product').sum()),
            background_accounts=int(reference.intake.activity_type.eq('background').sum()),
            frozen_production_rows_replayed=len(chk),frozen_production_rows_matched=int(chk.matches.sum())),
        source_accounts=dict(total=len(source_audit),category_closed=int(source_audit.category_closure.sum()),
            composition_pending=int((~source_audit.category_closure).sum()),
            max_closed_absolute_residual_kg=float(source_audit.category_residual_kg.abs().max()),
            absolute_tolerance_kg=DM_ATOL,relative_tolerance=DM_RTOL),
        current_issue_rows=len(result),by_classification=result.classification.value_counts().to_dict(),
        by_module=result.affected_module.value_counts().to_dict(),
        externally_missing_after_full_review_count=None,
        external_missing_note='Independent quantities and scientific boundaries remain under review; local source-file availability is not proof of complete resource coverage.')
    if component_review:
        summary['scientific_review']='component_estimates_reviewed_whole_model_resource_and_scope_gates_remain'
        summary['component_review']=component_review
        summary['positive_product_DMI_gaps']=int((reference.accounts.output_t_2020.gt(0)&~reference.accounts.annual_total_dmi_kg.gt(0)).sum())
        summary['unresolved_issues_are_not_all_missing_input_values']=True
    summary['schema_validation']=validate_prepared_schema(bundle,output)
    summary['gap_rows']=len(result)
    summary['by_file']=result.file.value_counts().to_dict()
    write_json(summary,output,'readiness.json')
    manifest=json.loads((Path(bundle)/'manifest.json').read_text(encoding='utf-8-sig'))
    manifest['status']='candidate_incomplete'
    manifest['dmi_preparation_at_generation']=manifest.get('dmi_preparation_at_generation',manifest.get('dmi_preparation',{}).copy())
    manifest['dmi_preparation']['main_model_modified']=True
    manifest['dmi_preparation']['legacy_stock_basis_gate']='implemented_frozen_product_and_stock_ledger'
    manifest['current_deployment']=summary['DMI_adapter']
    manifest['feed_land_preparation']=dict(version=VERSION,readiness='readiness.json',
        source_account_closure='completion_20261021/source_account_closure.csv',scientific_review=summary['scientific_review'])
    write_json(manifest,output,'manifest.json')
    return summary


def run(bundle, output, stage='all'):
    bundle,output=Path(bundle).resolve(),Path(output).resolve()
    if bundle==output or bundle in output.parents:
        raise ValueError('Prepare into an isolated output directory; use explicit --apply for candidate updates')
    output.mkdir(parents=True,exist_ok=True)
    if stage in ('sources','all'):
        reference,sources,audit=prepare_sources(bundle,output)
    else:
        reference=load_reference(bundle)
        sources=read_csv(output,'feed_sources.csv')
        audit=read_csv(output,'source_account_closure.csv')
    if stage in ('resources','all'):prepare_resources(bundle,output,sources)
    if stage in ('yields','all'):prepare_yields(bundle,output)
    if stage in ('afforestation','all'):prepare_afforestation(bundle,output)
    if stage in ('validate','all'):
        summary=diagnose(bundle,output,reference,sources,audit)
        # Release evidence records all frozen inputs and preprocessing implementation.
        hashes={p.relative_to(bundle).as_posix():file_hash(p) for p in sorted(bundle.rglob('*'))
                if p.is_file() and not {'_previous','before_apply','completion_20261021'}.intersection(p.parts)}
        write_json(dict(version=VERSION,input_directory=str(bundle),input_hashes=hashes,
            implementation_sha256=file_hash(__file__),
            related_code_sha256={name:file_hash(Path(__file__).parent/name) for name in [
                'feed_land_pdf_sources.py','provenance_paths.py','S0_57_prepare_verified_pasture_luc.py','S0_61_prepare_dmi_2020.py',
                'S0_59_prepare_feed_reference_tables.py',
                'dmi_preparation_20261021/dmi_production.py','dmi_preparation_20261021/dmi_completion.py',
                'feed_source_resolution.py','feed_resource_ledger.py','S0_69_prepare_feed_resource_ledger.py',
                'dmi_preparation_20261021/dmi_scope.py','dmi_preparation_20261021/dmi_inventory.py',
                'dmi_herd_completion.py','nonresident_livestock.py','resident_parent_activity.py','processing_output_reference.py','product_source_scope.py','product_scope_adapter.py','production_scope.py',
                'S0_68_resolve_feed_land_inputs.py','dmi_reference.py','pasture_feed_contract.py',
                'feed_origin_land.py','feed_reference_calibration.py','S0_70_calibrate_feed_land_reference.py']},
            output_hashes={p.name:file_hash(p) for p in sorted(output.glob('*'))
                           if p.is_file() and p.name!='preparation_manifest.json'}),output,'preparation_manifest.json')
        return summary
    return dict(stage=stage,status='prepared_with_open_definitions',output=str(output))


def apply_candidate(bundle, output):
    """Apply prepared tables and diagnostics only after stale-input checks and backup."""
    bundle,output=Path(bundle).resolve(),Path(output).resolve()
    proof=json.loads((output/'preparation_manifest.json').read_text(encoding='utf8'))
    if proof['implementation_sha256']!=file_hash(__file__):
        raise ValueError('Preprocessing implementation changed; regenerate before apply')
    for name,expected in proof.get('related_code_sha256',{}).items():
        if file_hash(Path(__file__).parent/name)!=expected:raise ValueError(f'Related code changed: {name}')
    if proof['input_directory']!=str(bundle):raise ValueError('Prepared input directory differs')
    # Applying the same output twice is harmless; any unrelated edits block the transaction.
    names=['feed_sources.csv','commodity_feed.csv','pasture_yield.csv','afforestation.csv','nonmarket_supply.csv',
           'manifest.json','readiness.json','required_data_gaps.csv']
    if (output/'feed_origin_land.csv').is_file():names.append('feed_origin_land.csv')
    for name,expected in proof['input_hashes'].items():
        actual=file_hash(bundle/name)
        if actual!=expected and not (name in names and actual==proof['output_hashes'].get(name)):
            raise ValueError(f'Input changed after preparation: {name}')
    for name,expected in proof['output_hashes'].items():
        if file_hash(output/name)!=expected:raise ValueError(f'Prepared output changed: {name}')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    backup=output/'before_apply'/stamp
    backup.mkdir(parents=True,exist_ok=True)
    for name in names:
        if (bundle/name).exists():shutil.copy2(bundle/name,backup/name)
    try:
        for name in names:write_bytes(bundle/name,(output/name).read_bytes())
        diagnostics=bundle/'completion_20261021'
        for name in proof['output_hashes']:
            if name not in names:write_bytes(diagnostics/name,(output/name).read_bytes())
        write_bytes(diagnostics/'preparation_manifest.json',(output/'preparation_manifest.json').read_bytes())
    except Exception:
        for name in names:
            if (backup/name).exists():write_bytes(bundle/name,(backup/name).read_bytes())
        raise
    return dict(applied=names,backup=str(backup),status='candidate_incomplete')


def main(stage='all'):
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    from config_paths import get_feed_reference_base, get_local_work_root
    parser.add_argument('--input',type=Path,default=Path(get_feed_reference_base()))
    parser.add_argument('--output',type=Path,default=Path(get_local_work_root())/'_codex_feed_land_completion_20261021/prepared')
    parser.add_argument('--apply',action='store_true',help='Apply audited candidate updates; never mark reviewed')
    args=parser.parse_args()
    result=run(args.input,args.output,stage)
    if args.apply:
        if stage not in ('all','validate'):parser.error('--apply requires complete validation')
        result['application']=apply_candidate(args.input,args.output)
    print(json.dumps(result,ensure_ascii=False,indent=2))
