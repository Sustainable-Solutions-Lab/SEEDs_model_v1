"""Freeze resolved DMI, ingredient and spatial inputs as a coherent candidate.

This command builds a reviewable isolated bundle. It does not mark unresolved
physical inventories, external feed resources or trade origins as reviewed.
"""
from pathlib import Path
import argparse,json,shutil
from feed_land_preparation import run,apply_candidate,write_json
from dmi_reference import file_hash,load_reference


def prepare(bundle, dmi, sources, land, output):
    bundle,dmi,sources,land,output=map(Path,(bundle,dmi,sources,land,output))
    if output.resolve()==bundle.resolve():raise ValueError('Use an isolated output; publish after validation')
    shutil.copytree(bundle,output,dirs_exist_ok=True,ignore=shutil.ignore_patterns('_previous','before_apply'))
    for p in dmi.iterdir():
        if p.is_file():shutil.copy2(p,output/'dmi_2020'/p.name)
    shutil.copy2(dmi/'intake_ready_2020.csv',output/'intake.csv')
    manifest=json.loads((output/'manifest.json').read_text(encoding='utf-8-sig'))
    validation=json.loads((dmi/'validation.json').read_text(encoding='utf8'))
    manifest['dmi_preparation'].update({k:v for k,v in validation.items() if not k.endswith('_hashes')})
    manifest['status']='candidate_incomplete'
    manifest['require_base_resource_closure']=True
    if (land/'feed_origin_land.csv').is_file():
        manifest['require_origin_land_account']=True
    for name in ['land.csv','feed_origin_land.csv']:
        if (land/name).is_file():shutil.copy2(land/name,output/name)
    write_json(manifest,output,'manifest.json')
    dest=output/'resolved_inputs';dest.mkdir(exist_ok=True)
    # Named land outputs can supersede the earlier ingredient-only origin table.
    chosen={p.name:p for folder in [sources,land] for p in folder.glob('*.csv')}
    for name,p in chosen.items():shutil.copy2(p,dest/name)
    history=land/'historical_fixed_supply_2020.csv'
    if history.is_file():
        # Preserve the authorized reference on future S0_69 rebuilds, including
        # when DMI or recipes are revised. Never silently recalibrate its cap.
        (output/'supplemental').mkdir(exist_ok=True)
        shutil.copy2(history,output/'supplemental'/history.name)
    for folder in [sources,land]:
        for p in folder.glob('*.json'):shutil.copy2(p,dest/p.name)
    meta=dict(version='SEEDS_feed_land_resolution_20261022_v1',
        dmi_accounts_sha256=file_hash(dmi/'intake_accounts_2020.csv'),
        outputs={n:file_hash(dest/n) for n in chosen},
        scientific_review=dict(positive_product_DMI='source_based_estimate_with_declared_demographic_and_regional_proxies',
            ingredient_composition='mass_closed_frozen_categories_and_explicit_recipe_priors',
            spatial_eligibility='conservative_present_climate_policy_with_coverage_bounds',
            physical_herds_and_nonmarket_supply='separate_gates_preserved'),
        whole_bundle_reviewed=False)
    resource_validation=land/'resource_validation.json'
    if resource_validation.exists():
        resources=json.loads(resource_validation.read_text(encoding='utf8'))
        meta['resource_source_hashes']=resources.get('source_hashes',{})
        meta['resource_implementation_sha256']=resources.get('implementation_sha256')
        meta['calibration_implementation_hashes']=resources.get('calibration_implementation_hashes',{})
        if resources.get('reference_calibration_policy'):
            meta['scientific_review']['reference_calibration']=resources['reference_calibration_policy']
            meta['scientific_review']['ingredient_composition']='mass_closed_source_resolved_recipe; see_reference_calibration_policy_for_preserved_and_adjusted_categories'
        if resources.get('historical_fixed_supply_policy'):
            meta['scientific_review']['supplements_and_food_waste']=resources['historical_fixed_supply_policy']
    write_json(meta,dest,'manifest.json')
    prepared=output.parent/(output.name+'_diagnostics')
    run(output,prepared,'all');apply_candidate(output,prepared)
    ref=load_reference(output)
    summary=dict(accepted_accounts=len(ref.intake),positive_product_dmi_gaps=int((ref.accounts.output_t_2020.gt(0)&~ref.accounts.annual_total_dmi_kg.gt(0)).sum()),
        remaining_activity_scope_gaps=len(ref.gaps),egg_gaps=len(ref.egg_gaps),
        output=str(output),status='candidate_incomplete')
    write_json(summary,output.parent,'resolution_stage_validation.json');return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','dmi','sources','land','output']:p.add_argument('--'+name,type=Path,required=True)
    x=p.parse_args();print(json.dumps(prepare(x.bundle,x.dmi,x.sources,x.land,x.output),indent=2))
