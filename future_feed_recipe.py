"""Validate and load an explicitly sourced, fixed future biological feed recipe.

Validation is performed once at bundle entry. Diagnostic output quantities are
only a calibration anchor; market, land and emissions acceptance belong to the
main scenario solve. Industrial materials remain historical reference records.
"""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import numpy as np
import pandas as pd

KEY = ['M49_Country_Code', 'livestock_commodity']
SOURCE_KEY = KEY + ['source_kind', 'source_item']
SCHEMA = 'future_fixed_physical_recipe_candidate_20261027_v1'


def load_future_recipe(root, frames):
    directory = Path(root) / 'future_recipe'
    if not directory.exists():
        return None
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8-sig'))
    if (manifest.get('schema_version') != SCHEMA or manifest.get('reference_year') != 2020
            or manifest.get('target_year') != 2080
            or manifest.get('share_denominator') != 'original_2020_total_DMI'):
        raise ValueError('Unsupported fixed future feed recipe schema or year')
    required = {'accounts.csv', 'future_recipe_materials.csv', 'nutrient_coefficients.csv',
                'positive_2020_recipe_eligibility_reference.csv', 'zero_option_eligibility_evidence.csv',
                'industrial_materials_2020_reference.csv', 'source_evidence_manifest.json',
                'future_quality_and_zero_prohibition_requirements.csv', 'market_feed_links.csv',
                'future_capacities_at_diagnostic_Q.csv', 'diagnostic_Qs.csv'}
    from future_feed_physical_policy import MODE as PHYSICAL_MODE, FILES as PHYSICAL_FILES, audit_physical_moments
    energy_mode = manifest.get('energy_calibration_mode', 'conserve_original')
    if energy_mode not in {'conserve_original', 'sourced_pig_ME_nondilution_band_v1', PHYSICAL_MODE}:
        raise ValueError('Unsupported future recipe energy calibration mode')
    if energy_mode == 'sourced_pig_ME_nondilution_band_v1':
        required.add('energy_calibration.csv')
    if energy_mode == PHYSICAL_MODE:
        required.update(PHYSICAL_FILES)
    hashes = manifest['files_sha256']
    if not required <= set(hashes):
        raise ValueError('Future recipe lacks pinned input evidence: ' + str(sorted(required-set(hashes))))
    for name, expected in hashes.items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Future recipe file changed: ' + str(directory/name))
    evidence = json.loads((directory/'source_evidence_manifest.json').read_text())
    from provenance_paths import resolve_project_source
    for raw, expected in evidence['input_hashes'].items():
        path = resolve_project_source(raw)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Future recipe evidence source changed: ' + str(path))
    recipe = pd.read_csv(directory/'future_recipe_materials.csv', low_memory=False)
    accounts = pd.read_csv(directory/'accounts.csv')
    original = pd.read_csv(directory/'positive_2020_recipe_eligibility_reference.csv')
    industrial = pd.read_csv(directory/'industrial_materials_2020_reference.csv')
    options = pd.read_csv(directory/'zero_option_eligibility_evidence.csv')
    nutrients = pd.read_csv(directory/'nutrient_coefficients.csv', low_memory=False)
    requirements = pd.read_csv(directory/'future_quality_and_zero_prohibition_requirements.csv')
    market = pd.read_csv(directory/'market_feed_links.csv')
    numeric = ['dm_kg', 'annual_total_dmi_kg', 'candidate_future_dm_kg',
               'future_source_share_of_original_total_DMI', 'target_factor']
    if (not np.isfinite(recipe[numeric].to_numpy()).all() or recipe[numeric].lt(0).any().any()
            or recipe.annual_total_dmi_kg.le(0).any() or recipe.source_kind.eq('external_supplement').any()
            or not recipe.target_year.eq(2080).all() or not recipe.reference_year.eq(2020).all()):
        raise ValueError('Invalid future biological recipe quantities, years or industrial row')
    if accounts.duplicated(KEY).any() or recipe.duplicated(SOURCE_KEY+['material']).any():
        raise ValueError('Duplicate future feed account or material')
    active = pd.MultiIndex.from_frame(frames['intake.csv'][KEY])
    account_index = pd.MultiIndex.from_frame(accounts[KEY])
    if (not active.isin(account_index).all()
            or set(map(tuple,recipe[KEY].drop_duplicates().to_numpy()))!=set(map(tuple,accounts[KEY].to_numpy()))):
        raise ValueError('Future recipe misses active 2020 feed accounts')
    # Check all candidate accounts, then return only the bundle's selected countries.
    totals = recipe.groupby(KEY).future_source_share_of_original_total_DMI.sum()
    a = accounts.set_index(KEY)
    if not totals.index.equals(a.index):
        a = a.reindex(totals.index)
    expected = (a.annual_total_dmi_kg-a.industrial_2020_dm_kg)/a.annual_total_dmi_kg
    valid_totals = (totals.gt(0).all() and (totals <= expected+1e-8).all()
                    if energy_mode == PHYSICAL_MODE else np.allclose(totals, expected, rtol=0, atol=1e-8))
    if a.isna().all(axis=1).any() or not valid_totals:
        raise ValueError('Future biological source shares must exclude, and never refill, industrial mass')
    aligned = recipe.join(a[['annual_total_dmi_kg','target_factor']], on=KEY, rsuffix='_account')
    if (not np.allclose(aligned.annual_total_dmi_kg, aligned.annual_total_dmi_kg_account, rtol=1e-10, atol=.001)
            or not np.allclose(aligned.target_factor, aligned.target_factor_account, rtol=1e-10, atol=1e-12)):
        raise ValueError('Future material/account total DMI mismatch')
    # Unit recipes are explicit calibration inputs, including at zero output.
    # Validate the forward mass identity instead of dividing by target output;
    # the original per-unit nutrition, eligibility and DMI checks below still
    # apply when diagnostic activity is zero.
    scaled_dmi = aligned.annual_total_dmi_kg.to_numpy()*aligned.target_factor.to_numpy()
    declared_mass = aligned.candidate_future_dm_kg.to_numpy()
    expected_mass = aligned.future_source_share_of_original_total_DMI.to_numpy()*scaled_dmi
    tolerance = 1e-12*scaled_dmi + 1e-10*np.abs(declared_mass)
    if (np.abs(expected_mass-declared_mass) > tolerance).any():
        raise ValueError('Future shares do not retain calibrated intensity, including zero-target accounts')
    selected = accounts.loc[pd.MultiIndex.from_frame(accounts[KEY]).isin(active)].set_index(KEY)
    baseline = frames['intake.csv'].set_index(KEY).reindex(selected.index)
    if (not np.allclose(selected.annual_total_dmi_kg, baseline.annual_total_dmi_kg, rtol=1e-10, atol=.001)
            or not selected.activity_type.eq(baseline.activity_type).all()
            or not selected.species.eq(baseline.species).all()):
        raise ValueError('Future recipe was calibrated against a different 2020 intake ledger')
    product = selected.activity_type.eq('product')
    if not np.allclose(selected.loc[product,'output_t_2020'], baseline.loc[product,'output_t_2020'], rtol=1e-10, atol=.001):
        raise ValueError('Future recipe was calibrated against different 2020 product outputs')
    original_all = pd.concat([original, industrial], ignore_index=True)
    original_sources = original_all.groupby(SOURCE_KEY).dm_kg.sum()
    baseline_sources = frames['feed_sources.csv'].copy()
    reference = baseline.annual_total_dmi_kg.to_dict()
    baseline_sources['reconstructed_dm'] = [reference[c,l]*v for c,l,v in zip(
        baseline_sources.M49_Country_Code,baseline_sources.livestock_commodity,baseline_sources.dm_share)]
    historical = baseline_sources.groupby(SOURCE_KEY).reconstructed_dm.sum()
    if not np.allclose(historical, original_sources.reindex(historical.index), rtol=1e-9, atol=.001):
        raise ValueError('Future recipe original source quantities disagree with the 2020 bundle')
    # Source eligibility is same-country, same-product and material-specific.
    eligibility_keys = SOURCE_KEY + ['material']
    admitted = set(map(tuple, original[eligibility_keys].to_numpy()))
    added_keys = KEY + ['source_kind', 'pool', 'material']
    admitted.update(map(tuple, options[added_keys].to_numpy()))
    if not all(tuple(row) in admitted for row in recipe[eligibility_keys].to_numpy()):
        raise ValueError('Future material lacks reviewed species/account/source eligibility')
    historical_material = original.groupby(eligibility_keys).dm_kg.sum()
    recorded_material = recipe.set_index(eligibility_keys).dm_kg
    if not np.allclose(recorded_material, historical_material.reindex(recorded_material.index, fill_value=0.), rtol=1e-9, atol=.001):
        raise ValueError('Future recipe changed historical material quantities')
    nutrient_keys = ['M49_Country_Code','species','material','nutrient']
    if nutrients.duplicated(nutrient_keys).any() or not np.isfinite(nutrients.value_per_kg_DM).all():
        raise ValueError('Invalid or duplicate future nutrient coefficient')
    nutrient_map = nutrients.set_index(nutrient_keys).value_per_kg_DM.to_dict()
    energy_policy = {}
    if energy_mode == 'sourced_pig_ME_nondilution_band_v1':
        policy = pd.read_csv(directory/'energy_calibration.csv', keep_default_na=False)
        policy_keys = pd.MultiIndex.from_frame(policy[KEY])
        if (policy.empty or policy.duplicated(KEY).any() or not policy_keys.isin(account_index).all()
                or not policy.species.eq('Pigs').all() or not policy.nutrient.eq('pig_ME').all()
                or not np.isfinite(policy.upper_MJ_per_kg_DM).all() or policy.upper_MJ_per_kg_DM.le(0).any()
                or policy.source_id.str.strip().eq('').any()
                or not policy.source_sha256.isin(evidence['input_hashes'].values()).all()
                or not accounts.set_index(KEY).loc[policy_keys, 'species'].eq('Pigs').all()):
            raise ValueError('Invalid or unsourced future pig energy calibration policy')
        energy_policy = policy.set_index(KEY).to_dict('index')
    moment_rows = []
    quality_rows = []
    herbivores = {'Cattle','Buffalo','Sheep','Goats','Camel','Llamas','Horses','Asses','Mules'}
    if energy_mode == PHYSICAL_MODE:
        moment_rows = audit_physical_moments(directory, accounts, recipe, nutrient_map, evidence)
    else:
        for (country, animal), group in recipe.groupby(KEY):
            species = group.species.iloc[0]
            moments = (['gross_energy','digestible_energy','protein'] if species in herbivores else
                       ['protein_monogastric', 'pig_ME' if species=='Pigs' else 'chicken_ME'])
            for nutrient in ['DMI'] + moments:
                values = (np.ones(len(group)) if nutrient=='DMI' else np.array([
                    nutrient_map[(country, species, material, nutrient)] for material in group.material]))
                before = float(values @ group.dm_kg.to_numpy())
                after = float(values @ (group.future_source_share_of_original_total_DMI*group.annual_total_dmi_kg).to_numpy())
                policy = energy_policy.get((country, animal)) if nutrient == 'pig_ME' else None
                tolerance = max(.001, abs(before)*1e-8)
                upper = None
                if policy is not None:
                    # Old recipe ME is an estimated density, not a conserved mass.
                    # Explicit source-bounded recalibration may improve its energy;
                    # original DMI and protein, and every quality bound, stay hard.
                    upper = float(group.dm_kg.sum())*policy['upper_MJ_per_kg_DM']
                    if upper < before-tolerance or after < before-tolerance or after > upper+max(.001, abs(upper)*1e-8):
                        raise ValueError(f'Future recipe violates sourced energy nondilution band: {country}/{animal}')
                elif abs(after-before)>tolerance:
                    raise ValueError(f'Future recipe changes conserved account nutrient: {country}/{animal}/{nutrient}')
                moment_rows.append(dict(M49_Country_Code=country,livestock_commodity=animal,nutrient=nutrient,
                                        original_reference_total=before,candidate_total=after,
                                        conservation_rule='sourced_nondilution_band' if policy else 'exact_original',
                                        source_upper_total=upper,
                                        calibration_source_id=policy['source_id'] if policy else ''))
    groups = {(c,g): part for (c,g),part in recipe.groupby(['M49_Country_Code','group'])}
    for req in requirements.itertuples(index=False):
        if req.basis not in {'per_kg_DM','per_kg_basal_DM','annual_total'}:
            raise ValueError('Unsupported future nutrition requirement basis')
        if req.basis=='annual_total' and not (req.nutrient.startswith('restricted_') and req.upper==0):
            raise ValueError('A positive historical annual budget cannot become a future fixed cap')
        # Each account must satisfy the group's density bounds on its own, so
        # changing product quantities cannot break the aggregate nutrient ratio.
        for animal, group in groups[req.M49_Country_Code,req.group].groupby('livestock_commodity'):
            values = np.array([nutrient_map[(req.M49_Country_Code,s,m,req.nutrient)]
                               for s,m in zip(group.species,group.material)])
            density_mass = (group.future_source_share_of_original_total_DMI*group.annual_total_dmi_kg).to_numpy()
            amount = float(values @ density_mass)
            denominator = float(density_mass.sum()) if req.basis!='annual_total' else 1.
            value = amount/denominator if denominator else 0.
            if denominator and (value<req.lower-max(1e-8,abs(req.lower)*1e-8)
                                or value>req.upper+max(1e-8,abs(req.upper)*1e-8)):
                raise ValueError(f'Future recipe violates quality or zero prohibition: {req.M49_Country_Code}/{animal}/{req.nutrient}')
            quality_rows.append(dict(M49_Country_Code=req.M49_Country_Code,livestock_commodity=animal,
                                     group=req.group,nutrient=req.nutrient,value=value))
    selected_mask = pd.MultiIndex.from_frame(recipe[KEY]).isin(active)
    recipe = recipe.loc[selected_mask].copy()
    positive_materials = recipe.loc[recipe.future_source_share_of_original_total_DMI.gt(0)]
    supply_keys = set(map(tuple,frames['nonmarket_supply.csv'][['M49_Country_Code','source_kind','source_item']].to_numpy()))
    needed = positive_materials.loc[~positive_materials.source_kind.isin(['pasture','commodity_feed'])]
    if not all(tuple(row) in supply_keys for row in needed[['M49_Country_Code','source_kind','source_item']].to_numpy()):
        raise ValueError('Future nonmarket ingredient lacks a supply account')
    pasture_countries = set(positive_materials.loc[positive_materials.source_kind.eq('pasture'),'M49_Country_Code'])
    pasture_yield = frames['pasture_yield.csv'].set_index('M49_Country_Code').pasture_yield_kg_per_ha
    if any(c not in pasture_yield or not np.isfinite(pasture_yield[c]) or pasture_yield[c]<=0 for c in pasture_countries):
        raise ValueError('Future pasture ingredient lacks a positive effective pasture yield')
    # Confirm the exact resource parameters used by calibration are still the
    # model's parameters. Replaying diagnostic quantities is evidence only;
    # actual scenario quantities remain subject to the main-model hard bounds.
    from pasture_feed_contract import resolve_processing_supply
    capacities = pd.read_csv(directory/'future_capacities_at_diagnostic_Q.csv')
    cap_index = ['M49_Country_Code','source_kind','resource_pool']
    capacities = capacities.set_index(cap_index)
    supply = resolve_processing_supply(frames['nonmarket_supply.csv'])
    supply = supply.loc[~supply.source_kind.isin(['external_supplement','cultivated_forage'])].copy()
    supply = supply.rename(columns={'source_item':'resource_pool'}).set_index(cap_index)
    cap = capacities.reindex(supply.index)
    for runtime_name, evidence_name in [('exogenous_available_dm_kg','exogenous_available_dm_kg'),
            ('other_uses_dm_kg','other_uses_dm_kg'),('effective_kg_dm_per_t_parent_output','kg_dm_per_t_parent')]:
        if not np.allclose(supply[runtime_name],cap[evidence_name],rtol=1e-10,atol=.001):
            raise ValueError('Future recipe resource parameters differ from the model: '+runtime_name)
    if not supply.parent_commodity.eq(cap.parent_commodity).all():
        raise ValueError('Future recipe resource parent commodity differs from the model')
    qs = pd.read_csv(directory/'diagnostic_Qs.csv').set_index('variable').value.to_dict()
    parent_q = np.array([0. if p=='__exogenous__' else qs[f"Qs[{c},{p.replace(' ','_')},2080]"]
                        for (c,k,pool),p in zip(supply.index,supply.parent_commodity)])
    available = supply.exogenous_available_dm_kg-supply.other_uses_dm_kg+parent_q*supply.effective_kg_dm_per_t_parent_output
    if not np.allclose(available,cap.future_capacity_dm_kg,rtol=1e-10,atol=.001):
        raise ValueError('Future recipe diagnostic resource capacity cannot be reconstructed')
    use = recipe.groupby(['M49_Country_Code','source_kind','resource_pool']).candidate_future_dm_kg.sum()
    use = use.reindex(supply.index,fill_value=0.)
    if (use-available > np.maximum(.001,available.abs()*1e-8)).any():
        raise ValueError('Future recipe exceeds source resources at the diagnostic anchor')
    sources = recipe.groupby(SOURCE_KEY,as_index=False).future_source_share_of_original_total_DMI.sum().rename(
        columns={'future_source_share_of_original_total_DMI':'dm_share'})
    # Retain eligible zero-use biological pools too. Their accounting variables
    # must stay defined when calibration moves between admissible ingredients.
    sources['reference_year'] = 2020
    sources['source_id'] = 'fixed_future_recipe_2080;'+hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest()
    # These rows serve only as historical mass references. Runtime excludes them
    # for target-year DMI, source demand and supply constraints.
    historical_industrial = baseline_sources.loc[baseline_sources.source_kind.eq('external_supplement'),sources.columns]
    sources = pd.concat([sources,historical_industrial],ignore_index=True)
    # Normalize the future partition against its own explicit total. Historical
    # raw inputs remain unchanged; the industrial mass is still reference only.
    intake = frames['intake.csv'].copy()
    if energy_mode == PHYSICAL_MODE:
        bio = (recipe.future_source_share_of_original_total_DMI*recipe.annual_total_dmi_kg).groupby(
            [recipe[k] for k in KEY]).sum()
        future_total = bio + selected.industrial_2020_dm_kg.reindex(bio.index)
        original_total = baseline.annual_total_dmi_kg.reindex(bio.index)
        ratios = (future_total/original_total).to_dict()
        sources['dm_share'] /= [ratios[c,l] for c,l in sources[KEY].itertuples(index=False,name=None)]
        multiplier = np.array([ratios[c,l] for c,l in intake[KEY].itertuples(index=False,name=None)])
        for column in ['annual_total_dmi_kg','reference_total_dm_kg','annual_dmi_kg_per_head',
                       'feed_dm_kg_per_t_output','feed_dm_kg_per_kg_output']:
            if column in intake:
                intake[column] *= multiplier
        if 'source_id' in intake:
            intake['source_id'] = intake.source_id.astype(str)+';future_physical_quality_2080'
    crop = recipe.loc[recipe.source_kind.eq('commodity_feed')].copy()
    market = market[['M49_Country_Code','model_commodity','dm_fraction']].drop_duplicates()
    if market.duplicated(['M49_Country_Code','model_commodity']).any():
        raise ValueError('Conflicting primary feed dry-matter fractions')
    crop = crop.merge(market, left_on=['M49_Country_Code','feed_commodity'],
                      right_on=['M49_Country_Code','model_commodity'], how='left', validate='many_to_one')
    if (not np.isfinite(crop.dm_fraction).all() or not crop.dm_fraction.between(0,1,inclusive='right').all()
            or not np.allclose(crop.dm_fraction,crop.primary_commodity_DM_fraction,rtol=0,atol=1e-12)):
        raise ValueError('Future primary feed dry-matter fraction lacks matching source')
    crop['wet_share'] = crop.future_source_share_of_original_total_DMI/crop.dm_fraction
    # Eligibility defines the market universe; a zero chosen share only removes
    # physical use. Otherwise a recipe change silently changes cross-price
    # responses and the world-price closure in the downstream model.
    market_pairs = frozenset(zip(crop.M49_Country_Code, crop.feed_commodity))
    mix = crop.groupby(KEY+['feed_commodity'],as_index=False).agg(
        dm_share=('future_source_share_of_original_total_DMI','sum'),wet_share=('wet_share','sum'))
    mix = mix.loc[mix.dm_share.gt(0)].copy()
    mix['dm_fraction'] = mix.dm_share/mix.wet_share
    mix['dm_share'] /= mix.groupby(KEY).dm_share.transform('sum')
    mix = mix.drop(columns='wet_share')
    mix['reference_year'] = 2020
    mix['source_id'] = 'fixed_future_recipe_2080;'+hashlib.sha256((directory/'manifest.json').read_bytes()).hexdigest()
    return SimpleNamespace(target_year=2080,sources=sources,mix=mix,intake=intake,materials=recipe,manifest=manifest,
                           market_pairs=market_pairs,
                           account_audit=pd.DataFrame(moment_rows),quality_audit=pd.DataFrame(quality_rows),
                           resource_audit=pd.DataFrame({'diagnostic_use_dm_kg':use,'capacity_dm_kg':available}).reset_index())
