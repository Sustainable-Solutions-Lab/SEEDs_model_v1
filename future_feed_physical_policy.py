"""Entry audit for explicitly sourced future ration quality and intake changes.

Historical quantities and physical herd/output allocations remain references.
Small-ruminant/camel diets retain their old absolute DE and CP requirements;
they do not acquire an unsupported new demographic energy budget. Swine CP
uses the maximum UMN starter example (24% as fed, explicit 90% DM proxy), not
a finishing-stage minimum. This is not amino-acid/mineral certification.
"""
import hashlib
import json

import numpy as np
import pandas as pd

from ruminant_joint_energy import NE_KEYS, required_gross_energy

MODE = 'sourced_physical_quality_v1'
DONKEY_POLICY = 'original_DE_CP_nondilution_forage55pct'
CHICKEN_POLICY = 'FAO_NRC_chicken_stage_max_CP23pct_DM90pct_ME3200kcal_kg'
FILES = {'physical_energy_budgets.csv', 'source_nutrition_requirements.csv',
         'physical_policy_sources.json'}
KEY = ['M49_Country_Code', 'livestock_commodity']


def audit_physical_moments(directory, accounts, recipe, nutrient_map, evidence):
    """Validate policy inputs once, then replay actual per-product nutrients."""
    sources = json.loads((directory/'physical_policy_sources.json').read_text())
    hashes = set(evidence['input_hashes'].values())
    for name in ('physical_energy_budgets.csv', 'source_nutrition_requirements.csv'):
        actual = hashlib.sha256((directory/name).read_bytes()).hexdigest()
        if actual != sources.get(name) or actual not in hashes:
            raise ValueError('Unpinned physical feed policy source: '+name)
    if (sources.get('pig_stage_source_sha256') not in hashes
            or sources.get('pig_policy') != 'UMN_stage_max_CP24pct_DM90pct_ME1500kcal_lb'):
        raise ValueError('Unpinned or unsupported swine stage policy')
    donkey_policy = sources.get('donkey_policy')
    if donkey_policy is not None and (donkey_policy != DONKEY_POLICY
            or sources.get('donkey_forage_source_sha256') not in hashes):
        raise ValueError('Unpinned or unsupported donkey quality policy')
    chicken_policy = sources.get('chicken_policy')
    if chicken_policy is not None and (chicken_policy != CHICKEN_POLICY
            or sources.get('chicken_stage_source_sha256') not in hashes):
        raise ValueError('Unpinned or unsupported chicken stage policy')
    budgets = pd.read_csv(directory/'physical_energy_budgets.csv')
    sk = ['M49_Country_Code', 'species']
    numbers = budgets[list(NE_KEYS)].to_numpy(float)
    known = pd.MultiIndex.from_frame(accounts[sk].drop_duplicates())
    if (budgets.duplicated(sk).any() or not budgets.species.isin(['Cattle', 'Buffalo']).all()
            or not pd.MultiIndex.from_frame(budgets[sk]).isin(known).all()
            or not np.isfinite(numbers).all() or (numbers < 0).any()
            or (numbers.sum(axis=1) <= 0).any()):
        raise ValueError('Invalid independent physical net-energy budgets')
    budgets = budgets.set_index(sk).to_dict('index')
    requirements = pd.read_csv(directory/'source_nutrition_requirements.csv')
    if (requirements.lower.isna().any() or requirements.upper.isna().any()
            or (requirements.lower > requirements.upper).any()):
        raise ValueError('Invalid source nutrient requirements')
    reference = accounts.assign(biological_dm=accounts.annual_total_dmi_kg-accounts.industrial_2020_dm_kg)
    species_dm = reference.groupby(sk).biological_dm.sum().to_dict()
    rows = []
    herbivores = {'Cattle', 'Buffalo', 'Sheep', 'Goats', 'Camel', 'Llamas', 'Horses', 'Asses', 'Mules'}
    for (country, animal), group in recipe.groupby(KEY):
        species = group.species.iloc[0]
        nutrients = (['gross_energy', 'digestible_energy', 'protein'] if species in herbivores else
                     ['protein_monogastric', 'pig_ME' if species == 'Pigs' else 'chicken_ME'])
        before_mass = group.dm_kg.to_numpy()
        after_mass = (group.future_source_share_of_original_total_DMI*group.annual_total_dmi_kg).to_numpy()
        before, after = {}, {}
        for nutrient in ['DMI']+nutrients:
            coefficient = (np.ones(len(group)) if nutrient == 'DMI' else np.array([
                nutrient_map[country, species, material, nutrient] for material in group.material]))
            before[nutrient] = float(coefficient @ before_mass)
            after[nutrient] = float(coefficient @ after_mass)
        if before['DMI'] <= 0 or after['DMI'] <= 0:
            raise ValueError(f'Nonpositive biological ration: {country}/{animal}')
        bounds = {name: (before[name], before[name], 'exact_original', '') for name in before}
        required_ge = np.nan
        if (country, species) in budgets:
            allocation = before['DMI']/species_dm[country, species]
            needs = {name: budgets[country, species][name]*allocation for name in NE_KEYS}
            digestibility = after['digestible_energy']/after['gross_energy']
            if not .50-1e-9 <= digestibility <= .85+1e-9:
                raise ValueError(f'Future physical energy digestibility outside source domain: {country}/{animal}')
            required_ge = required_gross_energy(needs, min(.85, max(.50, digestibility)))
            source = sources['physical_energy_budgets.csv']
            bounds.update(DMI=(0., before['DMI'], 'physical_DMI_upper', source),
                gross_energy=(required_ge, np.inf, 'IPCC_actual_digestibility', source),
                digestible_energy=(0., np.inf, 'IPCC_actual_digestibility', source))
        elif species in {'Sheep', 'Goats', 'Camel', 'Llamas'}:
            bounds.update(DMI=(0., before['DMI'], 'DE_CP_nondilution', ''),
                gross_energy=(0., before['gross_energy'], 'DE_CP_nondilution', ''),
                digestible_energy=(before['digestible_energy'], np.inf, 'DE_CP_nondilution', ''))
        elif species == 'Asses' and donkey_policy:
            source = sources['donkey_forage_source_sha256']
            bounds.update(DMI=(0., before['DMI'], 'donkey_DE_CP_nondilution', source),
                gross_energy=(0., before['gross_energy'], 'donkey_DE_CP_nondilution', source),
                digestible_energy=(before['digestible_energy'], np.inf, 'donkey_DE_CP_nondilution', source))
            forage = np.array([nutrient_map[country, species, material, 'forage_share']
                               for material in group.material])
            before['forage_share'] = float(forage @ before_mass)
            after['forage_share'] = float(forage @ after_mass)
            bounds['forage_share'] = (.55*after['DMI'], np.inf, 'donkey_forage55pct_screen', source)
        elif species == 'Pigs':
            req = requirements[requirements.M49_Country_Code.eq(country)
                               & requirements.group.eq(group['group'].iloc[0])
                               & requirements.nutrient.eq('protein_monogastric')]
            absolute = req[req.basis.eq('annual_total')]
            relative = req[req.basis.ne('annual_total')]
            floor = max(.24/.9, float(relative.lower.max()) if len(relative) else 0.,
                        float(absolute.lower.max())/before['DMI'] if len(absolute) else 0.)
            source = sources['pig_stage_source_sha256']
            if before['protein_monogastric']/before['DMI'] > floor:
                bounds['protein_monogastric'] = (floor*before['DMI'], before['protein_monogastric'],
                                                'UMN_stage_maximum_CP_floor', source)
            upper = 1500.*4.184/.45359237/.9/1000.*before['DMI']
            if before['pig_ME'] <= upper:
                bounds['pig_ME'] = (before['pig_ME'], upper, 'sourced_nondilution_band', source)
        elif species == 'Chicken' and chicken_policy:
            req = requirements[requirements.M49_Country_Code.eq(country)
                               & requirements.group.eq(group['group'].iloc[0])
                               & requirements.nutrient.eq('protein_monogastric')]
            absolute = req[req.basis.eq('annual_total')]
            relative = req[req.basis.ne('annual_total')]
            # FAO/NRC Table 1 explicitly uses a 90%-DM diet. Use the highest
            # chicken-stage CP level, retaining stricter whole-flock needs.
            floor = max(.23/.9, float(relative.lower.max()) if len(relative) else 0.,
                        float(absolute.lower.max())/before['DMI'] if len(absolute) else 0.)
            source = sources['chicken_stage_source_sha256']
            if before['protein_monogastric']/before['DMI'] > floor:
                bounds['protein_monogastric'] = (floor*before['DMI'], before['protein_monogastric'],
                                                'FAO_NRC_chicken_stage_maximum_CP_floor', source)
            upper = 3200.*4.184/1000./.9*before['DMI']
            if before['chicken_ME'] <= upper:
                bounds['chicken_ME'] = (before['chicken_ME'], upper,
                                        'FAO_NRC_chicken_energy_nondilution_band', source)
        for nutrient, (lower, upper, rule, source) in bounds.items():
            tolerance = max(.001, abs(before[nutrient])*1e-8)
            if after[nutrient] < lower-tolerance or after[nutrient] > upper+tolerance:
                raise ValueError(f'Future physical ration violates {rule}: {country}/{animal}/{nutrient}')
            rows.append(dict(M49_Country_Code=country, livestock_commodity=animal, nutrient=nutrient,
                original_reference_total=before[nutrient], candidate_total=after[nutrient],
                conservation_rule=rule, source_lower_total=lower, source_upper_total=upper,
                calibration_source_id=source, actual_required_GE_MJ=required_ge))
    return rows
