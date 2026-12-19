"""Conserved biological processing supply and nutrient-safe feed allocation.

The processing share is an explicit reference technology, not a yield applied
to all crop production. Its input is a partition of nonfeed domestic use plus
exports (primary-equivalent units). Input is already in the commodity balance;
it must not be charged a second time. Industrial materials are out of scope.
"""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import pandas as pd

from pasture_luc_accounts import normalize_m49

SCHEMA = 'processing_feed_supply_v1'
POLICIES = {'static_reference_shares', 'fixed_reference', 'processing_trade_priority'}
ALLOCATION_SCOPES = {'concentrate', 'all_biological'}
NUTRITION_POLICIES = {'conserve_candidate', 'source_energy_nondilution'}


def static_reference_feed(bundle):
    """Compile the validated historical diet, without solving an allocation.

    Raw grain in the source partition is already NET of coproducts. Do not
    subtract a second grain credit, or assume unlike feeds are nutritionally
    interchangeable kilogram for kilogram. The complete historical diet and
    its nutrient densities remain fixed; scenario intake/productivity factors
    are applied once by the existing product-feed coefficient builder.

    Future coproduct quantities are an exogenous fixed-recipe provision, not
    a prediction of processing or trade and not a fixed 2020 tonnage ceiling.
    """
    keys = ['M49_Country_Code', 'livestock_commodity']
    intake = bundle.frames['intake.csv'].set_index(keys)
    sources = bundle.frames['feed_sources.csv'].copy()
    sources['reference_dm_kg'] = [
        float(intake.loc[(c, a), 'annual_total_dmi_kg'])*float(share)
        for c, a, share in sources[keys+['dm_share']].itertuples(index=False, name=None)]
    shares = sources.pivot_table(index=keys, columns='source_kind', values='dm_share',
                                aggfunc='sum', fill_value=0.).reindex(intake.index)
    accounts = intake[['activity_type', 'annual_total_dmi_kg']].copy()
    for kind in ('commodity_feed', 'coproduct'):
        accounts[kind+'_dm_kg'] = (shares.get(kind, 0.)*intake.annual_total_dmi_kg)
    accounts['concentrate_dm_kg'] = accounts.commodity_feed_dm_kg+accounts.coproduct_dm_kg
    accounts['raw_share_of_concentrate'] = np.divide(
        accounts.commodity_feed_dm_kg, accounts.concentrate_dm_kg,
        out=np.zeros(len(accounts)), where=accounts.concentrate_dm_kg.to_numpy()>0.)
    accounts['coproduct_share_of_concentrate'] = np.divide(
        accounts.coproduct_dm_kg, accounts.concentrate_dm_kg,
        out=np.zeros(len(accounts)), where=accounts.concentrate_dm_kg.to_numpy()>0.)
    accounts['additional_raw_credit_dm_kg'] = 0.
    accounts['policy'] = 'static_reference_shares'
    coproducts = sources.loc[sources.source_kind.eq('coproduct')].copy()
    # Source validation and historical capacity closure still occur at entry
    # and source_requirements_contract; this is a transparent accounting view.
    return accounts.reset_index(), coproducts


def allocation_recipe_inputs(bundle, *, nutrition_policy='conserve_candidate'):
    """Read already entry-validated nutrients without changing pinned evidence.

    Historical candidates pin the validator used in their calibration. Keep
    that validator byte-identical; the optional allocator reads its validated
    source tables instead of changing the original evidence implementation.
    """
    recipe = bundle.future_recipe
    directory = bundle.root/'future_recipe'
    keys = ['M49_Country_Code','species','material','nutrient']
    nutrients = pd.read_csv(directory/'nutrient_coefficients.csv', usecols=keys+['value_per_kg_DM'])
    requirements = pd.read_csv(directory/'future_quality_and_zero_prohibition_requirements.csv')
    if nutrition_policy not in NUTRITION_POLICIES:
        raise ValueError('Unsupported processing feed nutrition policy: '+str(nutrition_policy))
    energy_bounds = {}
    if nutrition_policy == 'source_energy_nondilution':
        if recipe.manifest.get('energy_calibration_mode') not in {
                'sourced_physical_quality_v1', 'sourced_pig_ME_nondilution_band_v1'}:
            raise ValueError('Source energy allocation requires an entry-validated energy policy')
        # Keep DMI, protein and ruminant GE exactly at the validated candidate.
        # Only allow energy improvements already admitted by its source policy.
        # At fixed GE, increasing DE/GE cannot increase the IPCC GE requirement;
        # the validated reference therefore remains a conservative lower bound.
        for (country, animal), audit in recipe.account_audit.groupby(
                ['M49_Country_Code', 'livestock_commodity'], sort=False):
            moments = audit.set_index('nutrient')
            for nutrient, row in moments.iterrows():
                rule = row.conservation_rule
                lower = float(row.candidate_total)
                upper = np.inf
                if nutrient == 'digestible_energy' and rule == 'IPCC_actual_digestibility':
                    upper = .85*float(moments.loc['gross_energy', 'candidate_total'])
                elif nutrient == 'digestible_energy' and rule in {
                        'DE_CP_nondilution', 'donkey_DE_CP_nondilution'}:
                    pass
                elif nutrient in {'pig_ME', 'chicken_ME'} and rule in {
                        'sourced_nondilution_band', 'FAO_NRC_chicken_energy_nondilution_band'}:
                    upper = float(row.source_upper_total)
                else:
                    continue
                if (not np.isfinite(lower) or lower < 0. or np.isnan(upper)
                        or upper < lower-max(.001, abs(lower)*1e-8)):
                    raise ValueError('Invalid validated source energy interval: '+str((country, animal, nutrient)))
                energy_bounds[country, animal, nutrient] = (lower, max(lower, upper))
    return SimpleNamespace(**vars(recipe), nutrient_map=nutrients.set_index(keys).value_per_kg_DM.to_dict(),
                           quality_requirements=requirements,
                           allocation_nutrition_policy=nutrition_policy,
                           allocation_energy_bounds=energy_bounds)


@dataclass(frozen=True)
class ProcessingFeedSupply:
    routes: pd.DataFrame
    pools: pd.DataFrame
    fingerprint: str
    manifest: dict


def load_processing_feed_supply(directory, supply, *, countries):
    """Validate external records once, including every baseline mass identity."""
    root = Path(directory)
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8-sig'))
    if (manifest.get('schema') != SCHEMA or manifest.get('reference_year') != 2020
            or manifest.get('input_account') != 'nonfeed_use_plus_exports_primary_equivalent'
            or manifest.get('external_trade_policy') != 'fixed_reference_net_flow'):
        raise ValueError('Unsupported processing/feed supply contract')
    for name in ('routes.csv', 'pools.csv'):
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != manifest['files_sha256'][name]:
            raise ValueError('Processing/feed source fingerprint changed: '+name)
    routes = pd.read_csv(root/'routes.csv', keep_default_na=False)
    pools = pd.read_csv(root/'pools.csv', keep_default_na=False)
    route_fields = ['country', 'route', 'parent_commodity', 'reference_input_t',
                    'reference_driver_t', 'input_dm_fraction', 'source_id']
    pool_fields = ['country', 'pool', 'route', 'kg_dm_per_t_input',
                   'production_dm_kg', 'imports_dm_kg', 'exports_dm_kg',
                   'stock_change_dm_kg', 'competing_uses_dm_kg',
                   'reference_available_dm_kg', 'source_id']
    for frame, fields in ((routes, route_fields), (pools, pool_fields)):
        if not set(fields) <= set(frame):
            raise ValueError('Incomplete processing/feed source fields')
        frame['country'] = frame.country.map(normalize_m49)
        if frame.source_id.str.strip().eq('').any():
            raise ValueError('Processing/feed records require source attribution')
    if routes.duplicated(['country', 'route']).any() or pools.duplicated(['country', 'pool']).any():
        raise ValueError('Duplicate processing route or physical coproduct pool')
    rn = ['reference_input_t', 'reference_driver_t', 'input_dm_fraction']
    pn = ['kg_dm_per_t_input', 'production_dm_kg', 'imports_dm_kg', 'exports_dm_kg',
          'stock_change_dm_kg', 'competing_uses_dm_kg', 'reference_available_dm_kg']
    for frame, fields in ((routes, rn), (pools, pn)):
        for field in fields:
            frame[field] = pd.to_numeric(frame[field], errors='raise')
        if not np.isfinite(frame[fields].to_numpy()).all():
            raise ValueError('Nonfinite processing/feed quantity')
        positive = [f for f in fields if f != 'stock_change_dm_kg']
        if frame[positive].lt(0).any().any():
            raise ValueError('Negative processing/feed quantity')
    if (routes[rn].le(0).any().any() or routes.input_dm_fraction.gt(1).any()):
        raise ValueError('Processing input and driver must be positive with DM fraction <= 1')
    routes['input_share'] = routes.reference_input_t/routes.reference_driver_t
    if routes.groupby(['country', 'parent_commodity']).input_share.sum().gt(1+1e-12).any():
        raise ValueError('Processing routes spend the same nonfeed/export input more than once')
    lookup = routes.set_index(['country', 'route'])
    linked = pools[pools.route.ne('')]
    if not pd.MultiIndex.from_frame(linked[['country', 'route']]).isin(lookup.index).all():
        raise ValueError('Coproduct references a missing processing route')
    if pools.loc[pools.route.eq(''), 'kg_dm_per_t_input'].ne(0).any():
        raise ValueError('Fixed production cannot also receive a processing coefficient')
    yields = linked.groupby(['country', 'route']).kg_dm_per_t_input.sum()
    if (yields > 1000*lookup.input_dm_fraction.reindex(yields.index)+1e-9).any():
        raise ValueError('Processing outputs exceed raw input dry matter')
    for row in linked.itertuples(index=False):
        expected = row.kg_dm_per_t_input*lookup.loc[(row.country, row.route), 'reference_input_t']
        if not np.isclose(expected, row.production_dm_kg, rtol=1e-10, atol=.001):
            raise ValueError('Processing output does not reconstruct source production')
    balance = (pools.production_dm_kg+pools.imports_dm_kg-pools.exports_dm_kg
               -pools.stock_change_dm_kg-pools.competing_uses_dm_kg)
    if not np.allclose(balance, pools.reference_available_dm_kg, rtol=1e-10, atol=.001):
        raise ValueError('Coproduct gross supply, trade, stocks and uses do not conserve mass')
    # This reference is reconciled once by the preparer. A future solver may
    # neither replace a missing value with zero nor add the old net cap again.
    existing = supply[supply.source_kind.eq('coproduct')].copy()
    existing['country'] = existing.M49_Country_Code.map(normalize_m49)
    existing = existing.set_index(['country', 'source_item'])
    covered = pools.set_index(['country', 'pool'])
    common = existing.index.intersection(covered.index)
    before = (existing.exogenous_available_dm_kg-existing.other_uses_dm_kg).reindex(common)
    if not np.allclose(before, covered.reference_available_dm_kg.reindex(common), rtol=1e-10, atol=.001):
        raise ValueError('Processing contract changes an existing 2020 feed capacity')
    requested = {normalize_m49(c) for c in countries}
    if not requested <= set(manifest['countries']):
        raise ValueError('Processing contract lacks requested countries')
    # Recompute the net outside-domain flow for the selected country scope;
    # a regional run cannot import the full world's baseline residual.
    routes = routes[routes.country.isin(requested)].copy()
    pools = pools[pools.country.isin(requested)].copy()
    return ProcessingFeedSupply(routes, pools, hashlib.sha256(
        (root/'manifest.json').read_bytes()).hexdigest(), manifest)


def add_processing_supply(model, contract, drivers, *, years, qty_scale=1.):
    """Return kg-DM availability; trade is one signed flow per country/pool."""
    import gurobipy as gp
    throughput, availability, flows, output, balance_rows = {}, {}, {}, {}, {}
    for year in years:
        for row in contract.routes.itertuples(index=False):
            key = (row.country, row.parent_commodity, year)
            if key not in drivers:
                raise ValueError('Processing input has no nonfeed/export market account: '+str(key))
            value = model.addVar(lb=0., name=f'processing_input[{row.country},{row.route},{year}]')
            model.addConstr(value == row.input_share*drivers[key],
                            name=f'processing_input_balance[{row.country},{row.route},{year}]')
            throughput[row.country, row.route, year] = value
        for row in contract.pools.itertuples(index=False):
            key = (row.country, year, 'coproduct', row.pool)
            flow = model.addVar(lb=-gp.GRB.INFINITY,
                                name=f'coproduct_net_import[{row.country},{row.pool},{year}]')
            flows[key] = flow
            generated = (row.kg_dm_per_t_input*qty_scale*throughput[row.country, row.route, year]
                         if row.route else gp.LinExpr(row.production_dm_kg))
            output[key] = generated
            # The signed stock change and competing uses retain their declared
            # historical quantities. Neither food nor other uses get a credit.
            availability[key] = (generated + 1000*qty_scale*flow
                                 -row.stock_change_dm_kg-row.competing_uses_dm_kg)
        for pool, group in contract.pools.groupby('pool', sort=False):
            external = float((group.imports_dm_kg-group.exports_dm_kg).sum())/(1000*qty_scale)
            balance_rows[pool, year] = model.addConstr(
                gp.quicksum(flows[c, year, 'coproduct', pool] for c in group.country) == external,
                name=f'coproduct_trade_balance[{pool},{year}]')
    return dict(availability=availability, throughput=throughput, net_import=flows,
                production_dm_kg=output, trade_balance=balance_rows)


def add_concentrate_allocation(model, recipe, qs, *, year, multipliers, qty_scale=1.,
                              allocation_scope='concentrate'):
    """Allocate eligible feed within the explicitly selected biological scope.

    Conserve account DMI, protein and species-specific energy moments. Retain
    all original quality/prohibition inequalities. This is a linear allocation
    within the already validated recipe's ingredient eligibility, with no
    1-to-1 mass substitution assumed for unlike nutrient densities.
    """
    import gurobipy as gp
    if allocation_scope not in ALLOCATION_SCOPES:
        raise ValueError('Unsupported processing feed allocation scope: '+str(allocation_scope))
    frame = recipe.materials
    nutrients = recipe.nutrient_map
    requirements = recipe.quality_requirements
    energy_bounds = getattr(recipe, 'allocation_energy_bounds', {})
    variables, primary, coproduct = {}, {}, {}
    nonmarket, forage_dm, pasture_dm = {}, {}, {}
    raw = gp.LinExpr(0.)
    herbivores = {'Cattle', 'Buffalo', 'Sheep', 'Goats', 'Camel', 'Llamas', 'Horses', 'Asses', 'Mules'}
    for (country, animal), group in frame.groupby(['M49_Country_Code', 'livestock_commodity'], sort=False):
        chosen = (group if allocation_scope == 'all_biological' else
                  group[group.source_kind.isin(['commodity_feed', 'coproduct'])])
        if chosen.source_kind.eq('external_supplement').any():
            raise ValueError('Industrial supplements cannot enter biological allocation')
        if chosen.empty:
            continue
        row = group.iloc[0]
        multiplier = multipliers[country, animal, year]
        activity = (float(row.annual_total_dmi_kg)/float(row.output_t_2020)/1000*qs[country, animal, year]
                    if row.activity_type == 'product' else
                    gp.LinExpr(float(row.annual_total_dmi_kg)/(1000*qty_scale))) * multiplier
        # Solve in reference-DMI coordinates so small national herds retain
        # the same nutrient accuracy as large herds; outputs remain scaled t DM.
        unit_scale = float(row.annual_total_dmi_kg)/(1000*qty_scale)
        normalized_activity = activity/unit_scale
        old = chosen.future_source_share_of_original_total_DMI.to_numpy()
        values = []
        for index, material in chosen.iterrows():
            value = model.addVar(lb=0., name=f'processing_feed_reference_share[{country},{animal},{index},{year}]')
            mass = value*unit_scale
            variables[index, year] = mass
            values.append(value)
            if material.source_kind == 'commodity_feed':
                key = (country, material.feed_commodity, year)
                primary[key] = primary.get(key, gp.LinExpr(0.)) + mass/float(material.primary_commodity_DM_fraction)
                raw += mass
            elif material.source_kind == 'coproduct':
                key = (country, year, 'coproduct', material.source_item)
                coproduct[key] = coproduct.get(key, gp.LinExpr(0.)) + mass*(1000*qty_scale)
            elif material.source_kind == 'pasture':
                key = (country, year)
                pasture_dm[key] = pasture_dm.get(key, gp.LinExpr(0.)) + mass*(1000*qty_scale)
            else:
                key = (country, year, material.source_kind, material.source_item)
                destination = forage_dm if material.source_kind == 'cultivated_forage' else nonmarket
                destination[key] = destination.get(key, gp.LinExpr(0.)) + mass*(1000*qty_scale)
        species = str(row.species)
        conserved = (['DMI', 'protein', 'gross_energy', 'digestible_energy'] if species in herbivores
                     else ['DMI', 'protein_monogastric', 'pig_ME' if species == 'Pigs' else 'chicken_ME'])
        conserved_dm_share = float(np.sum(old))
        for nutrient in conserved:
            coeff = np.ones(len(chosen)) if nutrient == 'DMI' else np.array([
                nutrients[country, species, m, nutrient] for m in chosen.material])
            bounds = energy_bounds.get((country, animal, nutrient))
            if bounds is None:
                target = float(coeff@old)
                # Subtract a multiple of the retained DMI equality. Nutrient
                # deviations avoid repeating a large output-to-herd coefficient
                # in every moment, without changing the admissible recipes.
                center = target/conserved_dm_share if nutrient != 'DMI' and conserved_dm_share else 0.
                model.addConstr(gp.LinExpr(coeff-center, values)
                                == (target-center*conserved_dm_share)*normalized_activity,
                                name=f'processing_feed_moment[{country},{animal},{nutrient},{year}]')
            else:
                fixed_energy = sum(nutrients[country, species, material.material, nutrient]
                    *material.future_source_share_of_original_total_DMI
                    for material in group.loc[~group.index.isin(chosen.index)].itertuples())
                for side, limit in zip(('min', 'max'), bounds):
                    if np.isfinite(limit):
                        target_share = limit/float(row.annual_total_dmi_kg)-fixed_energy
                        center = target_share/conserved_dm_share if conserved_dm_share else 0.
                        expression = gp.LinExpr(coeff-center, values)
                        target = (target_share-center*conserved_dm_share)*normalized_activity
                        model.addConstr(expression >= target if side == 'min' else expression <= target,
                            name=f'processing_feed_energy_{side}[{country},{animal},{nutrient},{year}]')
        fixed = group[~group.index.isin(chosen.index)]
        fixed_share = fixed.future_source_share_of_original_total_DMI.to_numpy()
        total_share = float(group.future_source_share_of_original_total_DMI.sum())
        reqs = requirements[requirements.M49_Country_Code.eq(country)&requirements.group.eq(row['group'])]
        for req in reqs.itertuples(index=False):
            coeff = np.array([nutrients[country, species, m, req.nutrient] for m in chosen.material])
            outside = sum(nutrients[country, species, m, req.nutrient]*s for m,s in zip(fixed.material,fixed_share))
            denominator = 0. if req.basis == 'annual_total' else total_share
            for side, bound in (('min', req.lower), ('max', req.upper)):
                if np.isfinite(bound):
                    target_share = float(bound)*denominator-outside
                    center = target_share/conserved_dm_share if conserved_dm_share else 0.
                    expression = gp.LinExpr(coeff-center, values)
                    target = (target_share-center*conserved_dm_share)*normalized_activity
                    model.addConstr(expression >= target if side == 'min' else expression <= target,
                                    name=f'processing_feed_quality_{side}[{country},{animal},{req.nutrient},{year}]')
    return dict(primary=primary, coproduct=coproduct, variables=variables, raw_objective=raw,
                nonmarket=nonmarket, forage_dm=forage_dm, pasture_dm=pasture_dm,
                allocation_scope=allocation_scope, energy_bounds=energy_bounds,
                nutrition_policy=getattr(recipe, 'allocation_nutrition_policy', 'conserve_candidate'))


def audit_concentrate_allocation(state, recipe, qs, *, year, multipliers, qty_scale=1.):
    """Replay the final allocation in physical kg/MJ at original recipe tolerances."""
    frame = recipe.materials.copy()
    factor = np.array([
        (float(qs[c, a, year].X)*qty_scale/float(row.output_t_2020)
         if row.activity_type == 'product' else 1.)*multipliers[c, a, year]
        for row in frame.itertuples(index=False)
        for c, a in [(row.M49_Country_Code, row.livestock_commodity)]])
    factor = pd.Series(factor, index=frame.index)
    frame['before_dm_kg'] = frame.future_source_share_of_original_total_DMI*frame.annual_total_dmi_kg*factor
    frame['after_dm_kg'] = frame.before_dm_kg
    for (index, t), expression in state['variables'].items():
        if t == year:
            frame.loc[index, 'after_dm_kg'] = float(expression.getValue())*qty_scale*1000
    nutrients = recipe.nutrient_map
    requirements = recipe.quality_requirements
    herbivores = {'Cattle', 'Buffalo', 'Sheep', 'Goats', 'Camel', 'Llamas', 'Horses', 'Asses', 'Mules'}
    checks = []
    for (country, animal), group in frame.groupby(['M49_Country_Code', 'livestock_commodity']):
        first = group.iloc[0]
        species = first.species
        conserved = (['DMI', 'protein', 'gross_energy', 'digestible_energy'] if species in herbivores
                     else ['DMI', 'protein_monogastric', 'pig_ME' if species == 'Pigs' else 'chicken_ME'])
        for nutrient in conserved:
            coefficients = np.ones(len(group)) if nutrient == 'DMI' else np.array([
                nutrients[country, species, material, nutrient] for material in group.material])
            before = float(coefficients@group.before_dm_kg)
            after = float(coefficients@group.after_dm_kg)
            bounds = state.get('energy_bounds', {}).get((country, animal, nutrient))
            if bounds is not None:
                activity = factor[group.index[0]]
                for side, limit in zip(('min', 'max'), bounds):
                    if not np.isfinite(limit):
                        continue
                    limit *= activity
                    violation = max(0., limit-after if side == 'min' else after-limit)
                    tolerance = max(.001, abs(limit)*1e-8)
                    checks.append(dict(country=country, animal=animal, year=year,
                        check=f'{nutrient}_source_{side}', before=limit, after=after,
                        violation=violation, tolerance=tolerance, passed=violation<=tolerance))
                continue
            tolerance = max(.001, abs(before)*1e-8)
            checks.append(dict(country=country, animal=animal, year=year, check=nutrient,
                before=before, after=after, violation=abs(after-before), tolerance=tolerance,
                passed=abs(after-before)<=tolerance))
        reqs = requirements[requirements.M49_Country_Code.eq(country)&requirements.group.eq(first['group'])]
        for req in reqs.itertuples(index=False):
            after = sum(nutrients[country, species, material, req.nutrient]*dm
                        for material, dm in zip(group.material, group.after_dm_kg))
            denominator = 0. if req.basis == 'annual_total' else float(group.before_dm_kg.sum())
            for side, bound in [('min', req.lower), ('max', req.upper)]:
                if not np.isfinite(bound):
                    continue
                limit = float(bound)*denominator
                violation = max(0., limit-after if side == 'min' else after-limit)
                tolerance = max(.001, abs(limit)*1e-8)
                checks.append(dict(country=country, animal=animal, year=year, check=f'{req.nutrient}_{side}',
                    before=limit, after=after, violation=violation, tolerance=tolerance,
                    passed=violation<=tolerance))
    checks = pd.DataFrame(checks)
    summary = dict(accounts=int(frame.groupby(['M49_Country_Code', 'livestock_commodity']).ngroups),
        checks=len(checks), violations=int((~checks.passed).sum()),
        minimum_material_dm_kg=float(frame.after_dm_kg.min()),
        passed=bool(checks.passed.all() and frame.after_dm_kg.min()>=-.001))
    return checks, summary


def processing_feed_audit(state, contract, *, qty_scale=1.):
    """Export actual processing, leftover output, trade and feed allocation."""
    def value(expression):
        return float(expression.X) if hasattr(expression, 'X') else float(expression.getValue())
    route_rows, pool_rows = [], []
    route_lookup = contract.routes.set_index(['country', 'route'])
    for (country, route, year), variable in state['throughput'].items():
        row = route_lookup.loc[country, route]
        amount = value(variable)*qty_scale
        rate = float(contract.pools.loc[contract.pools.country.eq(country)&contract.pools.route.eq(route),
                                         'kg_dm_per_t_input'].sum())
        route_rows.append(dict(country=country,route=route,year=year,input_t=amount,
            input_dm_kg=amount*1000*row.input_dm_fraction, coproduct_output_dm_kg=amount*rate,
            other_output_and_loss_dm_kg=amount*(1000*row.input_dm_fraction-rate),
            reference_input_t=row.reference_input_t, input_share=row.input_share))
    for key, expression in state['availability'].items():
        country, year, _, pool = key
        used = value(state['coproduct'].get(key, 0.)) if key in state['coproduct'] else 0.
        available = value(expression)
        pool_rows.append(dict(country=country,pool=pool,year=year,
            generated_dm_kg=value(state['production_dm_kg'][key]),
            net_import_dm_kg=value(state['net_import'][key])*1000*qty_scale,
            feed_available_dm_kg=available,feed_used_dm_kg=used,unused_dm_kg=available-used))
    return pd.DataFrame(route_rows), pd.DataFrame(pool_rows)
