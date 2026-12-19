"""Explicit future BASE calibration shared by every subsequent scenario.

Historical observations are immutable. These factors are scenario assumptions,
not new observations or independently established agronomic potential.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math

from pasture_luc_accounts import normalize_m49


@dataclass(frozen=True)
class BaselineProductivity:
    sha256: str
    reference_year: int
    crops: dict
    forage: tuple
    resources: dict
    pasture: tuple = ()
    cultivated_forage: tuple = ()


def load_baseline_productivity(path):
    """Validate the external calibration once, at the pipeline entry."""
    if path is None:
        return BaselineProductivity('', 2020, {}, (), {})
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if data['schema'] != 'shared_base_productivity_v1' or data['reference_year'] != 2020:
        raise ValueError('Unsupported shared BASE productivity profile')
    groups = {}
    for group in ('crops', 'forage', 'resources', 'pasture', 'cultivated_forage'):
        entries = {}
        for original in (data.get(group, []) if group in {'pasture','cultivated_forage'} else data[group]):
            row = dict(original)
            row['country'] = normalize_m49(row['country'])
            year = row['year']
            factor = float(row['factor'])
            if int(year) != year or year <= data['reference_year']:
                raise ValueError('BASE calibration must name an explicit future year')
            if not math.isfinite(factor) or factor < 1 or not row['source_id'] or not row['assumption']:
                raise ValueError('Invalid BASE productivity factor or provenance')
            row.update(year=int(year), factor=factor)
            key = (row['country'], row['year'])
            if group == 'crops':
                key = (row['country'], row['commodity'], row['year'])
            if group == 'resources':
                if row['kind'] not in {'crop_residue', 'food_waste', 'unrepresented_primary_feed'}:
                    raise ValueError('Shared resource calibration cannot change industrial or coproduct accounts')
                key += (row['kind'], row['pool'])
                production = float(row['production_factor'])
                recovery = float(row['recovery_feed_factor'])
                if not all(math.isfinite(v) and v >= 1 for v in (production, recovery)) or not math.isclose(production * recovery, factor, rel_tol=1e-10):
                    raise ValueError('Resource factor must equal production times recovery/feed factors')
                fraction = row.get('reference_recovery_feed_fraction')
                if fraction is None:
                    if recovery != 1:
                        raise ValueError('Unknown recovery fraction cannot be increased without a physical bound')
                elif not 0 < float(fraction) <= 1 or float(fraction) * recovery > 1 + 1e-12:
                    raise ValueError('Recovery/feed fraction exceeds total generated residue')
            if key in entries:
                raise ValueError('Duplicate BASE calibration account: ' + str(key))
            entries[key] = row
        groups[group] = entries
    return BaselineProductivity(hashlib.sha256(raw).hexdigest(), 2020,
                                groups['crops'], tuple(groups['forage'].values()), groups['resources'],
                                tuple(groups['pasture'].values()), tuple(groups['cultivated_forage'].values()))


def apply_shared_crop_yields(frame, scenario_context, profile):
    """Compose common BASE and scenario yields once; explicit absolute targets win."""
    result = frame.copy()
    multipliers = dict(scenario_context.get('yield_multiplier', {}))
    absolute = scenario_context.get('yield_absolute_by', {})
    audit = []
    for key, entry in profile.crops.items():
        country, commodity, year = key
        mask = (result.M49_Country_Code.eq(country) & result.commodity.eq(commodity) & result.year.eq(year))
        if not mask.any():
            continue
        # The pipeline's scenario effects have already been applied to the table.
        names = set(result.loc[mask, 'country']) if 'country' in result else set()
        aliases = [key] + [(name, commodity, year) for name in names if name != country]
        if any(alias in absolute for alias in aliases):
            audit.append(dict(**entry, disposition='explicit_absolute_scenario_target'))
            continue
        result.loc[mask, 'yield_t_per_ha'] *= entry['factor']
        selected = [alias for alias in aliases if alias in multipliers] or [key]
        for alias in selected:
            multipliers[alias] = multipliers.get(alias, 1.) * entry['factor']
        audit.append(dict(**entry, disposition='shared_BASE_times_scenario'))
    scenario_context['yield_multiplier'] = multipliers
    return result, audit


def apply_shared_feed_resources(contract, profile):
    """Attach future gross supply factors; preserve competing uses and energy debits."""
    countries = set(contract['countries']) if 'countries' in contract else {s['region'] for s in contract['supply']}
    supply_keys = {(s['region'], s['kind'], s['pool']) for s in contract['supply']}
    factors = {}; audit = []
    for key, entry in profile.resources.items():
        country, year, kind, pool = key
        if country not in countries or year not in contract['years']:
            continue
        if (country, kind, pool) not in supply_keys:
            raise ValueError('BASE resource calibration has no physical source: ' + str(key))
        factors[key] = entry['factor']
        audit.append(entry)
    contract['future_resource_supply_factors'] = factors
    contract['shared_baseline_resource_audit'] = audit
    contract['shared_baseline_profile_sha256'] = profile.sha256

    # Future cultivated forage has its own land productivity. Historical pools,
    # raw DM, finite trade quantities and ordinary crop yields stay intact.
    forage_countries = {country for country, pool in contract.get('forage_origin_pools',{})}
    contract['cultivated_forage_yield_factors'] = {
        (row['country'], row['year']): row['factor'] for row in profile.cultivated_forage
        if row['country'] in forage_countries and row['year'] in contract['years']}
    contract['shared_cultivated_forage_yield_audit'] = list(profile.cultivated_forage)
