"""Explicit same-quality feed-source calibration, independent of test archives.

Per-animal material quality and total intake stay fixed. Supplies retain their
own origin, competing uses and bounds; substituted grain is actual market use.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json,math

@dataclass(frozen=True)
class FeedOriginCompatibility:
    sha256: str
    crop_aliases: dict
    grazing_countries: frozenset
    pulses_animals: frozenset
    pulses_commodity: str
    pulses_dm_fraction: float


def load_feed_origin_compatibility(path, reference_feed_sources):
    """Validate the compiled external quality evidence once at pipeline entry."""
    raw=Path(path).read_bytes();data=json.loads(raw)
    if data['schema']!='verified_feed_origin_compatibility_v1' or data['reference_year']!=2020:
        raise ValueError('Unsupported feed origin compatibility evidence')
    if hashlib.sha256(Path(reference_feed_sources).read_bytes()).hexdigest()!=data['reference_feed_source_sha256']:
        raise ValueError('Feed source reference differs from the audited quality evidence; recalibration required')
    aliases={}
    for row in data['crop_groups']:
        key=(row['country'],'crop_residue',row['pool'])
        if key in aliases or row['quality_pool']!='quality_'+row['material']:
            raise ValueError('Invalid or duplicate crop quality source')
        aliases[key]=row['quality_pool']
    fraction=float(data['pulses_dm_fraction'])
    if not math.isfinite(fraction) or not 0.<fraction<=1. or data['pulses_market_commodity']!='Beans, dry':
        raise ValueError('Invalid pulses market equivalence')
    return FeedOriginCompatibility(hashlib.sha256(raw).hexdigest(),aliases,
        frozenset(data['grazing_countries']),frozenset((r['M49_Country_Code'],r['livestock_commodity']) for r in data['pulses_animals']),
        data['pulses_market_commodity'],fraction)


def apply_feed_origin_compatibility(contract, evidence, *, nodes, reference_sources,
                                    product_pasture, feed_coefficients, background_crop, base_year=2020):
    """Apply typed source evidence to the already calibrated physical contract."""
    supply={(r['region'],r['kind'],r['pool']) for r in contract['supply']}
    countries={n.country for n in nodes}
    aliases={k:v for k,v in evidence.crop_aliases.items() if k[0] in countries}
    if not set(aliases)<=supply:raise ValueError('A compatible residue origin is absent from current physical supplies')
    contract['nonmarket_quality_aliases']=aliases
    sources=reference_sources.set_index(['M49_Country_Code','livestock_commodity','source_kind','source_item'])
    grazing={};grazing_audit=[]
    for (r,animal,t,kind,pool),coefficient in contract['coefficients'].items():
        if t<=base_year or r not in evidence.grazing_countries or kind!='nonpasture_grazing' or coefficient<=0.:continue
        pasture_dm=float(sources.at[(r,animal,'pasture','__G__'),'annual_dm_kg'])
        outside_dm=float(sources.at[(r,animal,kind,pool),'annual_dm_kg'])
        area=product_pasture[r,animal,t]
        if pool!='outside_G_forage' or min(pasture_dm,outside_dm,area)<=0.:
            raise ValueError('Compatible grazing source has no identified pasture productivity')
        productivity=coefficient*pasture_dm/outside_dm/area
        if (r,t) in grazing and not math.isclose(productivity,grazing[r,t],rel_tol=1e-10):
            raise ValueError('Same-country grazing sources imply inconsistent pasture productivity')
        grazing[r,t]=productivity
        grazing_audit.append(dict(country=r,livestock_commodity=animal,year=t,outside_dm_kg_per_t=coefficient,pasture_yield_kg_dm_ha=productivity))
    contract['flexible_grazing_origins']=grazing
    node_keys={(n.country,n.commodity,int(n.year)) for n in nodes};grain=[];excluded=[]
    for key,amount in list(contract['coefficients'].items()):
        r,animal,t,kind,pool=key
        if t<=base_year or kind!='unrepresented_primary_feed' or pool!='other_pulses':continue
        if (r,animal) not in evidence.pulses_animals:raise ValueError('Pulses feed lacks compatible quality evidence')
        if (r,evidence.pulses_commodity,t) not in node_keys:
            excluded.append(dict(country=r,livestock_commodity=animal,year=t,reason='no_existing_pulses_market'));continue
        target=(r,evidence.pulses_commodity,animal,t);before=feed_coefficients.get(target,0.)
        added=amount/(1000.*evidence.pulses_dm_fraction);feed_coefficients[target]=before+added;del contract['coefficients'][key]
        grain.append(dict(country=r,livestock_commodity=animal,year=t,background=False,removed_nonmarket_dm_kg=amount,added_market_wet_t=added,before_market_coefficient=before,after_market_coefficient=before+added))
    for key,amount in list(contract['background'].items()):
        r,t,kind,pool=key
        if t<=base_year or kind!='unrepresented_primary_feed' or pool!='other_pulses':continue
        target=(r,evidence.pulses_commodity,t)
        if target not in node_keys:
            excluded.append(dict(country=r,year=t,reason='no_existing_background_pulses_market'));continue
        added=amount/(1000.*evidence.pulses_dm_fraction);background_crop[target]=background_crop.get(target,0.)+added;del contract['background'][key]
        grain.append(dict(country=r,livestock_commodity='BACKGROUND_TOTAL',year=t,background=True,removed_nonmarket_dm_kg=amount,added_market_wet_t=added))
    return dict(policy='verified_quality_sources',evidence_sha256=evidence.sha256,reference_year_unchanged=True,
        per_unit_total_dm_and_material_quality_unchanged=True,ordinary_crop_yields_unchanged=True,
        resource_caps_unchanged=True,crop_aliases=[dict(country=k[0],kind=k[1],pool=k[2],quality_pool=v) for k,v in aliases.items()],
        grazing=grazing_audit,pulses_market_substitution=grain,excluded=excluded)
