"""Producer-country short-rotation forest stocks, physical wood and rotation-average carbon."""
from config_paths import get_data_path
from pathlib import Path

import numpy as np
import pandas as pd

from luc_conversion_schedule import year_shares
from config_paths import get_input_base

SITES = Path(get_data_path('energy_plantations_csv'))
WOODY = frozenset({'eucalypt_energy_crop', 'poplar_energy_crop', 'willow_energy_crop'})
PROXY = 'eucalypt_energy_crop'
GRASS = 'miscanthus_energy_crop'
DIRECTIONS = {'C':'cropland_to_forest', 'G':'pasture_to_forest', 'O':'nonforest_to_forest'}
# A managed landscape with uniformly distributed rotation ages; Li yields are harvested dry biomass.
# Sanquetta et al. 2018, Table 2 (Eucalyptus R and CF); Brazilian full-rotation trials, 6-7 years.
ROTATION_YEARS = 7.
CARBON_FRACTION = .463
ROOT_SHOOT = .17
STOCK_PER_YIELD = ROTATION_YEARS / 2 * CARBON_FRACTION * (1 + ROOT_SHOOT)


def plantation_sites(existing_path=None):
    sites = pd.read_csv(SITES).set_index('country', verify_integrity=True)
    for src in DIRECTIONS:
        area, productivity = sites[src+'_ha'], sites[src+'_yield_tdm_ha']
        if (not np.isfinite(area).all() or area.lt(0).any() or
            not np.isfinite(productivity[area.gt(0)]).all() or productivity[area.gt(0)].le(0).any()):
            raise ValueError(f'Invalid mapped plantation hectares or eucalyptus yield in source {src}')
    # FRA plantation area includes occupied timber plantations. Only a documented
    # AVAILABLE area may switch use inside the baseline forest. Missing observations stay missing.
    sites['F_ha'] = 0.
    sites['F_yield_tdm_ha'] = np.nan
    if existing_path is not None:
        supplied = pd.read_csv(existing_path).set_index('country',verify_integrity=True)
        if not {'available_ha','yield_tdm_ha','source'} <= set(supplied) or not supplied.index.isin(sites.index).all():
            raise ValueError('Existing energy plantation evidence requires producer M49, available_ha, yield_tdm_ha and source')
        bounds = sites.reported_plantation_ha.reindex(supplied.index)
        if (bounds.isna().any() or supplied[['available_ha','yield_tdm_ha']].isna().any().any()
            or not np.isfinite(supplied[['available_ha','yield_tdm_ha']]).all().all()
            or (supplied.available_ha<0).any() or (supplied.available_ha>bounds).any()
            or (supplied.yield_tdm_ha<=0).any() or supplied.source.fillna('').str.strip().eq('').any()):
            raise ValueError('Existing stand evidence exceeds reported plantation area or lacks a positive yield/source')
        sites.loc[supplied.index,'F_ha'] = supplied.available_ha
        sites.loc[supplied.index,'F_yield_tdm_ha'] = supplied.yield_tdm_ha
    return sites


def rotation_adjustments(endpoints, spec):
    """Annual adjustment to ordinary forest vegetation already charged by the gross LUC ledger.

    Input endpoints are standing hectares by original source and annual rotation-average dry
    harvest at those endpoints. Interpolate *changes*, including shrinkage, between solutions.
    Soil and source vegetation continue through the same national LUC response as the parent flow.
    """
    from luc_response_adapter import _response_spec
    config = spec['response_config']
    base = spec['base_year']
    output = []
    for (country,source), group in endpoints.groupby(['country','source_class'],sort=True):
        transition = DIRECTIONS.get(source,'cropland_to_forest')
        ordinary = spec['cveg_by_m49'][country]['forest']
        overrides = config.get('country_overrides',{}).get(country,{}).get(transition,{})
        params = overrides.get('veg',config.get('transition_overrides',{}).get(transition,{}).get('veg',config['pools']['veg']))
        response, _ = _response_spec(params,spec['params'])
        group = group.set_index('year',verify_integrity=True).sort_index()
        end = int(group.index.max())
        years = np.arange(base+1,end+1)
        area = np.zeros(len(years))
        harvest = np.zeros(len(years))
        previous, old_area, old_harvest = base, 0., 0.
        for year, point in group.iterrows():
            for y,_,fraction in year_shares(base_year=previous,target_year=int(year),mode=spec['path_mode'],
                                             power=spec['path_shape_power']):
                area[y-base-1] = old_area + fraction*(point.area_ha-old_area)
                harvest[y-base-1] = old_harvest + fraction*(point.production_tdm-old_harvest)
            if spec['path_mode']=='endpoint':
                area[previous-base:year-base-1] = old_area
                harvest[previous-base:year-base-1] = old_harvest
            previous,old_area,old_harvest = int(year),point.area_ha,point.production_tdm
        increments = np.diff(area,prepend=0.)
        weights = [response.annual_weight(age,config['timing']) for age in range(len(years))]
        # For F this term releases the displaced original stand carbon. For C/G/O
        # it reverses the generic destination forest pool, leaving the source and soil intact.
        ordinary_flux = np.convolve(increments,weights)[:len(years)]*ordinary
        live = harvest * STOCK_PER_YIELD
        change = np.diff(live,prepend=0.)
        removed = harvest * CARBON_FRACTION
        for i,y in enumerate(years):
            output.append((country,int(y),source,area[i],harvest[i],removed[i],live[i],change[i],
                           ordinary_flux[i],(ordinary_flux[i]-change[i])*44/12/1000))
    return pd.DataFrame(output,columns=['country','year','source_class','area_ha','harvest_tdm',
            'harvest_carbon_tC','rotation_mean_live_stock_tC','live_stock_change_tC',
            'generic_forest_or_displaced_stock_adjustment_tC','luc_adjustment_ktco2'])


def rotation_rental(endpoints, spec, schedule):
    """Annual equivalent of the vegetation correction, in the producer country's account."""
    if not endpoints.year.eq(spec['target_year']).all():
        raise ValueError('Plantation valuation requires the conserved land account endpoint')
    start = spec['base_year'] + 1
    end = start + spec['horizon'] - 1
    stand = endpoints.assign(year=start)
    if end > start:
        stand = pd.concat([stand, endpoints.assign(year=end)], ignore_index=True)
    # Keeping the original 1 ha (or the realized area) throughout the planning
    # period gives the age response of the rotation-average standing carbon.
    adjustment = rotation_adjustments(stand, {**spec, 'path_mode':'endpoint'})
    weights = schedule.groupby('age').cash_weight.sum()
    adjustment['annual_cost'] = (1000 * adjustment.luc_adjustment_ktco2
                                * (adjustment.year - start).map(weights))
    return adjustment.groupby(['country','source_class']).annual_cost.sum()
