"""Allocate the reviewed 2020 pasture map and savanna/history screens to forest gain targets."""
from config_paths import get_data_path
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy.sparse import coo_matrix
from config_paths import get_input_base


AUDIT = Path(get_data_path('land_spatial_audit_20261122'))
KEY = 'M49_Country_Code'
FOREST = 'forest_1_8'
SAVANNA_C = 'savanna_high_carbon'
SAVANNA_H = 'savanna_historical'
POOLS = (FOREST, SAVANNA_C, SAVANNA_H)


def allocate_pasture(pools, wooded_stock, other_stock):
    """Credit cumulative areas feasible for every within-cell cover overlap.

    Each row contains eligible hectares, hectares definitely in wooded grazing and
    hectares definitely outside it. The country can prioritize eligible hectares
    within its two already committed grazing stocks, but cannot transfer stock between them.
    """
    total, in_wood, outside_wood = np.cumsum(pools, axis=0, dtype=float).T
    feasible = np.minimum.reduce([total, np.full_like(total, wooded_stock + other_stock),
                                  other_stock + in_wood, wooded_stock + outside_wood])
    return np.diff(feasible, prepend=0.)


def screen_maps(input_root, countries, audit):
    raw = input_root / 'Land/Feed_pasture/raw_update_20261020'
    grid = from_origin(-180, 90, 1/12, 1/12)
    # Original C/G data and the reviewed candidate map use a finer South Sudan boundary.
    fine_boundary = gpd.read_file(audit/'sources/ne_10m_5_1_1.zip').to_crs('EPSG:4326')
    south = fine_boundary.loc[fine_boundary.ADM0_A3.eq('SDS'), 'geometry'].item()
    canonical = np.where(countries == 728, 729, countries)
    canonical[rasterize([(south, 1)], out_shape=countries.shape, transform=grid, dtype='uint8').astype(bool)] = 728
    same = canonical == countries
    with (rasterio.open(raw/'S17_Hayek_2024/pastures_coi_Geospatial.tif') as geography,
          rasterio.open(raw/'S17_Hayek_2024/pastures_coi_pvC_stack.tif') as vegetation):
        for ds in (geography, vegetation):
            if ds.crs.to_epsg() != 4326 or ds.shape != countries.shape or not ds.transform.almost_equals(grid):
                raise ValueError(f'Potential vegetation grid does not match the country grid: {ds.name}')
        biome = geography.read(1)
        carbon = vegetation.read(masked=True)
        if len(carbon) != 7:
            raise ValueError('The savanna threshold requires all seven potential vegetation carbon layers')
        high = (~np.ma.getmaskarray(carbon).any(axis=0) & np.isfinite(carbon.data).all(axis=0)
                & (carbon.mean(axis=0).filled(np.nan) >= 75.))
    pool_columns = [f'{zone}_{part}_ha' for zone in POOLS for part in ('candidate', 'wooded_min', 'outside_wooded_min')]
    columns = pool_columns + ['steppe_g_ha', 'steppe_o_ha', 'historical_savanna_o_ha', 'outside_both_ha',
                              'o_overlap_max_ha', 'border_wood_ha', 'g_extra_cells', 'o_history_cells',
                              'classic_cells', 'high_cells', 'historical_savanna_cells', 'steppe_cells',
                              'pasture_location_cells', 'audit_broad_ha', 'audit_forest_ha',
                              'audit_broad_cells', 'audit_forest_cells']
    total = {name: np.zeros(1000) for name in columns}
    subcol = np.arange(36000 * 6)
    wx = coo_matrix((np.ones(len(subcol)), (subcol//5,subcol//6)), shape=(43200,36000)).tocsr()
    subrow = np.arange(150)
    def latitude_area(resolution):
        edges = np.deg2rad(90 - np.arange(180*resolution+1)/resolution)
        return -np.diff(np.sin(edges)) * 6371008.8**2 * np.deg2rad(1/resolution) / 10000.
    subarea = latitude_area(600)
    cover_area = latitude_area(360)
    land_classes = np.isin(np.arange(256), [11,22,23,24,33,40,41,42,43,44,45,55,66])
    open_classes = np.isin(np.arange(256), [120,121,122,130])
    with (rasterio.open(audit/'pasture_candidates_5arcmin.tif') as candidate,
          rasterio.open(audit/'sources/HILDA_1960.tif') as past,
          rasterio.open(audit/'sources/HILDA_2020.tif') as present,
          rasterio.open(raw/'S15_LUIcube_2020/2020area_km2_GL-notrees.tif') as grazing,
          rasterio.open(raw/'S15_LUIcube_2020/2020area_km2_GL-owl.tif') as wooded,
          h5py.File(next(raw.glob('S18_Copernicus_LC_2020/*2020*.nc')), rdcc_nbytes=480*1024**2) as cover):
        for ds, shape in ((candidate, countries.shape), (past, (18000,36000)), (present, (18000,36000)),
                          (grazing, (21600,43200)), (wooded, (21600,43200))):
            if ds.crs.to_epsg()!=4326 or ds.shape!=shape or not ds.transform.almost_equals(from_origin(-180,90,360/ds.width,180/ds.height)):
                raise ValueError(f'Unexpected spatial input grid: {ds.name}')
        if candidate.count != 2 or candidate.nodata is None or candidate.tags().get('year') != '2020':
            raise ValueError('Expected the reviewed two-band 2020 candidate map with a NoData value')
        lc = cover['lccs_class']
        if (lc.shape != (1,64800,129600) or not np.allclose(cover['lat'][:], 90-(np.arange(64800)+.5)/360)
                or not np.allclose(cover['lon'][:], -180+(np.arange(129600)+.5)/360)):
            raise ValueError('CCI grid does not align with the 30-arcsecond grazing cells')
        for start in range(0,21600,30):
            band = slice(start//10,(start+30)//10)
            official = countries[band]
            original = canonical[band]
            if not (original.any() or official.any()):
                continue
            def expand(v):
                return v.repeat(10,axis=0).repeat(10,axis=1)
            code = expand(original)
            matched = expand(same[band]) & (code>0)
            eco = expand(biome[band])
            high_c = expand(high[band])
            def add(name, mask, values=None):
                total[name] += np.bincount(code[mask], weights=values[mask] if values is not None else None, minlength=1000)
            w = Window(0,start,43200,30)
            g = grazing.read(1,window=w,masked=True).astype(float).filled(np.nan)*100.
            wood = wooded.read(1,window=w,masked=True).astype(float).filled(np.nan)*100.
            g_ok = np.isfinite(g) & (g>=0)
            w_ok = np.isfinite(wood) & (wood>=0)
            add('border_wood_ha', (code>0) & ~matched & w_ok, wood)
            hwin = Window(0,start*5//6,36000,25)
            now, old = present.read(1,window=hwin), past.read(1,window=hwin)
            rows = subarea[start*5:(start+30)*5]
            wy = coo_matrix((rows,(subrow//5,subrow//6)),shape=(30,25)).tocsr()
            def h_area(condition):
                return wy @ (wx @ condition.T).T
            cell = (rows.reshape(30,5).sum(axis=1)*5)[:,None]
            h = h_area(now==33)
            seen = (code>0) & g_ok & (h_area(land_classes[now])>0)
            historical = (old>=40) & (old<=45)
            historical_seen = h_area(land_classes[now] & land_classes[old])>0
            h_g = h_area(historical & (now==33))
            h_o = h_area(historical & (now==55))
            pixels = lc[0,start*3:(start+30)*3,:].reshape(30,3,43200,3)
            complete = (pixels!=0).all(axis=(1,3))
            any_cover = (pixels!=0).any(axis=(1,3))
            open_ha = np.einsum('rjc,rj->rc', open_classes[pixels].sum(axis=3,dtype=np.uint8),
                                cover_area[start*3:(start+30)*3].reshape(30,3))
            forest = (eco>=1) & (eco<=8)
            savanna = eco==9
            steppe = eco==10
            screened = seen & complete & (eco>=1) & (eco<=15)
            farm = np.maximum(0., h+open_ha-cell-g)
            hist_farm = np.maximum(0., h_g+open_ha-cell-g)
            map_bands = candidate.read(window=Window(0,start//10,4320,3),masked=True)
            # Check the reviewed five-arcminute map against both inputs on its original country mask.
            for idx,(fine,valid,name) in enumerate(((np.maximum(0.,h-g),seen,'broad'),
                                                    (np.where(forest,farm,0.),screened,'forest'))):
                part = np.where(valid,fine,0.).reshape(3,10,4320,10).sum(axis=(1,3))
                support = valid.reshape(3,10,4320,10).any(axis=(1,3))
                published = map_bands[idx]
                if (not np.array_equal(support,~np.ma.getmaskarray(published))
                        or not np.allclose(part[support],published.data[support],rtol=2e-7,atol=1e-5)):
                    raise ValueError(f'Candidate {name} map does not reproduce from the spatial evidence at row {start}')
                total[f'audit_{name}_ha'] += np.bincount(original[support],weights=published.data[support],minlength=1000)
                total[f'audit_{name}_cells'] += np.bincount(original[support],minlength=1000)
            # Use the published forest band directly for national eligible hectares.
            map_valid = ~np.ma.getmaskarray(map_bands[1]) & same[band]
            total[f'{FOREST}_candidate_ha'] += np.bincount(original[map_valid],weights=map_bands[1].data[map_valid],minlength=1000)
            known = matched & screened
            for zone, condition, e in ((FOREST,forest,farm), (SAVANNA_C,savanna & high_c,farm),
                                       (SAVANNA_H,savanna & ~high_c & historical_seen,hist_farm)):
                valid = known & condition
                if zone != FOREST:
                    add(f'{zone}_candidate_ha',valid,e)
                add(f'{zone}_wooded_min_ha',valid & w_ok,np.maximum(0.,e+np.minimum(wood,cell)-cell))
                add(f'{zone}_outside_wooded_min_ha',valid & w_ok,np.maximum(0.,e-wood))
            add('classic_cells', known & forest)
            add('high_cells', known & savanna & high_c)
            add('historical_savanna_cells',known & savanna & ~high_c & historical_seen)
            add('steppe_cells',known & steppe & historical_seen)
            add('g_extra_cells',known & (forest | (steppe & historical_seen)))
            add('steppe_g_ha', known & steppe & historical_seen,
                np.maximum(0.,h_g+open_ha+np.minimum(g,cell)-2*cell))
            # Historical unmanaged pixels (HILDA 55) are spatially disjoint from HILDA pasture (33).
            hist_valid = known & w_ok & historical_seen
            hist_open = np.maximum(0.,h_o+open_ha-cell-g-wood)
            add('steppe_o_ha',hist_valid & steppe,hist_open)
            add('historical_savanna_o_ha',hist_valid & savanna & ~high_c,hist_open)
            add('o_history_cells',hist_valid & (steppe | (savanna & ~high_c)))
            loc = seen & matched & w_ok
            add('pasture_location_cells',loc)
            add('outside_both_ha',loc,np.maximum(0.,h-g-wood))
            native_pool = (forest & any_cover) | (savanna & high_c & complete)
            add('o_overlap_max_ha',loc & native_pool,np.minimum(h,np.maximum(0.,open_ha-g-wood)))
    return pd.DataFrame(total)


def apply_reviewed_caps(baseline, bundle, audit, evidence):
    by = [KEY,'source_class']
    result = baseline.copy().set_index(by)
    reference = pd.read_csv(audit/'country_2020.csv').set_index(KEY)
    land = pd.read_csv(bundle/'land.csv').set_index(KEY)
    farm = pd.read_csv(bundle/'afforestation.csv').query("scenario=='All'").set_index(by)
    other = pd.read_csv(bundle/'afforestation_other.csv').set_index(KEY)
    pasture = pd.read_csv(bundle/'pasture_yield.csv').set_index(KEY)
    if set(reference.index)!=set(land.index) or not reference.index.is_unique:
        raise ValueError('The spatial review must cover exactly the national 2020 reference')
    result['prior_target_cap_ha'] = result.target_ecological_ceiling_ha
    result['policy_version'] = 'forest-target-v2'
    for c, stocks in land.iterrows():
        e = evidence.loc[int(c.lstrip("'"))]
        reviewed = reference.loc[c]
        scale = stocks.reference_land_scale
        old_g, old_o = result.loc[(c,'G')].copy(), result.loc[(c,'O')].copy()
        g, crop = farm.loc[(c,'G')], farm.loc[(c,'C')]
        o = other.loc[c]
        wooded = pasture.loc[c,'wooded_inside_G_area_ha']
        gap = g.unlocated_source_area_ha
        if not (0 < scale <= 1 and 0 <= wooded <= gap+1e-5):
            raise ValueError(f'{c}: wooded grazing allocation exceeds the national pasture residual')
        other_g = max(0.,gap-wooded)
        # Country totals from the published map include a float32 raster rounding error.
        for observed, amount, count in ((reviewed.pasture_hilda_excess_raw_ha,e.audit_broad_ha,e.audit_broad_cells),
                                        (reviewed.pasture_hilda_forest_open_raw_ha,e.audit_forest_ha,e.audit_forest_cells)):
            if (pd.notna(observed) != (count>0) or
                    (count>0 and not np.isclose(observed,amount,rtol=2e-7,atol=.01))):
                raise ValueError(f'{c}: published country audit and candidate map disagree')
        if not np.allclose([old_g.target_ecological_ceiling_ha,old_o.target_ecological_ceiling_ha,gap,wooded],
                           [reviewed.G_target_cap_ha,reviewed.O_target_cap_ha,reviewed.G_gap_ha,reviewed.G_wooded_inside_G_ha],
                           rtol=0,atol=.01):
            raise ValueError(f'{c}: the screened candidate release requires its reviewed national reference')
        raw = np.array([[e[f'{z}_{p}_ha'] for p in ('candidate','wooded_min','outside_wooded_min')] for z in POOLS])*scale
        if np.any(raw[:,1:].sum(axis=1) > raw[:,0]*(1+2e-7)+.01):
            raise ValueError(f'{c}: incompatible lower bounds on grazing source overlap')
        raw[:,1:] = np.minimum(raw[:,1:],raw[:,:1])
        credits = allocate_pasture(raw,wooded,other_g)
        # Steppe history here applies to original, already located treeless grazing.
        step_g = min(e.steppe_g_ha*scale*g.source_boundary_scale,
                     max(0.,g.mapped_source_area_ha-old_g.target_ecological_ceiling_ha))
        inc_g = float(credits.sum()+step_g)
        # The original O calculation already excludes ALL wooded grazing. Release
        # only the identifiable part of its national reserve, retaining border uncertainty.
        known_wood = max(0.,wooded-e.border_wood_ha*scale)
        located = min(other_g,e.outside_both_ha*scale)
        possible_overlap = min(located,e.o_overlap_max_ha*scale)
        residual = gap-known_wood-located
        reserve = crop.unlocated_source_area_ha+residual+possible_overlap
        base_open = o.ungrazed_lower_overlap_ha if o.forest_biome_valid_grazing_cells else 0.
        high_open = old_o.observed_additional_area_ha if old_o.comparable_cells else 0.
        def o_credit(raw_ha, reserved):
            return min(stocks.other_land_ha,max(0.,raw_ha*scale-reserved))
        old_pool = base_open+high_open
        if abs(o_credit(old_pool,o.unlocated_agriculture_reserved_ha)-old_o.target_ecological_ceiling_ha)>.01:
            raise ValueError(f'{c}: prior natural land ceiling did not reconcile')
        after_location = o_credit(old_pool,reserve)
        revised_high_savanna = after_location-o_credit(base_open,reserve)
        after_savanna = o_credit(old_pool+e.historical_savanna_o_ha,reserve)
        final_o = o_credit(old_pool+e.historical_savanna_o_ha+e.steppe_o_ha,reserve)
        for src, old, final, cells, observed in (
                ('G',old_g,old_g.target_ecological_ceiling_ha+inc_g,old_g.comparable_cells+e.g_extra_cells,
                 (old_g.observed_additional_area_ha if old_g.comparable_cells else 0.)+raw[:,0].sum()/scale+e.steppe_g_ha),
                ('O',old_o,final_o,old_o.comparable_cells+o.forest_biome_valid_grazing_cells+e.o_history_cells,
                 max(0.,old_pool-old_o.mapped_only_cap_ha/scale)+e.historical_savanna_o_ha+e.steppe_o_ha)):
            if final < old.target_ecological_ceiling_ha-.01 or final > old.stock_ha+.01 or (cells==0 and final>old.mapped_only_cap_ha+.01):
                raise ValueError(f'{c}/{src}: invalid revised cap {final}')
            idx=(c,src)
            result.loc[idx,['comparable_cells','observed_additional_area_ha','additional_policy_cap_ha','target_ecological_ceiling_ha']] = [
                int(cells), observed if cells else np.nan, final-old.mapped_only_cap_ha, final]
            result.loc[idx,'status'] = 'screened' if cells else 'no_comparable_cells_no_additional_credit'
            result.loc[idx,'source_id'] = old.source_id+';HILDAplus_v2_1960_2020;reviewed_pasture_5arcmin;forest_target_v2'
        for z,credit,count in zip(POOLS,credits,(e.classic_cells,e.high_cells,e.historical_savanna_cells),strict=True):
            result.loc[(c,'G'),f'{z}_candidate_raw_ha'] = e[f'{z}_candidate_ha'] if count else np.nan
            result.loc[(c,'G'),f'{z}_credit_ha'] = credit
        result.loc[(c,'G'),'historical_steppe_credit_ha'] = step_g
        result.loc[(c,'O'),['g_reserve_after_location_ha','g_overlap_reserved_ha','crop_reserve_ha',
                             'woody_g_located_ha','hilda_other_g_located_ha','location_credit_ha',
                             'savanna_high_carbon_credit_ha','savanna_historical_credit_ha','historical_steppe_credit_ha']] = [
            residual,possible_overlap,crop.unlocated_source_area_ha,known_wood,located,
            after_location-old_o.target_ecological_ceiling_ha,revised_high_savanna,
            after_savanna-after_location,final_o-after_savanna]
    return result.reset_index()
