"""Intersect eucalyptus productivity with mapped source land, in hectares at the producer."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
import xarray as xr

from S0_65_prepare_other_natural_afforestation import country_grid
from config_paths import get_feed_reference_base, get_input_base


def prepare(inputs, reference, boundary):
    raw = inputs / 'Land/Feed_pasture/raw_update_20261020'
    codes = country_grid(inputs, boundary)
    land = pd.read_csv(reference/'land.csv').set_index('M49_Country_Code')
    reviewed = pd.read_csv(reference/'afforestation_forest_target_v2.csv').query("source_class == 'O'").set_index('M49_Country_Code')
    reserve = reviewed[['crop_reserve_ha','g_reserve_after_location_ha','g_overlap_reserved_ha']].sum(axis=1,min_count=3)
    if reserve.reindex(land.index).isna().any():
        raise ValueError('Missing reviewed national agricultural overlap reserve')
    crops = np.zeros(256)
    crops[[10, 11, 12, 20, 30, 40]] = [.95, .95, .95, .95, .60, .40]
    open_cover = np.isin(np.arange(256), [120, 121, 122, 130])
    edges = np.deg2rad(90 - np.arange(64801)/360)
    pixel_ha = 6371008.8**2 * np.deg2rad(1/360) * -np.diff(np.sin(edges)) / 10000.
    area = np.zeros((3, 1000))
    tonnes = np.zeros_like(area)
    with (xr.open_dataset(inputs/'Bioenergy/raw_li2020/Bioenergy_crop_yields.nc') as li,
          h5py.File(next((raw/'S18_Copernicus_LC_2020').glob('*2020*.nc'))) as cci,
          rasterio.open(raw/'S17_Hayek_2024/pastures_coi_Geospatial.tif') as geo,
          rasterio.open(raw/'S17_Hayek_2024/pastures_coi_pvC_stack.tif') as pvc,
          rasterio.open(raw/'S15_LUIcube_2020/2020area_km2_GL-notrees.tif') as grazing,
          rasterio.open(raw/'S15_LUIcube_2020/2020area_km2_GL-owl.tif') as wooded):
        if (not np.allclose(li.lat, 89.75-np.arange(360)/2) or
            not np.allclose(li.lon, -179.75+np.arange(720)/2) or geo.shape != codes.shape or
            grazing.shape != (21600,43200) or wooded.transform != grazing.transform or
            cci['lccs_class'].shape != (1,64800,129600)):
            raise ValueError('Expected the aligned Li, CCI, LUIcube and Hayek source grids')
        yields = li.Eucalypt.values.repeat(6,0).repeat(6,1)
        biome = geo.read(1)
        carbon = pvc.read(masked=True)
        dense_savanna = (~np.ma.getmaskarray(carbon).any(axis=0) &
                         np.isfinite(carbon.data).all(axis=0) & (carbon.mean(axis=0).filled(0)>=75))
        forest = np.isin(biome,np.arange(1,9))
        managed = forest | np.isin(biome,[9,11])
        natural = forest | ((biome==9) & dense_savanna)
        site = (codes>0) & np.isfinite(yields) & (yields>0)
        for start in range(0,21600,30):
            band = slice(start//10,(start+30)//10)
            if not (site[band] & managed[band]).any():
                continue
            def fine(values):
                return values[band].repeat(10,axis=0).repeat(10,axis=1)
            country, productivity = fine(codes), fine(yields)
            ag = fine(site & managed)
            nat = fine(site & natural)
            cover = cci['lccs_class'][0,start*3:(start+30)*3,:].reshape(30,3,43200,3)
            known = (cover!=0).all(axis=(1,3))
            weights = pixel_ha[start*3:(start+30)*3].reshape(30,3)
            cell = 3*weights.sum(axis=1)[:,None]
            crop = np.einsum('rjc,rj->rc',crops[cover].sum(axis=3),weights)
            opened = np.einsum('rjc,rj->rc',open_cover[cover].sum(axis=3),weights)
            window = Window(0,start,43200,30)
            grass = grazing.read(1,window=window,masked=True).astype(float).filled(np.nan)*100
            wood = wooded.read(1,window=window,masked=True).astype(float).filled(np.nan)*100
            for i, mask, ha in [(0, ag & known, crop),
                    (1, ag & known & (grass>=0), np.maximum(0,np.minimum(grass,cell)+opened-cell)),
                    (2, nat & known & (grass>=0) & (wood>=0), np.maximum(0,opened-grass-wood))]:
                ha = ha[mask]
                area[i] += np.bincount(country[mask],weights=ha,minlength=1000)
                tonnes[i] += np.bincount(country[mask],weights=ha*productivity[mask],minlength=1000)
    fra = inputs/'Auxiliary/FAO/Global Forest Resources Assessment 2020/FRA_Years_variables'
    intensive = pd.read_csv(next(fra.glob('1b_plantationForest_*.csv')),index_col='iso3')
    cross = pd.read_csv(inputs / 'Bioenergy/bioenergy_sci_v1/countries.csv').set_index('country')
    rows = []
    for country, stock in land.iterrows():
        n = int(country.lstrip("'"))
        row = dict(country=country)
        for i,(source,stock_col) in enumerate([('C','cropland_ha'),('G','grassland_ha'),('O','other_land_ha')]):
            eligible = area[i,n]*stock.reference_land_scale
            if source=='O':
                eligible = max(0, eligible-reserve.at[country])
            row[source+'_ha'] = min(eligible,stock[stock_col])
            row[source+'_yield_tdm_ha'] = tonnes[i,n]/area[i,n] if area[i,n]>0 else np.nan
        iso = cross.iso3.get(country)
        row['reported_plantation_ha'] = intensive['2020'].get(iso,np.nan)*1000
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    inputs = Path(get_input_base())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,default=inputs)
    parser.add_argument('--reference',type=Path,default=Path(get_feed_reference_base()))
    parser.add_argument('--boundary',type=Path,default=inputs / 'Land/Forest_target/south_sudan_legacy_boundary.geojson')
    parser.add_argument('--output',type=Path,default=inputs / 'Bioenergy/energy_plantations.csv')
    args = parser.parse_args()
    prepare(args.inputs,args.reference,args.boundary).to_csv(args.output,index=False)
