"""Derive national 2020 O-to-forest policy caps from mapped open, ungrazed cover."""
import argparse
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from shapely import contains_xy


def country_grid(input_root, south_sudan_boundary):
    cross = pd.read_csv(input_root / 'Land/Feed_pasture/verified_20261020/supplemental/spatial/country_mask_crosswalk.csv')
    codes = np.zeros(int(cross.Region_maskID.max()) + 1, dtype=int)
    for row in cross.loc[cross.mapping_status.eq('unique_model_country')].itertuples():
        codes[int(row.Region_maskID)] = int(row.M49_Country_Code.lstrip("'"))
    with h5py.File(input_root / 'Land/LUH2_GCB2019/data/mask_pastureYield_0083d.nc') as mask:
        masks = mask['Band1'][:][::-1]
        if not (masks.shape == (2160, 4320) and np.allclose(mask['lat'][:][::-1], 90-(np.arange(2160)+.5)/12, atol=.001)
                and np.allclose(mask['lon'][:], -180+(np.arange(4320)+.5)/12, atol=.001)):
            raise ValueError('Country cells must align with the five-arcminute potential-biome grid')
    countries = np.zeros(masks.shape, dtype=int)
    mapped = (masks > 0) & (masks < len(codes))
    countries[mapped] = codes[masks[mapped].astype(int)]
    borders = gpd.read_file(south_sudan_boundary).to_crs('EPSG:4326')
    ssd = borders.loc[borders['iso_a3'].eq('SSD'), 'geometry'].item()
    # The original mask combines both Sudans. Split its cells only once.
    y, x = np.where(countries == 729)
    in_south_sudan = contains_xy(ssd, -180+(x+.5)/12, 90-(y+.5)/12)
    countries[y[in_south_sudan], x[in_south_sudan]] = 728
    return countries


def prepare(input_root, bundle, south_sudan_boundary):
    raw = input_root / 'Land/Feed_pasture/raw_update_20261020'
    land = pd.read_csv(bundle / 'land.csv').set_index('M49_Country_Code')
    agriculture = pd.read_csv(bundle / 'afforestation.csv')
    unmapped = agriculture.loc[agriculture.scenario.eq('All')].pivot(
        index='M49_Country_Code', columns='source_class', values='unlocated_source_area_ha')
    if unmapped.reindex(land.index)[['C', 'G']].isna().any().any():
        raise ValueError('The C/G eligibility accounts must identify unlocated agricultural stock')
    countries = country_grid(input_root, south_sudan_boundary)

    lc_path = next(raw.glob('S18_Copernicus_LC_2020/*2020*.nc'))
    pasture_dir = raw / 'S15_LUIcube_2020'
    with (h5py.File(lc_path, rdcc_nbytes=320*1024**2, rdcc_nslots=1009) as cover,
          rasterio.open(raw / 'S17_Hayek_2024/pastures_coi_Geospatial.tif') as biome_file,
          rasterio.open(pasture_dir / '2020area_km2_GL-notrees.tif') as open_grazing,
          rasterio.open(pasture_dir / '2020area_km2_GL-owl.tif') as wooded_grazing):
        for grid, width, height in ((biome_file, 4320, 2160), (open_grazing, 43200, 21600), (wooded_grazing, 43200, 21600)):
            if ((grid.width, grid.height) != (width, height) or grid.crs.to_epsg() != 4326
                    or not np.allclose(grid.bounds, (-180, -90, 180, 90), atol=.00001)):
                raise ValueError(f'Unexpected geographic grid for {grid.name}')
        cover_class = cover['lccs_class']
        if (cover_class.shape != (1, 64800, 129600) or
                not np.allclose(cover['lat'][:], 90-(np.arange(64800)+.5)/360) or
                not np.allclose(cover['lon'][:], -180+(np.arange(129600)+.5)/360)):
            raise ValueError('Unexpected CCI land-cover grid')
        biome = biome_file.read(1)
        forest_biome = (biome >= 1) & (biome <= 8)
        mapped_country = np.bincount(countries.ravel(), minlength=1000)
        mapped_open = np.zeros(1000)
        available = np.zeros(1000)
        comparable = np.zeros(1000)
        # Each grazing cell contains 3 x 3 CCI pixels. Aggregate spherical hectares,
        # then subtract all mapped grazing in the cell (the maximal possible overlap).
        latitude_edges = np.deg2rad(90 - np.arange(64801)/360)
        ha = 6371008.8**2 * np.deg2rad(1/360) * -np.diff(np.sin(latitude_edges)) / 10000
        open_classes = np.zeros(256, dtype=bool)
        open_classes[[120, 121, 122, 130]] = True
        for start in range(0, 21600, 30):
            stop = start + 30
            codes_here = np.repeat(np.repeat(countries[start//10:stop//10], 10, axis=0), 10, axis=1)
            potential = np.repeat(np.repeat(forest_biome[start//10:stop//10], 10, axis=0), 10, axis=1)
            if not (potential & (codes_here > 0)).any():
                continue
            window = Window(0, start, 43200, 30)
            grass = open_grazing.read(1, window=window, masked=True).filled(np.nan)
            wood = wooded_grazing.read(1, window=window, masked=True).filled(np.nan)
            valid = (codes_here > 0) & potential & np.isfinite(grass) & np.isfinite(wood) & (grass >= 0) & (wood >= 0)
            pixels = cover_class[0, start*3:stop*3, :]
            valid &= (pixels.reshape(30, 3, 43200, 3) != 0).any(axis=(1, 3))
            open_pixels = open_classes[pixels].reshape(30, 3, 43200, 3).sum(axis=3, dtype=np.uint8)
            open_ha = np.einsum('rjc,rj->rc', open_pixels, ha[start*3:stop*3].reshape(30, 3))
            remaining = np.maximum(0., open_ha[valid] - 100.*(grass[valid].astype(float)+wood[valid]))
            local = codes_here[valid]
            comparable += np.bincount(local, minlength=1000)
            mapped_open += np.bincount(local, weights=open_ha[valid], minlength=1000)
            available += np.bincount(local, weights=remaining, minlength=1000)

    rows = []
    for code, row in land.iterrows():
        index = int(code.lstrip("'"))
        scale = row.reference_land_scale
        unmatched = unmapped.loc[code, 'C'] + unmapped.loc[code, 'G']
        supported = available[index] * scale
        # An unlocated agricultural hectare could occupy these same open parcels.
        # Credit only the remainder, within the mutually exclusive national O stock.
        cap = min(row.other_land_ha, max(0., supported - unmatched))
        rows.append(dict(M49_Country_Code=code, source_class='O', scenario='All', reference_year=2020,
            eligible_area_ha=cap, source_stock_ha=row.other_land_ha, country_mask_cells=mapped_country[index],
            forest_biome_valid_grazing_cells=int(comparable[index]),
            mapped_open_in_forest_biome_ha=mapped_open[index] if comparable[index] else np.nan,
            ungrazed_lower_overlap_ha=available[index] if comparable[index] else np.nan,
            reference_land_scale=scale, unlocated_agriculture_reserved_ha=unmatched,
            eligibility_status='mapped_policy_cap' if comparable[index] else 'no_credited_parcels_under_spatial_coverage_policy',
            source_id='CCI2020_LCCS120_121_122_130;Hayek2024_biomes1to8;LUIcube2020_GL_notrees_and_owl;FAO2020;SEEDS_country_mask;NaturalEarth_SSD',
            exclusions='Existing tree cover, mosaics, wetland, built, bare, water, snow, natural nonforest biomes, grazing, unmapped agricultural stock and unsupported cells'))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--south-sudan-boundary', type=Path, required=True, help='Natural Earth WGS84 countries with iso_a3')
    args = parser.parse_args()
    result = prepare(args.input_root, args.bundle, args.south_sudan_boundary)
    result.to_csv(args.bundle/'afforestation_other.csv', index=False)
    print(f'{len(result)} country caps, {result.eligible_area_ha.sum():,.2f} eligible ha')
