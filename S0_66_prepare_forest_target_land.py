"""Screen *additional* 2020 source areas for explicit net forest gain scenarios."""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from S0_65_prepare_other_natural_afforestation import country_grid
from forest_target_spatial import AUDIT, apply_reviewed_caps, screen_maps


def prepare(input_root, bundle, boundary, audit=AUDIT):
    land = pd.read_csv(bundle/'land.csv').set_index('M49_Country_Code')
    farm = pd.read_csv(bundle/'afforestation.csv').query("scenario == 'All'").set_index(['M49_Country_Code', 'source_class'])
    other = pd.read_csv(bundle/'afforestation_other.csv').set_index('M49_Country_Code')
    countries = country_grid(input_root, boundary)
    raw = input_root/'Land/Feed_pasture/raw_update_20261020'
    mapped = np.zeros((3, 1000))
    savanna_farm = np.zeros((2, 1000))
    comparable = np.zeros((3, 1000), dtype=int)
    crop_fraction = np.zeros(256)
    crop_fraction[[10, 11, 12, 20]] = .95
    crop_fraction[[30, 40]] = [.60, .40]
    open_class = np.zeros(256, dtype=bool)
    open_class[[120, 121, 122, 130]] = True
    edges = np.deg2rad(90 - np.arange(64801)/360)
    ha = 6371008.8**2 * np.deg2rad(1/360) * -np.diff(np.sin(edges)) / 10000.
    with (h5py.File(next(raw.glob('S18_Copernicus_LC_2020/*2020*.nc')), rdcc_nbytes=320*1024**2) as cci,
          rasterio.open(raw/'S17_Hayek_2024/pastures_coi_Geospatial.tif') as geo,
          rasterio.open(raw/'S17_Hayek_2024/pastures_coi_pvC_stack.tif') as pvc,
          rasterio.open(raw/'S15_LUIcube_2020/2020area_km2_GL-notrees.tif') as grazing,
          rasterio.open(raw/'S15_LUIcube_2020/2020area_km2_GL-owl.tif') as wooded):
        for grid, shape in [(geo,(2160,4320)), (pvc,(2160,4320)), (grazing,(21600,43200)), (wooded,(21600,43200))]:
            if grid.shape != shape or grid.crs.to_epsg() != 4326 or not np.allclose(grid.bounds,(-180,-90,180,90)):
                raise ValueError(f'Unexpected grid for {grid.name}')
        lc = cci['lccs_class']
        if (lc.shape != (1,64800,129600) or not np.allclose(cci['lat'][:],90-(np.arange(64800)+.5)/360)
                or not np.allclose(cci['lon'][:],-180+(np.arange(129600)+.5)/360)):
            raise ValueError('CCI grid does not align with grazing cells')
        biome = geo.read(1)
        # Require all seven potential-vegetation estimates for the savanna carbon screen.
        carbon = pvc.read(masked=True)
        high_carbon = (~np.ma.getmaskarray(carbon).any(axis=0)
                       & np.isfinite(carbon.data).all(axis=0) & (carbon.mean(axis=0).filled(0) >= 75.))
        # Agricultural retirement is allowed on mapped farms in savanna or dense shrubland.
        # Natural open cover gets the narrower high-carbon savanna test. Steppe, open
        # shrubland, tundra, desert and polar land get no credit in this first screen.
        # The reviewed second screen separately identifies historically forested steppe.
        managed = (biome == 9) | (biome == 11)
        natural = (biome == 9) & high_carbon
        for start in range(0,21600,30):
            five = slice(start//10,(start+30)//10)
            if not ((countries[five] > 0) & managed[five]).any():
                continue
            code = countries[five].repeat(10,axis=0).repeat(10,axis=1)
            ag = managed[five].repeat(10,axis=0).repeat(10,axis=1) & (code > 0)
            savanna = (biome[five] == 9).repeat(10,axis=0).repeat(10,axis=1)
            nat = natural[five].repeat(10,axis=0).repeat(10,axis=1) & (code > 0)
            pixels = lc[0,start*3:(start+30)*3,:].reshape(30,3,43200,3)
            row_ha = ha[start*3:(start+30)*3].reshape(30,3)
            cell_ha = 3.*row_ha.sum(axis=1)[:,None]
            coverage = (pixels != 0).all(axis=(1,3))
            open_ha = np.einsum('rjc,rj->rc',open_class[pixels].sum(axis=3,dtype=np.uint8),row_ha)
            crop_ha = np.einsum('rjc,rj->rc',crop_fraction[pixels].sum(axis=3),row_ha)
            w = Window(0,start,43200,30)
            g = 100.*grazing.read(1,window=w,masked=True).astype(float).filled(np.nan)
            wood = 100.*wooded.read(1,window=w,masked=True).astype(float).filled(np.nan)
            gv = np.isfinite(g) & (g >= 0)
            wv = np.isfinite(wood) & (wood >= 0)
            # Lower intersection of mapped grazing and open cover at 30 arcseconds.
            # Ungrazed open land subtracts *both* kinds of grazing, once.
            for i, mask, area in [(0, ag & coverage, crop_ha),
                    (1, ag & coverage & gv, np.maximum(0., np.minimum(g,cell_ha)+open_ha-cell_ha)),
                    (2, nat & coverage & gv & wv, np.maximum(0.,open_ha-g-wood))]:
                comparable[i] += np.bincount(code[mask],minlength=1000)
                mapped[i] += np.bincount(code[mask],weights=area[mask],minlength=1000)
                if i < 2:
                    sub = mask & savanna
                    savanna_farm[i] += np.bincount(code[sub],weights=area[sub],minlength=1000)
    rows = []
    for code, stocks in land.iterrows():
        k = int(code.lstrip("'"))
        for i, (src, stock_col) in enumerate([('C','cropland_ha'),('G','grassland_ha'),('O','other_land_ha')]):
            if src == 'O':
                ordinary = other.loc[code]
                strict = ordinary.eligible_area_ha
                # The old and new biome sets are disjoint. Reserve unmapped farms
                # against their union once; an unsupported old pool contributes no hectares.
                old_supported = ordinary.ungrazed_lower_overlap_ha if ordinary.forest_biome_valid_grazing_cells else 0.
                combined = (old_supported+mapped[i,k])*stocks.reference_land_scale - ordinary.unlocated_agriculture_reserved_ha
                extra = max(0.,combined-strict)
            else:
                ordinary = farm.loc[(code,src)]
                strict = ordinary.eligible_area_ha
                extra = mapped[i,k]*ordinary.source_boundary_scale
            stock = stocks[stock_col]
            credit = min(max(0.,stock-strict), extra) if comparable[i,k] else 0.
            rows.append(dict(M49_Country_Code=code,source_class=src,reference_year=2020,
                stock_ha=stock,mapped_only_cap_ha=strict,comparable_cells=int(comparable[i,k]),
                observed_additional_area_ha=mapped[i,k] if comparable[i,k] else np.nan,
                # Attribute the accepted agricultural pool proportionally when the national stock clips it.
                managed_savanna_credit_ha=(credit*savanna_farm[i,k]/mapped[i,k] if i<2 and mapped[i,k]>0.
                                           else (0. if i<2 else np.nan)),
                additional_policy_cap_ha=credit,target_ecological_ceiling_ha=strict+credit,
                status='screened' if comparable[i,k] else 'no_comparable_cells_no_additional_credit',
                source_id='CCI2020;LUIcube2020;Hayek2024_geospatial_pvC;FAO2020;SEEDS_country_mask;NaturalEarth_SSD'))
    evidence = screen_maps(input_root, countries, audit)
    return apply_reviewed_caps(pd.DataFrame(rows), bundle, audit, evidence)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root',type=Path,required=True)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--south-sudan-boundary',type=Path,required=True)
    p.add_argument('--audit-dir',type=Path,default=AUDIT)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    result = prepare(args.input_root,args.bundle,args.south_sudan_boundary,args.audit_dir)
    result.to_csv(args.output,index=False)
    print(result.groupby('source_class')[['mapped_only_cap_ha','additional_policy_cap_ha','target_ecological_ceiling_ha']].sum())
