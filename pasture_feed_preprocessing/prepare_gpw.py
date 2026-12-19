"""Optional streaming preparation of the 2020 GPW v1 dominant-class raster.

Requires rasterio. This module is NOT run until the 14.8 GB raster is supplied.
Country assignment uses the project's 5-arc-minute mask, so boundary precision
remains 5 arc minutes, even though land-cover fractions use 30 m pixels.
Class 1 is cultivated grassland, not automatically temporary cropland forage;
class 2 is natural/semi-natural vegetation, not necessarily grazed pasture.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from prepare_pasture_feed import decode_mask,nearest_indices,m49

def cell_area_ha(latitude_centers,dx,dy):
    lat=np.asarray(latitude_centers,float);r=6371007.1809
    return r*r*np.deg2rad(abs(dx))*(np.sin(np.deg2rad(np.minimum(90,lat+abs(dy)/2)))-np.sin(np.deg2rad(np.maximum(-90,lat-abs(dy)/2))))/10000

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--raster',type=Path,required=True);a=ap.parse_args()
    import rasterio
    from rasterio.windows import Window
    b=json.loads((a.root/'raw/project_reference/country_masks_and_dictionary.json').read_text());mask=decode_mask(b,'mask_pastureYield_0083d.nc')
    region=pd.DataFrame(b['region']);region=region[region.Region_label_new.ne('no')];region['Region_maskID']=pd.to_numeric(region.Region_maskID,errors='coerce');region=region.dropna(subset=['Region_maskID']);region['M49_Country_Code']=region.M49_Country_Code.map(m49)
    acc=np.zeros((int(mask['Band1'].max())+1,3));block=2048
    with rasterio.open(a.raster) as src:
        if src.crs.to_epsg()!=4326 or src.count!=1:raise ValueError('Expected one-band EPSG:4326 GPW dominant-class raster')
        if src.transform.b!=0 or src.transform.d!=0:raise ValueError('Rotated rasters unsupported')
        for row in range(0,src.height,block):
            h=min(block,src.height-row);ys=src.transform.f+(row+np.arange(h)+.5)*src.transform.e;ri=nearest_indices(mask['lat'],ys);weights=cell_area_ha(ys,src.transform.a,src.transform.e)
            for col in range(0,src.width,block):
                w=min(block,src.width-col);x=src.transform.c+(col+np.arange(w)+.5)*src.transform.a;ci=nearest_indices(mask['lon'],x)
                arr=src.read(1,window=Window(col,row,w,h));codes=mask['Band1'][np.ix_(ri,ci)].astype(int)
                if not np.isin(arr,[0,1,2,255]).all():raise ValueError('Non-v1 class encountered; do not mix versions')
                for k in [0,1,2]:
                    ok=(arr==k)&(codes>0)
                    acc[:,k]+=np.bincount(codes[ok],weights=np.broadcast_to(weights[:,None],arr.shape)[ok],minlength=len(acc))
    out=pd.DataFrame({'Region_maskID':np.arange(len(acc)),'other_cover_ha':acc[:,0],'cultivated_grassland_cover_ha':acc[:,1],'natural_seminatural_grassland_cover_ha':acc[:,2]}).merge(region[['Region_maskID','M49_Country_Code']],on='Region_maskID',how='left',validate='one_to_one')
    out['year']=2020;out['source_id']='R11';out['country_boundary_resolution']='5 arc minutes';out['status']='land_cover_sensitivity_not_grazing_use'
    out.to_csv(a.root/'processed/GPW_2020_country_land_cover.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__':main()
