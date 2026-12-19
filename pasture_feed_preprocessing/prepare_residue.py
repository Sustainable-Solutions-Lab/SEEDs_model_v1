"""Aggregate Smerald's published 2020 mean residue fields using its own country grid.

Requires pandas, numpy and h5py. Grid-cell Mg DM are summed, not area-multiplied.
An optional export-cache writes the exact year slice plus source SHA for reuse.
"""
from pathlib import Path
import argparse,hashlib,json,base64,zlib
import numpy as np
import pandas as pd

FIELDS={'residue_production':'residue_production_t_DM','animal_usage':'feed_and_bedding_t_DM','burnt_residues':'burned_t_DM','other_usage':'other_off_field_t_DM','left_on_field':'retained_on_field_t_DM'}

def checksum(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def read_year(path,year,cache=None):
    try:
        import h5py
        with h5py.File(path) as f:
            keys=list(f.keys());yname=next(k for k in keys if k.lower() in ['year','time']);years=np.asarray(f[yname]);idx=np.flatnonzero(years==year)
            if len(idx)!=1:raise ValueError('Requested year missing or duplicated')
            data={}
            for name in FIELDS:
                ds=f[name];axes=[d[0].name.split('/')[-1] for d in ds.dims]
                units=ds.attrs.get('units',b'').decode()
                if units!='Mg/year':raise ValueError(f'Unexpected units: {units}')
                if set(axes)!={yname,'lat','lon'}:raise ValueError(f'Unexpected dimensions: {axes}')
                sl=[slice(None)]*3;sl[axes.index(yname)]=int(idx[0]);a=np.asarray(ds[tuple(sl)],float)
                rem=[x for x in axes if x!=yname]
                if rem==['lon','lat']:a=a.T
                fill=ds.attrs.get('_FillValue',np.nan)
                a[a==fill]=np.nan;data[name]=a
            data.update(lat=np.asarray(f['lat']),lon=np.asarray(f['lon']))
        if cache:
            encoded={k:{'shape':v.shape,'data_zlib_b64':base64.b64encode(zlib.compress(v.astype('<f8').tobytes())).decode()} for k,v in data.items()}
            cache.write_text(json.dumps({'source_sha256':checksum(path),'year':year,'arrays':encoded}),encoding='utf-8')
        return data
    except ImportError:
        if not cache or not cache.exists():raise ImportError('h5py is required for the first extraction')
        d=json.loads(cache.read_text())
        if d['year']!=year or d['source_sha256']!=checksum(path):raise ValueError('Cached slice does not match the source and year')
        return {k:np.frombuffer(zlib.decompress(base64.b64decode(v['data_zlib_b64'])),dtype='<f8').reshape(v['shape']) for k,v in d['arrays'].items()}

def aggregate(data,grid,region,year=2020):
    if grid.duplicated(['lat','lon']).any():raise ValueError('Duplicate grid centers')
    lat,lon=data['lat'],data['lon'];index=pd.MultiIndex.from_product([lat,lon],names=['lat','lon'])
    g=grid.set_index(['lat','lon'])['Area Code'].reindex(index)
    out=pd.DataFrame({'ISO3 Code':g.to_numpy()})
    for src,col in FIELDS.items():out[col]=data[src].reshape(-1)
    out['unmapped']=out['ISO3 Code'].isna()
    totals=out[list(FIELDS.values())].sum(min_count=1)
    grouped=out.groupby('ISO3 Code')[list(FIELDS.values())].sum(min_count=1).reset_index()
    grouped=grouped.merge(region[['ISO3 Code','M49_Country_Code']].dropna().drop_duplicates('ISO3 Code'),on='ISO3 Code',how='left',validate='many_to_one')
    grouped['year']=year;grouped['source_id']='R10';grouped['feed_only_t_DM']=np.nan
    grouped['feed_definition']='Feed and bedding combined; edible fraction unavailable'
    grouped['mass_balance_residual_t_DM']=grouped.residue_production_t_DM-grouped[['feed_and_bedding_t_DM','burned_t_DM','other_off_field_t_DM','retained_on_field_t_DM']].sum(axis=1,min_count=4)
    max_res=float(abs(grouped.mass_balance_residual_t_DM).max())
    if max_res>max(1.,float(totals.iloc[0])*1e-6):raise ValueError(f'Residue balance fails: {max_res}')
    summary={'global_totals_t_DM':totals.to_dict(),'country_rows':len(grouped),'max_country_balance_residual_t_DM':max_res,'unmapped_grid_totals_t_DM':out.loc[out.unmapped,list(FIELDS.values())].sum(min_count=1).to_dict()}
    return grouped,summary

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--year',type=int,default=2020);ap.add_argument('--extract-only',action='store_true');a=ap.parse_args()
    r=a.root;f=r/'raw/kit/crop_residue_usage_mean.nc'
    if not f.exists():f=r/'raw/kit/extracted/crop_residue_usage_mean.nc'
    cache=r/'metadata/residue_2020_slice.json';data=read_year(f,a.year,cache)
    if a.extract_only:print(json.dumps({'source_sha256':checksum(f),'arrays':{k:v.shape for k,v in data.items()}}));return
    grid=pd.read_csv(r/'raw/zenodo_7843730/input_extracted/input_data/global_country_grid.txt',sep=' ')
    region=pd.read_csv(r/'processed/country_crosswalk.csv',dtype={'M49_Country_Code':str});out,summary=aggregate(data,grid,region,a.year)
    out.to_csv(r/'processed/residue_use_2020_country.csv',index=False,encoding='utf-8-sig')
    (r/'metadata/residue_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary))
if __name__=='__main__':main()
