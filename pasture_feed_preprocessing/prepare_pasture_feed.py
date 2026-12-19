"""SEEDS pasture/feed candidate-input preparation. Never modifies active inputs.

Run: python prepare_pasture_feed.py --root /path/to/package
Dependencies: numpy, pandas, Pillow; rasterio OR system libtiff for GeoTIFF.
The residue NetCDF module runs separately with h5py (see prepare_residue.py).
Outputs are CSV and JSON; export_model_inputs.mjs creates the Excel interfaces.
"""
from pathlib import Path
import argparse, base64, ctypes, ctypes.util, hashlib, json, os, struct, sys, zipfile, zlib
import numpy as np
import pandas as pd

def m49(x):
    if x is None or pd.isna(x): return None
    s=str(x).strip().lstrip("'")
    try: return f'{int(float(s)):03d}'
    except ValueError: raise ValueError(f'Invalid M49 identifier: {x!r}')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def write(df, root, name):
    p=root/'processed'/name;p.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(p,index=False,encoding='utf-8-sig');return df

def read_tiff(path):
    """Read declared GeoTIFF geometry; no hardcoded global origin/resolution."""
    try:
        import rasterio
        with rasterio.open(path) as src:
            if src.crs.to_epsg()!=4326:raise ValueError('Expected EPSG:4326')
            a=np.moveaxis(src.read(),0,-1).astype(float)
            if src.nodata is not None: a[a==src.nodata]=np.nan
            return a, (src.transform.c,src.transform.f,src.transform.a,-src.transform.e)
    except ImportError: pass
    from PIL.TiffImagePlugin import ImageFileDirectory_v2
    with open(path,'rb') as f:
        header=f.read(8);endian='<' if header[:2]==b'II' else '>'
        if struct.unpack(endian+'H',header[2:4])[0]!=42:raise ValueError('Use rasterio for BigTIFF')
        tags=ImageFileDirectory_v2(header);f.seek(struct.unpack(endian+'I',header[4:])[0]);tags.load(f)
    w,h,s=int(tags[256]),int(tags[257]),int(tags.get(277,1))
    if tags.get(284,1)!=1 or any(v!=32 for v in tags[258]) or any(v!=3 for v in tags[339]):
        raise ValueError('libtiff adapter supports contiguous float32 rasters only; use rasterio')
    if 4326 not in tags.get(34735,()):raise ValueError('GeoTIFF must declare EPSG:4326')
    tie=tags[33922];scale=tags[33550]
    if tie[:3]!=(0.,0.,0.):raise ValueError('Unsupported raster tiepoint; use rasterio')
    libname=ctypes.util.find_library('tiff')
    if not libname and os.name=='nt':
        for candidate in ['libtiff.dll','tiff.dll']:
            path_dll=Path(sys.prefix)/'Library/bin'/candidate
            if path_dll.exists():libname=str(path_dll);break
    if not libname:raise ImportError('Install/use rasterio in your geospatial environment')
    lib=ctypes.CDLL(libname)
    lib.TIFFOpen.argtypes=[ctypes.c_char_p,ctypes.c_char_p];lib.TIFFOpen.restype=ctypes.c_void_p
    lib.TIFFReadScanline.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint32,ctypes.c_uint16]
    lib.TIFFClose.argtypes=[ctypes.c_void_p]
    lib.TIFFSetWarningHandler.argtypes=[ctypes.c_void_p];lib.TIFFSetWarningHandler(None)
    handle=lib.TIFFOpen(str(path).encode(),b'r')
    if not handle:raise OSError(f'Cannot open {path}')
    a=np.empty((h,w,s),dtype=np.float32)
    try:
        for row in range(h):
            if lib.TIFFReadScanline(handle,a[row].ctypes.data,row,0)!=1:raise OSError(f'TIFF row {row} failed')
    finally:lib.TIFFClose(handle)
    nodata=tags.get(42113,'nan')
    if str(nodata).strip()!='nan':a[a==float(nodata)]=np.nan
    return a,(tie[3],tie[4],scale[0],scale[1])

def decode_mask(bundle,name):
    return {k:np.frombuffer(zlib.decompress(base64.b64decode(v['data_zlib_b64'])),dtype=v['dtype']).reshape(v['shape']) for k,v in bundle['masks'][name].items()}

def nearest_indices(source,target):
    order=np.argsort(source);s=np.asarray(source)[order];t=np.asarray(target)
    high=np.clip(np.searchsorted(s,t),1,len(s)-1);low=high-1
    take=np.where(abs(t-s[low])<=abs(t-s[high]),low,high)
    return order[take]

def weighted_country(codes,values,area):
    valid=(codes>0)&np.isfinite(area)&(area>0)&np.isfinite(values)&(values>=0)
    c=codes[valid].astype(int);w=area[valid].astype(float);v=values[valid].astype(float)
    denominator=np.bincount(c,weights=w);numerator=np.bincount(c,weights=w*v)
    count=np.bincount(c);keep=np.flatnonzero(denominator>0)
    return pd.DataFrame({'Region_maskID':keep,'mean':numerator[keep]/denominator[keep],
                         'area_ha':denominator[keep],'annual_DM_kg':numerator[keep],'n_pixels':count[keep]})

def prepare_pasture(root,bundle,region,config):
    src=root/'raw/zenodo_12688280'
    agb,geo=read_tiff(src/'pastures_coi_AGB_kg_ha.tif');area,ageo=read_tiff(src/'pastures_coi_Area_ha.tif')
    rows,cols=agb.shape[:2];x=geo[0]+(np.arange(cols)+.5)*geo[2];y=geo[1]-(np.arange(rows)+.5)*geo[3]
    # AREA is an extensive per-cell quantity. These two published grids have the
    # same dimensions and differ only by sub-pixel floating-point georeferencing.
    # Accept only <0.01 pixel displacement. Do not resample arbitrary area grids.
    drift=max(abs(ageo[0]-geo[0]),abs(ageo[1]-geo[1]),abs(ageo[2]-geo[2])*cols,abs(ageo[3]-geo[3])*rows)
    if area.shape[:2]!=(rows,cols) or drift/min(geo[2:])>.01:raise ValueError('Area grid requires conservative remapping')
    mask=decode_mask(bundle,'mask_pastureYield_0083d.nc')
    lon=((mask['lon']+180)%360)-180
    codes=mask['Band1'][np.ix_(nearest_indices(mask['lat'],y),nearest_indices(lon,x))]
    series=[]
    for band,label in [(0,'median'),(1,'upper_pixel_quantile'),(2,'lower_pixel_quantile')]:
        out=weighted_country(codes,agb[:,:,band],area[:,:,0]);out['source_band']=band+1;out['statistic']=label;series.append(out)
    out=pd.concat(series).merge(region[['M49_Country_Code','Region_maskID','Region_label_new']],on='Region_maskID',how='left',validate='many_to_one')
    out=out.rename(columns={'mean':'gross_AGB_kg_DM_ha'});out['source_id']='R02';out['temporal_basis']='2001-2020 mean annual productivity; pasture extent 2020'
    out['interpretation']='Area-weighted pixel estimates; bounds are not national confidence intervals'
    write(out,root,'pasture_AGB_country.csv')
    base=out[(out.statistic=='median') & out.M49_Country_Code.notna()].copy()
    requested=pd.DataFrame({'M49_Country_Code':config['included_m49']})
    coverage=requested.merge(base[['M49_Country_Code','gross_AGB_kg_DM_ha']],how='left',on='M49_Country_Code',validate='one_to_one')
    coverage['status']=np.where(coverage.gross_AGB_kg_DM_ha.isna(),'missing_mask_or_productivity',np.where(coverage.gross_AGB_kg_DM_ha<=0,'zero_yield_cannot_support_positive_feed','available'))
    write(coverage,root,'pasture_model_coverage.csv')
    cases=[]
    for label,fraction in config['offtake_sensitivity_cases'].items():
        if not 0<fraction<=1:raise ValueError('Offtake fractions must be in (0,1]')
        d=base.copy();d['case']=label;d['offtake_fraction']=fraction;d['effective_yield_kg_DM_ha']=d.gross_AGB_kg_DM_ha*fraction;d['status']='sensitivity_only_not_selected';cases.append(d)
    write(pd.concat(cases),root,'pasture_effective_yield_sensitivity.csv')
    # Exact current loader field name, despite its misleading legacy AGB label.
    # One export per explicit sensitivity case; none is chosen as model default.
    contracts={}
    for d in cases:
        selected=d[['M49_Country_Code','Region_label_new','effective_yield_kg_DM_ha','area_ha','offtake_fraction','case','status']].copy()
        selected=selected.rename(columns={'effective_yield_kg_DM_ha':'mean_AGB_kg_ha_weighted_by_area','area_ha':'sum_area_ha'})
        selected=requested.merge(selected,on='M49_Country_Code',how='left',validate='one_to_one')
        selected['status']=coverage.status.to_numpy()
        selected['case']=str(d['case'].iloc[0]);selected['offtake_fraction']=float(d['offtake_fraction'].iloc[0])
        contracts[str(d['case'].iloc[0])]=selected
    return out,contracts,{'area_grid_max_drift_pixels':drift/min(geo[2:]),'source_global_AGB_kg':float(np.nansum(agb[:,:,0].astype(float)*area[:,:,0])),'mapped_AGB_kg':float(base.annual_DM_kg.sum()),'mapped_area_ha':float(base.area_ha.sum())}

def prepare_land(root,region,config):
    file=root/'raw/fao/Inputs_LandUse_E_All_Data_(Normalized).zip'
    with zipfile.ZipFile(file) as z:
        name=next(x for x in z.namelist() if '(Normalized).csv' in x)
        df=pd.read_csv(z.open(name),encoding='utf-8-sig')
    selected=df[(df['Year'].between(2010,2020))&(df['Element Code']==5110)&df['Item Code'].isin([6620,6655,6633,6646,6800])].copy()
    selected['M49_Country_Code']=selected['Area Code (M49)'].map(m49)
    selected=selected[selected.M49_Country_Code.isin(region.M49_Country_Code)]
    if not selected.Unit.eq('1000 ha').all():raise ValueError('Unexpected FAO area unit')
    if selected.duplicated(['M49_Country_Code','Year','Item Code']).any():raise ValueError('Duplicate FAO key')
    selected['area_ha']=selected.Value*1000;selected['source_id']='R07';selected['release_date']=config['fao_release_date']
    write(selected,root,'land_FAOSTAT_source_2010_2020.csv')
    classify={6620:'cropland',6655:'grassland',6646:'forest'}
    core=selected[selected['Item Code'].isin(classify)].copy();core['Item']=core['Item Code'].map(classify)
    wide=core.pivot(index=['M49_Country_Code','Area','Item Code','Item','Element','Unit'],columns='Year',values='Value').reset_index()
    wide=wide.rename(columns={y:'Y'+str(y) for y in range(2010,2021)})
    wide['Land_account_definition']=np.where(wide.Item=='grassland','Permanent meadows and pastures; temporary forage remains in cropland','FAOSTAT definition')
    write(wide,root,'Land_cover_FAO_candidate.csv')
    check=selected.pivot(index=['M49_Country_Code','Year'],columns='Item Code',values='area_ha').reset_index()
    check['permanent_plus_temporary_ha']=check[6655]+check[6633]
    check['reported_pasture_minus_permanent_and_temporary_ha']=check.get(6800,pd.Series(np.nan,index=check.index))-check[6655]-check[6633]
    check['note']='Current FAO bulk does not report legacy total Pasture land (6800)' if 6800 not in check else 'Compare supplied components'
    write(check,root,'land_overlap_checks.csv')
    expected=pd.MultiIndex.from_product([config['included_m49'],range(2010,2021),[6620,6655,6646]],names=['M49_Country_Code','Year','Item Code'])
    found=core.set_index(['M49_Country_Code','Year','Item Code']).Value.reindex(expected)
    write(found[found.isna()].rename('missing_value').reset_index(),root,'land_missing_required.csv')
    return wide

def prepare_feed(root,region):
    src=root/'raw/ilri/05_Nutrient_composition.xlsx'
    d=pd.read_excel(src,sheet_name='Filtered');d.insert(0,'source_excel_row',np.arange(len(d))+2)
    cols={'IMPACT expanded naming':'feed_code','Dry matter % as fed':'dm_percent_as_fed','Crude protein % DM, Avg':'cp_percent_DM','Gross energy, MJ/Kg DM, Avg':'gross_energy_MJ_kg_DM','OM digestibility, Ruminant %,  Avg':'ruminant_OM_digestibility_percent','Energy digestibility, growing pig %, Avg':'pig_energy_digestibility_percent','Source of DM data':'DM_source_url'}
    d=d.rename(columns=cols)
    for c in ['dm_percent_as_fed','cp_percent_DM','gross_energy_MJ_kg_DM','ruminant_OM_digestibility_percent','pig_energy_digestibility_percent']:d[c]=pd.to_numeric(d[c],errors='coerce')
    d['dry_matter_fraction']=d.dm_percent_as_fed/100;d['source_id']='R09';d['source_sheet']='Filtered'
    d['source_record_id']='R09_Filtered_row_'+d.source_excel_row.astype(str)
    d['duplicate_feed_code']=d.feed_code.duplicated(keep=False)
    d['status']=np.where(d.dry_matter_fraction.between(0,1,inclusive='right'),'unit_valid_source_mapping_review','missing_or_invalid_DM')
    d.loc[d.duplicate_feed_code,'status']='multiple_feed_forms_require_explicit_mapping'
    write(d,root,'feed_nutrient_parameters.csv')
    # Preserve all four original categories; no stover-to-grain or occasional-to-grass reassignment.
    r=json.loads((root/'raw/project_reference/feed_extract.json').read_text())
    d=pd.DataFrame(r['FEED_RATIO']);d['M49_Country_Code']=d.M49_Country_Code.map(m49)
    original=['Grass (%)','grain (%)','stover (%)','occasional (%)']
    for c in original:d[c]=pd.to_numeric(d[c],errors='coerce')
    d['sum_percent']=d[original].sum(axis=1,min_count=4)
    out=d.melt(id_vars=['M49_Country_Code','Species','sum_percent'],value_vars=original,var_name='source_category',value_name='source_percent')
    out['share_raw']=out.source_percent/100
    out['share_normalized']=out.source_percent/out.sum_percent.where(out.sum_percent>0)
    out['status']=np.where(out.source_percent.isna(),'missing_source_category','historical_regional_proxy_needs_DMI_weights')
    write(out,root,'feed_source_shares_four_categories.csv')
    # Source inputs distributed with Smerald: preserve efficiency vs reciprocal units.
    inp=root/'raw/zenodo_7843730/input_extracted/input_data'
    fcr=pd.read_csv(inp/'FCR_herrero.csv',encoding='cp1252')
    fcr=fcr.rename(columns={'FCR (kg-protein/kg-feed-DW)':'protein_efficiency_kg_protein_per_kg_feed_DM'})
    fcr['feed_DM_kg_per_kg_protein']=1/fcr.protein_efficiency_kg_protein_per_kg_feed_DM.where(fcr.protein_efficiency_kg_protein_per_kg_feed_DM>0)
    fcr['status']='regional_system_proxy_not_per_head_or_per_fresh_product'
    write(fcr,root,'Herrero_regional_feed_efficiency.csv')
    res=pd.read_csv(inp/'RPR_updated_long.csv',encoding='cp1252')
    cross=region[['Area Code','M49_Country_Code']].dropna().drop_duplicates('Area Code')
    res=res.merge(cross,on='Area Code',how='left',validate='many_to_one')
    res['source_id']='R10';res['status']='source_raw_ratio_definition_preserved';write(res,root,'residue_production_ratio_parameters.csv')
    # A future validated DMI input can be ingested without fabricating currently missing values.
    template=pd.DataFrame(r['GLEAM2020'])[['M49_Country_Code','Species']].drop_duplicates()
    template['M49_Country_Code']=template.M49_Country_Code.map(m49)
    for c in ['dmi_kg_DM_per_head_day','feeding_days','source_year','source_id','cohort_stock_basis']:template[c]=None
    template['status']='requires_verified_complete_ration_intake'
    write(template,root,'DMI_required_input_template.csv')
    return d

def prepare_sahlin(root,region):
    f=root/'raw/sahlin/41893_2024_1398_MOESM3_ESM.xlsx'
    b=pd.read_excel(f,sheet_name='Background data 3');keys=pd.read_excel(f,sheet_name='Data')[['Country','ISO 3166 numeric']].drop_duplicates()
    b=b.merge(keys,on='Country',how='left',validate='one_to_one')
    b['M49_Country_Code']=b['ISO 3166 numeric'].map(lambda x:None if '/' in str(x) else m49(x))
    b['geography_flag']=np.where(b.M49_Country_Code.isna(),'combined_or_unmapped_do_not_split','single_country')
    b['source_id']='R06';b['status']='biodiversity_scenario_available_biomass_not_2020_observation'
    write(b,root,'Sahlin_scenario_grass_supply.csv')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--skip-raster',action='store_true')
    a=ap.parse_args();root=a.root;cfg=json.loads((root/'config.json').read_text());bundle=json.loads((root/'raw/project_reference/country_masks_and_dictionary.json').read_text())
    region=pd.DataFrame(bundle['region']);region['M49_Country_Code']=region.M49_Country_Code.map(m49)
    region=region.dropna(subset=['M49_Country_Code']).drop_duplicates('M49_Country_Code')
    # Separate historical entities and unmapped geometries; duplicate masks are not silently merged.
    region=region[region['Region_label_new'].ne('no') & region['ISO3 Code'].notna()].copy()
    region['Region_maskID']=pd.to_numeric(region.Region_maskID,errors='coerce')
    spatial=region[region.Region_maskID.notna() & (region.Region_maskID>0)].copy()
    if spatial.duplicated('Region_maskID').any():raise ValueError('Ambiguous model mask mapping')
    write(region[['M49_Country_Code','ISO3 Code','Region_label_new','Area Code','Region_maskID']],root,'country_crosswalk.csv')
    workbooks=[];summary={}
    if not a.skip_raster:
        out,contracts,summary=prepare_pasture(root,bundle,spatial,cfg)
        for case,data in contracts.items():workbooks.append({'filename':f'Pasture_DM_yield_{case}.xlsx','sheets':{'pasture_DM_yield':json.loads(data.to_json(orient='split'))}})
    land=prepare_land(root,region,cfg)
    workbooks.append({'filename':'Land_cover_base_candidate.xlsx','sheets':{'FAO':json.loads(land.to_json(orient='split'))}})
    prepare_feed(root,region);prepare_sahlin(root,region)
    (root/'metadata/model_workbooks.json').write_text(json.dumps(workbooks,ensure_ascii=False),encoding='utf-8')
    summary['land_contract_rows']=len(land);summary['active_inputs_modified']=False;summary['selected_offtake_default']=None
    (root/'metadata/processing_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary))
if __name__=='__main__':main()
