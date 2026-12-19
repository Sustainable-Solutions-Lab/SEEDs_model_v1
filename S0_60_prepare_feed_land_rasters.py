"""Stream feed/land raster sources into documented national diagnostics.

Uses source GeoTIFF tags, a retained project country mask, NumPy, tifffile,
h5py and libtiff (or tifffile's codecs). Does not alter the national C/G/F
contract or infer afforestation eligibility. Country boundaries remain the
project's 5-arcminute mask; shared IDs and unmatched areas are explicit.
"""
from pathlib import Path
import argparse, base64, ctypes, ctypes.util, hashlib, json, math, os, sys, zlib
import numpy as np
import pandas as pd
import tifffile
import h5py
import xml.etree.ElementTree as ET

VERSION='feed_land_spatial_preparation_20261020_v2'
RADIUS=6371007.181

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def nearest(source,target):
    order=np.argsort(source);s=np.asarray(source)[order];t=np.asarray(target)
    hi=np.clip(np.searchsorted(s,t),1,len(s)-1);lo=hi-1
    return order[np.where(abs(t-s[lo])<=abs(t-s[hi]),lo,hi)]

def eckert_iv_inverse(x,y,radius=6378137.0):
    """Spherical Eckert IV, central meridian and false origin zero.

    Exact inverse of the PROJ Eckert IV equations for this published grid.
    Invalid outer ellipse coordinates return NaN instead of edge clipping.
    """
    cy=2*radius*math.sqrt(math.pi/(4+math.pi))
    cx=2*radius/math.sqrt(math.pi*(4+math.pi))
    s=np.asarray(y,dtype=float)/cy
    theta=np.arcsin(np.clip(s,-1,1))
    sinlat=(theta+np.sin(theta)*np.cos(theta)+2*np.sin(theta))/(2+math.pi/2)
    lat=np.rad2deg(np.arcsin(np.clip(sinlat,-1,1)))
    lon=np.rad2deg(np.asarray(x,dtype=float)/(cx*(1+np.cos(theta))))
    valid=(np.abs(s)<=1)&(np.abs(lon)<=180+1e-8)&(np.abs(sinlat)<=1+1e-10)
    return np.where(valid,lon,np.nan),np.where(valid,lat,np.nan)

class Tiff:
    def __init__(self,path):
        self.path=Path(path);self.tif=tifffile.TiffFile(path);p=self.tif.pages[0]
        self.h,self.w=p.imagelength,p.imagewidth;self.samples=p.samplesperpixel
        self.dtype=np.dtype(p.dtype);self.geo=self.tif.geotiff_metadata or {}
        self.scale=tuple(p.tags['ModelPixelScaleTag'].value)
        self.tie=tuple(p.tags['ModelTiepointTag'].value)
        if self.tie[:3]!=(0.,0.,0.):raise ValueError('Nonzero raster tiepoint requires explicit adapter')
        self.nodata=float(p.tags['GDAL_NODATA'].value) if 'GDAL_NODATA' in p.tags else np.nan
        self.value_scale=np.ones(self.samples);self.value_offset=np.zeros(self.samples)
        self.gdal_metadata=str(p.tags['GDAL_METADATA'].value) if 'GDAL_METADATA' in p.tags else ''
        if self.gdal_metadata:
            for item in ET.fromstring(self.gdal_metadata).iter('Item'):
                role=item.get('role',item.get('name','')).lower()
                if role in ['scale','offset']:
                    sample=int(item.get('sample','0'))
                    if sample<0 or sample>=self.samples:raise ValueError('Invalid band metadata')
                    (self.value_scale if role=='scale' else self.value_offset)[sample]=float(item.text)
        self.lib=None;self.handle=None
        if p.is_tiled or p.planarconfig!=1:
            self.array=p.asarray()
            if self.array.ndim==2:self.array=self.array[:,:,None]
        else:
            name=ctypes.util.find_library('tiff')
            if not name and os.name=='nt':
                for n in ['libtiff.dll','tiff.dll']:
                    q=Path(sys.prefix)/'Library/bin'/n
                    if q.exists():name=str(q);break
            if name:
                lib=ctypes.CDLL(name)
                lib.TIFFOpen.argtypes=[ctypes.c_char_p,ctypes.c_char_p];lib.TIFFOpen.restype=ctypes.c_void_p
                lib.TIFFReadScanline.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint32,ctypes.c_uint16]
                lib.TIFFReadScanline.restype=ctypes.c_int
                lib.TIFFClose.argtypes=[ctypes.c_void_p]
                handle=lib.TIFFOpen(str(self.path).encode('utf-8'),b'r')
                if not handle:raise OSError(f'Cannot open {path}')
                self.lib,self.handle=lib,handle
            else:
                self.array=p.asarray()
                if self.array.ndim==2:self.array=self.array[:,:,None]

    def read(self,start,count):
        stop=min(start+count,self.h)
        if self.handle:
            a=np.empty((stop-start,self.w,self.samples),dtype=self.dtype)
            for row in range(start,stop):
                if self.lib.TIFFReadScanline(self.handle,a[row-start].ctypes.data,row,0)!=1:
                    raise IOError(f'Failed TIFF scanline {self.path}:{row}')
        else:a=self.array[start:stop].copy()
        a=a.astype(float)
        if np.isfinite(self.nodata):a[a==self.nodata]=np.nan
        return a*self.value_scale+self.value_offset

    def close(self):
        if self.handle:self.lib.TIFFClose(self.handle);self.handle=None
        self.tif.close()

    def coordinates(self,start,count):
        return (self.tie[3]+(np.arange(self.w)+.5)*self.scale[0],self.tie[4]-(np.arange(start,min(start+count,self.h))+.5)*self.scale[1])

class Spatial:
    def __init__(self,raw,out,resume=False):
        self.raw,self.out=raw,out;self.dest=out/'supplemental/spatial';self.dest.mkdir(parents=True,exist_ok=True)
        self.outputs={};self.checks={};self.inputs={}
        if resume:
            previous=json.loads((self.dest/'manifest.json').read_text(encoding='utf-8'))
            for name,meta in previous['outputs'].items():
                if sha(self.dest/name)!=meta['sha256']:raise ValueError('Modified prior output: '+name)
            for name,digest in previous['inputs'].items():
                if sha(raw/name)!=digest:raise ValueError('Changed source requires full run: '+name)
            self.outputs=previous['outputs'];self.inputs=previous['inputs'];self.checks=previous['checks']
        path=raw/'S25_SEEDS_Reference/country_masks_and_dictionary.json'
        self.inputs[str(path.relative_to(raw))]=sha(path)
        b=json.loads(path.read_text(encoding='utf-8'))
        m=b['masks']['mask_pastureYield_0083d.nc']
        m={k:np.frombuffer(zlib.decompress(base64.b64decode(v['data_zlib_b64'])),dtype=v['dtype']).reshape(v['shape']) for k,v in m.items()}
        self.lat=m['lat'];self.lon=((m['lon']+180)%360)-180
        self.mask=np.nan_to_num(m['Band1'],nan=0).astype(int)
        self.mask=np.where(self.mask>0,self.mask,0)
        self.n=int(self.mask.max())+1
        r=pd.read_csv(out/'supplemental/country_crosswalk.csv',dtype={'M49_Country_Code':str})
        r['Region_maskID']=pd.to_numeric(r.Region_maskID,errors='coerce')
        rows=[]
        for key,g in r[r.Region_maskID.notna()].groupby('Region_maskID'):
            rows.append(dict(Region_maskID=int(key),M49_Country_Code=g.M49_Country_Code.iloc[0] if len(g)==1 else None,countries=';'.join(g.M49_Country_Code),mapping_status='unique_model_country' if len(g)==1 else 'shared_mask_no_disaggregation'))
        self.cross=pd.DataFrame(rows)
        self.write(self.cross,'country_mask_crosswalk.csv','Shared masks are not copied to multiple countries')

    def source(self,p):
        self.inputs[str(p.relative_to(self.raw))]=sha(p);return p

    def write(self,d,name,meaning):
        p=self.dest/name;tmp=p.with_suffix(p.suffix+'.tmp');d.to_csv(tmp,index=False,encoding='utf-8-sig');tmp.replace(p)
        self.outputs[name]={'rows':len(d),'description':meaning,'sha256':sha(p)}
        return d

    def codes(self,x,y):
        return self.mask[np.ix_(nearest(self.lat,y),nearest(self.lon,x))]

    def append_codes(self,d):
        return d.merge(self.cross,on='Region_maskID',how='left',validate='many_to_one')

    def inventory(self):
        rows=[]
        for p in sorted(self.raw.glob('S*/*.tif'))+sorted((self.raw/'S16_EarthStat_Monfreda/Monfreda_YieldPerHectare').glob('*.tif')):
            with tifffile.TiffFile(p) as t:
                q=t.pages[0];geo=t.geotiff_metadata or {}
                rows.append(dict(file=str(p.relative_to(self.raw)),size_bytes=p.stat().st_size,height=q.imagelength,width=q.imagewidth,bands=q.samplesperpixel,dtype=str(q.dtype),pixel_scale=str(geo.get('ModelPixelScale')),tiepoint=str(geo.get('ModelTiepoint')),crs=str(geo.get('PCSCitationGeoKey',geo.get('GeographicTypeGeoKey'))),nodata=str(q.tags['GDAL_NODATA'].value) if 'GDAL_NODATA' in q.tags else 'not_declared',compression=str(q.compression),gdal_metadata=str(q.tags['GDAL_METADATA'].value) if 'GDAL_METADATA' in q.tags else ''))
        self.write(pd.DataFrame(rows),'raster_inventory.csv','Actual tags; projected TCC is not treated as longitude/latitude')
        p=next((self.raw/'S18_Copernicus_LC_2020').glob('*.nc'));self.source(p)
        with h5py.File(p) as f:
            q=f['lccs_class'];vals=list(map(int,q.attrs['flag_values']))
            raw=q.attrs['flag_meanings'];raw=raw[0] if isinstance(raw,np.ndarray) else raw
            if isinstance(raw,bytes):raw=raw.decode()
            labels=str(raw).split()
            if len(vals)!=len(labels):raise ValueError('LCCS flags/labels mismatch')
            self.write(pd.DataFrame({'class_value':vals,'source_label':labels}),'copernicus_class_dictionary.csv','Original LCCS classes; no mosaic-to-C/G/F allocation')
            self.checks['copernicus_geometry']={'shape':list(q.shape),'lat_bounds':[float(f['lat'][0]),float(f['lat'][-1])],'lon_bounds':[float(f['lon'][0]),float(f['lon'][-1])],'classes':len(vals)}

    def hayek(self):
        root=self.raw/'S17_Hayek_2024';a=Tiff(self.source(root/'pastures_coi_AGB_kg_ha.tif'));area=Tiff(self.source(root/'pastures_coi_Area_ha.tif'))
        if (a.h,a.w)!=(area.h,area.w) or max(abs(a.tie[3]-area.tie[3]),abs(a.tie[4]-area.tie[4]),abs(a.scale[0]-area.scale[0])*a.w,abs(a.scale[1]-area.scale[1])*a.h)/a.scale[0]>.01:raise ValueError('AGB/area alignment requires conservative remapping')
        sums=np.zeros((a.samples,self.n));weights=sums.copy();counts=sums.copy();global_sum=np.zeros(a.samples)
        try:
            for start in range(0,a.h,64):
                v=a.read(start,64);w=area.read(start,64)[:,:,0];x,y=a.coordinates(start,64);codes=self.codes(x,y)
                for band in range(a.samples):
                    z=v[:,:,band];valid=np.isfinite(w)&(w>0)&np.isfinite(z)&(z>=0)
                    sums[band]+=np.bincount(codes[valid],weights=z[valid]*w[valid],minlength=self.n)
                    weights[band]+=np.bincount(codes[valid],weights=w[valid],minlength=self.n)
                    counts[band]+=np.bincount(codes[valid],minlength=self.n)
                    global_sum[band]+=float(np.sum(z[valid]*w[valid]))
        finally:a.close();area.close()
        rows=[]
        for band in range(len(sums)):
            for c in np.flatnonzero(weights[band]>0):rows.append(dict(Region_maskID=int(c),source_band=band+1,valid_pasture_area_ha=weights[band,c],gross_AGB_kg_DM_ha=sums[band,c]/weights[band,c],annual_gross_biomass_kg_DM=sums[band,c],pixels=int(counts[band,c]),yield_basis='gross_AGB_no_utilization_applied'))
        self.write(self.append_codes(pd.DataFrame(rows)),'hayek_AGB_country.csv','Area-weighted source bands; missing utilization is not filled')
        resid=np.sum(sums,axis=1)-global_sum
        if not np.allclose(resid,0,rtol=0,atol=np.maximum(1.,global_sum*1e-12)):raise ValueError('AGB global sum not conserved')
        self.checks['hayek']={'global_annual_gross_DM_kg':global_sum.tolist(),'country_partition_residual_kg':resid.tolist(),'mask_zero_annual_DM_kg':sums[:,0].tolist()}

    def luicube(self):
        results=[];summary={}
        for p in sorted((self.raw/'S15_LUIcube_2020').glob('*.tif')):
            print('RASTER '+p.name,flush=True);a=Tiff(self.source(p))
            if int(a.geo.get('GTModelTypeGeoKey',0))!=2:raise ValueError('LUIcube expected geographic grid')
            sums=np.zeros(self.n);counts=np.zeros(self.n);total=0.
            try:
                for start in range(0,a.h,64):
                    v=a.read(start,64)[:,:,0];x,y=a.coordinates(start,64);codes=self.codes(x,y)
                    valid=np.isfinite(v)&(v>=0)
                    sums+=np.bincount(codes[valid],weights=v[valid],minlength=self.n);counts+=np.bincount(codes[valid],minlength=self.n);total+=float(v[valid].sum())
            finally:a.close()
            unit='km2' if 'area_km2' in p.name else 't_C'
            for c in np.flatnonzero(counts>0):results.append(dict(source_file=p.name,Region_maskID=int(c),value=sums[c],source_unit=unit,valid_pixels=int(counts[c]),feed_boundary='excluded_wood_harvest' if 'owlwood' in p.name else 'grazing_harvest_or_land_source_not_yet_effective_intake'))
            if not np.isclose(sums.sum(),total,rtol=1e-12,atol=1e-4):raise ValueError('Extensive raster sum not conserved')
            summary[p.name]={'global_total':total,'partition_residual':float(sums.sum()-total),'mask_zero_total':float(sums[0]),'unit':unit}
        d=self.append_codes(pd.DataFrame(results));self.write(d,'luicube_country_totals_2020.csv','Extensive per-pixel quantities summed exactly; no extra area multiplication')
        w=pd.DataFrame(results).pivot(index='Region_maskID',columns='source_file',values='value')
        required=['2020area_km2_GL-notrees.tif','2020area_km2_GL-owl.tif','2020HANPPharv_tC_GL-notrees.tif','2020HANPPharv_tC_GL-owlgrazing.tif']
        if set(required)<=set(w):
            q=pd.DataFrame(index=w.index)
            q['source_grazing_area_ha']=(w[required[0]]+w[required[1]])*100
            q['grazing_harvest_t_C']=w[required[2]]+w[required[3]]
            q['harvested_biomass_kg_at_source_C_fraction_0p5']=q.grazing_harvest_t_C/0.5*1000
            q['harvested_biomass_kg_per_source_ha']=q.harvested_biomass_kg_at_source_C_fraction_0p5/q.source_grazing_area_ha.where(q.source_grazing_area_ha>0)
            q['status']='harvest_proxy_requires_loss_and_FAO_land_boundary_reconciliation'
            self.write(self.append_codes(q.reset_index()),'luicube_grazing_harvest_proxy.csv','0.5 carbon fraction follows supplied author script; this is not approved effective intake yield')
        self.checks['luicube']=summary

    def monfreda(self):
        root=self.raw/'S16_EarthStat_Monfreda/Monfreda_YieldPerHectare'
        wanted=['alfalfa','beetfor','cabbagefor','carrotfor','clover','fornes','grassnes','maizefor','mixedgrass','ryegrass','sorghumfor','turnipfor','swedefor']
        rows=[]
        for crop in wanted:
            p=root/(crop+'_YieldPerHectare.tif')
            if not p.exists():continue
            print('FORAGE '+crop,flush=True);a=Tiff(self.source(p));sums=np.zeros(self.n);weights=sums.copy();counts=sums.copy()
            try:
                for start in range(0,a.h,64):
                    v=a.read(start,64)[:,:,0];x,y=a.coordinates(start,64);codes=self.codes(x,y)
                    lat_weight=np.cos(np.deg2rad(y))[:,None]*np.ones((1,a.w))
                    valid=np.isfinite(v)&(v>0)
                    sums+=np.bincount(codes[valid],weights=v[valid]*lat_weight[valid],minlength=self.n)
                    weights+=np.bincount(codes[valid],weights=lat_weight[valid],minlength=self.n)
                    counts+=np.bincount(codes[valid],minlength=self.n)
            finally:a.close()
            for c in np.flatnonzero(weights>0):rows.append(dict(Region_maskID=int(c),crop=crop,positive_pixel_area_weighted_yield_t_ha=sums[c]/weights[c],positive_pixels=int(counts[c]),reference_period='1997-2003',status='spatial_diagnostic_not_crop_harvest_area_weighted_not_DM'))
        self.write(self.append_codes(pd.DataFrame(rows)),'monfreda_forage_yield_diagnostics.csv','Weights are grid-cell area on positive yield pixels, not crop harvested area; no 2020/DMI promotion')

    def tcc(self):
        p=self.raw/'S19_Roebroek_TCC/tcc_current_climate.tif';a=Tiff(self.source(p))
        if 'Eckert_IV' not in str(a.geo) or a.scale[:2]!=(1000.,1000.):raise ValueError('TCC projection/scale changed')
        counts=np.zeros(self.n);sums=counts.copy();outside=0;valid_total=0;minimum=np.inf;maximum=-np.inf
        try:
            for start in range(0,a.h,32):
                v=a.read(start,32)[:,:,0];x,y=a.coordinates(start,32)
                finite=np.isfinite(v)
                if np.any(finite&((v<0)|(v>100))):raise ValueError('TCC values outside 0-100 after declared scale/offset')
                if finite.any():minimum=min(minimum,float(v[finite].min()));maximum=max(maximum,float(v[finite].max()))
                lon,lat=eckert_iv_inverse(x[None,:],y[:,None])
                valid=np.isfinite(v)&(v>=0)&(v<=100)
                domain=np.isfinite(lon)&np.isfinite(lat)
                outside+=int((valid&~domain).sum());valid&=domain
                ii=nearest(self.lat,np.nan_to_num(lat,nan=0));jj=nearest(self.lon,np.nan_to_num(lon,nan=0))
                codes=self.mask[ii,jj]
                counts+=np.bincount(codes[valid],minlength=self.n);sums+=np.bincount(codes[valid],weights=v[valid],minlength=self.n);valid_total+=int(valid.sum())
        finally:a.close()
        rows=[dict(Region_maskID=int(c),valid_equal_area_pixels=int(counts[c]),valid_area_ha=counts[c]*100,mean_TCC_percent=sums[c]/counts[c],canopy_equivalent_ha=sums[c],status='climate_suitability_diagnostic_not_eligible_afforestation_area') for c in np.flatnonzero(counts>0)]
        if int(counts.sum())!=valid_total:raise ValueError('TCC pixel partition fails')
        self.write(self.append_codes(pd.DataFrame(rows)),'tcc_country_diagnostics.csv','1 km2 equal-area pixels; canopy-equivalent area is not forest extent or available land')
        self.checks['tcc']={'valid_pixels':valid_total,'valid_values_outside_projection':outside,'country_mask_zero_pixels':int(counts[0]),'inverse_origin':list(map(float,eckert_iv_inverse(0.,0.))),'declared_value_scale':a.value_scale.tolist(),'declared_value_offset':a.value_offset.tolist(),'physical_range_percent':[minimum,maximum]}

    def landcover(self):
        p=next((self.raw/'S18_Copernicus_LC_2020').glob('*.nc'))
        totals=np.zeros((self.n,256));global_area=0.;unknown_class_pixels=0
        with h5py.File(p) as f:
            q=f['lccs_class'];lat=np.asarray(f['lat']);lon=np.asarray(f['lon']);bounds=np.asarray(f['lat_bounds']);dlon=abs(float(lon[1]-lon[0]))
            xindex=nearest(self.lon,lon);yindex=nearest(self.lat,lat)
            class_set=np.asarray(q.attrs['flag_values'],int)
            allowed=np.zeros(256,dtype=bool);allowed[class_set]=True
            tile_rows,tile_cols=(q.chunks[-2:] if q.chunks else (256,2048))
            for start in range(0,len(lat),tile_rows):
                stop=min(start+tile_rows,len(lat))
                rowarea=RADIUS**2*np.deg2rad(dlon)*abs(np.sin(np.deg2rad(bounds[start:stop,1]))-np.sin(np.deg2rad(bounds[start:stop,0])))/10000.
                for col in range(0,len(lon),tile_cols):
                    last=min(col+tile_cols,len(lon))
                    v=np.asarray(q[0,start:stop,col:last],dtype=np.uint8)
                    codes=self.mask[np.ix_(yindex[start:stop],xindex[col:last])].astype(np.int32)
                    valid=(v>0)&allowed[v];unknown_class_pixels+=int((~allowed[v]).sum())
                    weights=np.broadcast_to(rowarea[:,None],v.shape)
                    combined=codes*256+v
                    totals+=np.bincount(combined[valid],weights=weights[valid],minlength=self.n*256).reshape(self.n,256)
                    global_area+=float(weights[valid].sum())
                print('LANDCOVER rows '+str(stop)+'/'+str(len(lat)),flush=True)
        if not np.isclose(totals.sum(),global_area,rtol=1e-11,atol=.01):raise ValueError('LCCS area partition not conserved')
        ci,cl=np.nonzero(totals)
        d=pd.DataFrame({'Region_maskID':ci,'class_value':cl,'area_ha':totals[ci,cl]})
        labels=pd.read_csv(self.dest/'copernicus_class_dictionary.csv')
        self.write(self.append_codes(d.merge(labels,on='class_value',validate='many_to_one')),'copernicus_country_class_areas_2020.csv','Spherical cell areas with 5-arcminute country mask; land-cover classes do not replace FAO C/G/F')
        self.checks['landcover']={'global_valid_class_area_ha':global_area,'partition_residual_ha':float(totals.sum()-global_area),'unknown_class_pixels':unknown_class_pixels,'country_mask_zero_area_ha':float(totals[0].sum()),'sphere_radius_m':RADIUS}

    def finish(self):
        self.write(pd.DataFrame([dict(file=k,**{x:v[x] for x in ['rows','description']}) for k,v in self.outputs.items()]),'table_catalog.csv','Spatial output catalog')
        (self.dest/'manifest.json').write_text(json.dumps({'version':VERSION,'inputs':self.inputs,'outputs':self.outputs,'checks':self.checks,'status':'spatial_sources_prepared_not_promoted','main_model_modified':False},indent=2),encoding='utf-8')
        print(json.dumps({'status':'completed','tables':len(self.outputs),'checks':self.checks}),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--raw-root',type=Path);ap.add_argument('--output',type=Path)
    ap.add_argument('--steps',default='inventory,hayek,luicube,monfreda,tcc,landcover',help='Comma-separated stages; full preprocessing is the default')
    ap.add_argument('--resume-manifest',action='store_true',help='Verify and retain existing source/output records while rerunning explicitly selected stages')
    a=ap.parse_args();code=Path(__file__).resolve().parent;base=code/'input/Land/Feed_pasture'
    if a.steps!='inventory,hayek,luicube,monfreda,tcc,landcover' and not a.resume_manifest:
        raise ValueError('Partial updates require --resume-manifest to preserve complete output records')
    p=Spatial(a.raw_root or base/'raw_update_20261020',a.output or base/'verified_20261020',resume=a.resume_manifest)
    for stage in a.steps.split(','):
        if stage not in ['inventory','hayek','luicube','monfreda','tcc','landcover']:raise ValueError(stage)
        print('START '+stage,flush=True);getattr(p,stage)();print('DONE '+stage,flush=True)
    p.finish()

if __name__=='__main__':main()
