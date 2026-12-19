"""Capture only SEEDS country/mask and feed reference inputs, with source hashes."""
from pathlib import Path
import argparse,base64,hashlib,json,zlib
import h5py,numpy as np,pandas as pd

def main():
    a=argparse.ArgumentParser();a.add_argument('--project-root',type=Path,required=True);a.add_argument('--root',type=Path,required=True);o=a.parse_args();p=o.project_root;r=o.root/'raw/project_reference';r.mkdir(parents=True,exist_ok=True)
    files=[p/'src/dict_v3.xlsx',p/'input/Land/Feed_pasture/Grass_feed_ratio_by_country_livestock_refilled.xlsx',p/'input/Land/Feed_pasture/Feed_need_per_head_by_country_livestcok_refilled.xlsx']
    bundle={'region':pd.read_excel(files[0],sheet_name='region').replace({np.nan:None}).to_dict('records'),'masks':{}}
    for name in ['mask_pastureYield_0083d.nc','mask_LUH2_025d.nc']:
        f=p/'input/Land/LUH2_GCB2019/data'/name;files.append(f)
        with h5py.File(f) as ds:bundle['masks'][name]={k:{'shape':ds[k].shape,'dtype':str(ds[k].dtype),'data_zlib_b64':base64.b64encode(zlib.compress(np.asarray(ds[k][()]).tobytes())).decode()} for k in ds if ds[k].ndim>0}
    (r/'country_masks_and_dictionary.json').write_text(json.dumps(bundle,ensure_ascii=True))
    ratio=pd.read_excel(files[1],sheet_name='country_level_weighted');ratio['source_excel_row']=np.arange(len(ratio))+2
    dmi=pd.read_excel(files[2],sheet_name='total_kgDM_per_head_GLEAM')
    feed={'FEED_RATIO':json.loads(ratio.to_json(orient='records')),'GLEAM2020':json.loads(dmi[['Species','M49_Country_Code','Y2020','Y2020_org']].to_json(orient='records'))}
    (r/'feed_extract.json').write_text(json.dumps(feed,ensure_ascii=True))
    hashes=[{'path':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in files]
    (o.root/'metadata/project_reference_hashes.json').write_text(json.dumps(hashes,indent=2))
    print('Captured project dictionary, two masks, original feed shares and DMI identities; no values corrected.')
if __name__=='__main__':main()
