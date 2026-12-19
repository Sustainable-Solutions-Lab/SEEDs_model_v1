"""Normalize downloaded national tables without re-labelling their reference years."""
from pathlib import Path
import argparse,json,re
import numpy as np
import pandas as pd

def normalized(x):return re.sub(r'[^a-z0-9]','',str(x).lower())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);a=ap.parse_args();r=a.root
    region=pd.DataFrame(json.loads((r/'raw/project_reference/country_masks_and_dictionary.json').read_text())['region'])
    region=region[region.Region_label_new.ne('no')];mapping={}
    for _,row in region.iterrows():
        for col in ['Region_label_new','Region_PALE','NAME','Region']:
            name=normalized(row[col]);code=str(row.M49_Country_Code).lstrip("'").zfill(3)
            if name and name!='nan':mapping[name]=code
    # Only explicit geographical synonyms; no fuzzy matching or sovereign aggregation.
    aliases={'unitedstatesofamerica':'840','unitedkingdom':'826','russia':'643','southkorea':'410','northkorea':'408','demrepcongo':'180','ivorycoast':'384','dominicanrep':'214','bosniaandherz':'070','centralafricanrep':'140','eqguinea':'226','solomonis':'090','falklandis':'238','eswatini':'748'}
    mapping.update(aliases)
    all_missing=[]
    for f in sorted((r/'raw/zenodo_6366896/extracted').glob('Sheet*.csv')):
        d=pd.read_csv(f,sep=';',decimal=',');name='ADMIN' if 'ADMIN' in d else 'Admin'
        d['M49_Country_Code']=d[name].map(lambda x:mapping.get(normalized(x)))
        d['geography_status']=np.where(d.M49_Country_Code.isna(),'unmatched_retained','explicit_name_match')
        d['source_id']='R03';d['source_file']=f.name
        if f.name.startswith('Sheet2'):
            d['grassland_area_ha']=d.total_grassland_area_km2*100
            d['annual_AGB_kg_DM_ha']=d.total_agb_in_kg/d.grassland_area_ha.where(d.grassland_area_ha>0)
            d['reference_period']='2008-2012 median carrying-capacity basis'
            out=d;outfile='Piipponen_country_reference.csv'
        else:
            prefix='cc_med_' if f.name.startswith('Sheet1') else 'grassarea'
            ys=[c for c in d if c.startswith(prefix)]
            out=d.melt(id_vars=[name,'M49_Country_Code','geography_status','source_id','source_file'],value_vars=ys,var_name='source_year',value_name='value')
            out['year']=out.source_year.str.extract(r'(\d{4})').astype(int)
            out['variable']='carrying_capacity_AU' if f.name.startswith('Sheet1') else 'grassland_area_ha'
            if prefix=='grassarea':out['value']*=100
            outfile='Piipponen_carrying_capacity_2001_2015.csv' if prefix=='cc_med_' else 'Piipponen_grassland_area_2001_2015.csv'
        out.to_csv(r/'processed'/outfile,index=False,encoding='utf-8-sig')
        all_missing.extend(d.loc[d.M49_Country_Code.isna(),name].tolist())
    pd.DataFrame({'source_country_name':sorted(set(all_missing)),'status':'requires_explicit_geographic_crosswalk'}).to_csv(r/'processed/Piipponen_unmatched_geographies.csv',index=False,encoding='utf-8-sig')
    print('Piipponen tables converted; country names requiring mapping:',len(set(all_missing)))
if __name__=='__main__':main()
