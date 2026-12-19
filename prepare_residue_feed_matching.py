"""Build the portable recipe inputs for future domestic crop-residue substitution."""
from config_paths import get_data_path
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from config_paths import get_feed_reference_base, get_input_base

KEY = ['M49_Country_Code','livestock_commodity']
NAMES = ['positive_2020_recipe_eligibility_reference','zero_option_eligibility_evidence',
         'nutrient_coefficients','future_quality_and_zero_prohibition_requirements','market_feed_links']


def prepare(directory, output):
    feed = Path(get_feed_reference_base())
    receipt = json.loads((feed/'provenance/release_receipt.json').read_text())['input_proof']['bundle_hashes']
    source_hashes = {}
    tables = {}
    for name in NAMES:
        path = directory/(name+'.csv')
        with path.open('rb') as source:
            digest = hashlib.file_digest(source,'sha256').hexdigest()
        if digest != receipt['future_recipe/'+path.name]:
            raise ValueError(f'Input differs from the approved feed evidence: {path.name}')
        source_hashes[path.name] = digest
        tables[name] = pd.read_csv(path, low_memory=False)
    positive,zero,coefficients,requirements,market = [tables[name] for name in NAMES]
    active = pd.read_csv(feed/'feed_sources.csv')
    key = KEY+['source_kind','source_item']
    original = positive.groupby(key).dm_kg.sum().sort_index()
    actual = active[active.source_kind.ne('external_supplement')].set_index(key).annual_dm_kg.sort_index()
    targets = active[active.source_kind.eq('crop_residue') & active.source_item.str.startswith('residue_')]
    active_keys = pd.MultiIndex.from_frame(targets[KEY].drop_duplicates())
    mask = actual.index.droplevel([2,3]).isin(active_keys)
    pd.testing.assert_series_equal(original.reindex(actual[mask].index), actual[mask],check_names=False,rtol=1e-8,atol=1e-5)
    intake = pd.read_csv(feed/'intake.csv',usecols=KEY+['species','activity_type']).set_index(KEY)
    nutrients = {k:g.pivot(index='material',columns='nutrient',values='value_per_kg_DM')
                 for k,g in coefficients.groupby(['M49_Country_Code','species'])}
    grades = {k:g for k,g in requirements.groupby(['M49_Country_Code','group'])}
    old_options = positive[positive.source_kind.eq('commodity_feed')][KEY+['resource_pool','material']].rename(columns={'resource_pool':'pool'})
    new_options = zero[zero.source_kind.eq('commodity_feed')][KEY+['pool','material']]
    alternatives = pd.concat([old_options,new_options]).drop_duplicates().merge(
        market[['M49_Country_Code','pool','model_commodity','dm_fraction']],on=['M49_Country_Code','pool'],validate='many_to_one')
    choices = {k:g for k,g in alternatives.groupby(KEY)}
    accounts = []
    reasons = []
    for (r,animal), group in positive.groupby(KEY):
        if (r,animal) not in active_keys:
            continue
        species,activity = intake.loc[(r,animal),['species','activity_type']]
        measures = ['protein_monogastric','pig_ME'] if species=='Pigs' else ['protein','gross_energy','digestible_energy']
        bounds = grades[r,species]
        assert bounds.basis.isin(['per_kg_basal_DM','per_kg_DM']).all()
        names = list(dict.fromkeys(measures+bounds.nutrient.tolist()))
        values = nutrients[r,species].reindex(columns=names)
        basal = group[group.source_kind.ne('external_supplement') & group.dm_kg.gt(0)]
        masses = basal.groupby('material').dm_kg.sum()
        table = values.reindex(masses.index)
        if table.isna().any().any():
            raise ValueError(f'Missing baseline nutrition: {r}/{animal}')
        original_mean = (masses/masses.sum()).to_numpy()@table.to_numpy()
        straw = []
        for pool,sub in basal[basal.source_kind.eq('crop_residue')&basal.source_item.str.startswith('residue_')].groupby('source_item'):
            mix = sub.set_index('material').dm_kg
            grade = (mix/mix.sum()).to_numpy()@values.loc[mix.index].to_numpy()
            straw.append([pool,float(mix.sum()),grade.tolist()])
        crops = []
        if (r,animal) in choices:
            for o in choices[r,animal].itertuples():
                if o.material in values.index and values.loc[o.material].notna().all():
                    crops.append([o.model_commodity,float(o.dm_fraction),values.loc[o.material].tolist()])
                else:
                    reasons.append([r,animal,o.model_commodity,'incomplete_material_nutrients'])
        if not crops:
            reasons.append([r,animal,'','no_eligible_market_crop_with_complete_nutrients'])
        accounts.append(dict(country=r,animal=animal,species=species,activity=activity,
            dm_kg=float(masses.sum()),nutrients=names,mean=original_mean.tolist(),straw=straw,crops=crops,
            bounds=[[g.nutrient,float(g.lower),float(g.upper)] for g in bounds.itertuples()]))
    data=dict(schema=1,reference_year=2020,source_hashes=source_hashes,
        feed_sources_sha256=hashlib.sha256((feed/'feed_sources.csv').read_bytes()).hexdigest(),
        accounts=accounts,exclusions=reasons)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    output.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(len(accounts),'herds,',len(set(r['country'] for r in accounts)),'countries,',len(reasons),'exclusions')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe_directory',type=Path)
    parser.add_argument('--output',type=Path,default=Path(get_data_path('residue_feed_matching_v1_json_gz')))
    args=parser.parse_args()
    prepare(args.recipe_directory,args.output)
