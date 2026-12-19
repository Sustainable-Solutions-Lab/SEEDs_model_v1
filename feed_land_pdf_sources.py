"""Reproducible extraction of already downloaded IFEEDER and USDA tables.

Source units are preserved. As-fed feed and harvested forage are not silently
converted to animal intake DM. PDF dependencies are needed only for extraction.
"""
from pathlib import Path
import argparse
import re
import sys
import numpy as np
import pandas as pd
from feed_land_preparation import write_csv,write_json
from dmi_reference import file_hash

SHORT_TON_TO_T = 0.90718474
ACRE_TO_HA = 0.40468564224
ANIMALS = ['Broilers','Layers','Turkeys','Beef Cows and Bulls','Cattle on Feed',
           'Dairy Cows','Market Hogs','Sows','Total']


def parse_ifeeder_page(text, page, case):
    rows=[]
    for line in text.splitlines():
        match=re.fullmatch(r'(.+?)\s+((?:[\d,]+|-)\s+(?:[\d,]+|-)\s+(?:[\d,]+|-)\s+'
            r'(?:[\d,]+|-)\s+(?:[\d,]+|-)\s+(?:[\d,]+|-)\s+(?:[\d,]+|-)\s+'
            r'(?:[\d,]+|-)\s+(?:[\d,]+|-))\s*',line.strip())
        if not match:continue
        ingredient=match.group(1).strip()
        values=[0. if v=='-' else float(v.replace(',','')) for v in match.group(2).split()]
        for animal,value in zip(ANIMALS,values):
            rows.append(dict(M49_Country_Code="'840",year=2020,case=case,ingredient=ingredient,
                animal=animal,value_short_tons=value,as_fed_metric_tonnes=value*SHORT_TON_TO_T,
                source_id='S05_IFEEDER_2020_estimates',source_pdf_page=page,
                quantity_basis='as_fed_not_total_intake_DM',data_type='estimated_not_observed'))
    frame=pd.DataFrame(rows)
    if frame.empty or 'Total' not in set(frame.ingredient):
        raise ValueError(f'Missing IFEEDER total row on PDF page {page}')
    if frame.duplicated(['case','ingredient','animal']).any():raise ValueError('Duplicate PDF cells')
    return frame


def check_ifeeder(frame):
    checks=[]
    for case,group in frame.groupby('case'):
        table=group.pivot(index='ingredient',columns='animal',values='value_short_tons')
        for ingredient,row in table.iterrows():
            residual=row[ANIMALS[:-1]].sum()-row.Total
            # Each published integer can differ by at most half a short ton.
            tolerance=0.5*len(ANIMALS)
            checks.append(dict(case=case,axis='row',key=ingredient,residual_short_tons=residual,
                rounding_tolerance_short_tons=tolerance,passes=abs(residual)<=tolerance))
        for animal in ANIMALS:
            residual=table.loc[table.index!='Total',animal].sum()-table.loc['Total',animal]
            tolerance=0.5*len(table)
            checks.append(dict(case=case,axis='column',key=animal,residual_short_tons=residual,
                rounding_tolerance_short_tons=tolerance,passes=abs(residual)<=tolerance))
    return pd.DataFrame(checks)


def national_row(page, expected):
    words=page.get_text('words')
    labels=[w for w in words if w[4]=='United' and w[0]<100]
    if not labels:raise ValueError('USDA national row was not found')
    # A wrapped table title can also begin with United States; the data row is last.
    y=max(labels,key=lambda w:w[1])[1]
    cells=sorted([w for w in words if abs(w[1]-y)<1.5 and w[0]>120],key=lambda w:w[0])
    values=[float(w[4].replace(',','')) for w in cells if re.fullmatch(r'[\d,]+(?:\.\d+)?',w[4])]
    if len(values)!=expected:raise ValueError(f'USDA national row has {len(values)} cells, expected {expected}')
    return values


def extract(raw,output):
    from pypdf import PdfReader
    import fitz
    raw,output=Path(raw),Path(output)
    fp=raw/'S05_IFEEDER/Feed_Consumption_Report_2020_Data2019.pdf'
    feedpdf=PdfReader(fp)
    feeds=pd.concat([parse_ifeeder_page(feedpdf.pages[p-1].extract_text(),p,case)
        for p,case in [(198,'2020_no_COVID_baseline_estimate'),(199,'2020_with_COVID_estimate')]],ignore_index=True)
    checks=check_ifeeder(feeds)
    write_csv(feeds,output,'ifeeder_2020_as_fed_estimates.csv')
    write_csv(checks,output,'ifeeder_2020_rounding_checks.csv')
    up=raw/'S21_USDA_Crop_2020/USDA_2020_Crop_Production_Summary.pdf'
    usda=fitz.open(up)
    rows=[]
    for crop,p1,p2 in [('Corn silage',12,None),('Sorghum silage',19,None),
                        ('All hay',34,35),('Alfalfa and mixtures hay',36,37),('Other hay',38,39)]:
        a=national_row(usda[p1-1],9 if p2 is None else 6)
        production=a[8] if p2 is None else national_row(usda[p2-1],3)[2]
        area,yield_=a[2],a[5]
        # Published yield is rounded to 0.1 (silage) or 0.01 (hay) short ton/acre.
        tolerance=0.05 if p2 is None else 0.005
        rows.append(dict(M49_Country_Code="'840",year=2020,crop=crop,
            harvested_area_thousand_acres=area,yield_short_ton_per_acre=yield_,
            production_thousand_short_tons=production,harvested_area_ha=area*1000*ACRE_TO_HA,
            production_t=production*1000*SHORT_TON_TO_T,
            harvested_yield_t_ha=yield_*SHORT_TON_TO_T/ACRE_TO_HA,
            quantity_basis='source_harvest_moisture_not_intake_DM',
            dm_fraction=np.nan,consumed_yield_kg_DM_ha=np.nan,
            parent_aggregate='All hay' if 'hay' in crop and crop!='All hay' else '',
            additive_to_children=crop!='All hay',
            source_pdf_pages=f'{p1}' if p2 is None else f'{p1};{p2}',
            source_id='S21_USDA_2020_Crop_Production_Summary',
            source_yield_rounding_valid=abs(production/area-yield_)<=tolerance+0.001,
            readiness='source_quantity_extracted_moisture_losses_and_land_basis_pending'))
    forage=pd.DataFrame(rows)
    if not forage.source_yield_rounding_valid.all():raise ValueError('USDA extracted yield and area do not reproduce production')
    write_csv(forage,output,'usda_2020_forage_national.csv')
    report=dict(source_hashes={str(fp):file_hash(fp),str(up):file_hash(up)},
        ifeeder_rows=len(feeds),ifeeder_rounding_checks=len(checks),
        ifeeder_all_rounding_checks_pass=bool(checks.passes.all()),usda_rows=len(forage),
        source_unit_conversion={'short_ton_to_metric_tonne':SHORT_TON_TO_T,'acre_to_ha':ACRE_TO_HA},
        duck_search='Only pet-food ingredient list mentions Duck; no duck annual intake parameter in this report.',
        turkey_status='US 2020 as-fed estimates extracted; ingredient DM and full herd/product boundary still required.',
        use_as_completed_DMI=False)
    write_json(report,output,'pdf_extraction_validation.json')
    return report


def main():
    root=Path(__file__).resolve().parent
    local=root/'_codex_feed_land_completion_20261021/deps'
    if local.is_dir():sys.path.insert(0,str(local))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=root.parents[1]/'input/Land/Feed_pasture/raw_update_20261020')
    parser.add_argument('--output',type=Path,default=root/'_codex_feed_land_completion_20261021/prepared')
    args=parser.parse_args()
    print(extract(args.raw,args.output))
