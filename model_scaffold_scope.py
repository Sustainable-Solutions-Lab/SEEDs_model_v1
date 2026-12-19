"""Withdraw reviewed source-less model scaffolds without inventing zero stock.

This is separate from a zero-herd or an imputed-source-vintage decision. The
old model quantity remains in the audit; production becomes unknown. Every
use rechecks pinned source content, including historical observations, so an
absent newer leaf or an editable policy string cannot erase a real old leaf.
"""
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from provenance_paths import resolve_project_source, source_sha256
import hashlib
import json
import re
import zipfile

import numpy as np
import pandas as pd
from pasture_luc_accounts import normalize_m49

POLICY='withdraw_unverified_model_scaffold'
STATUS='unknown_model_scaffold_excluded_from_resident_production_scope'
RESIDENT_STATUS='unknown_model_scaffold_with_resident_herd'
RESIDENT_STOCK_STATUS='independently_positive_resident_herd_feed_preserved'
UNKNOWN_STOCK_STATUS='unknown_or_independently_zero_not_inferred'
ENTRY_POLICY='exclude_resident_production_until_independently_observed'
REASON='processed_base_year_only_without_independent_source_observation'
KEY=['M49_Country_Code','commodity','year']
FIELDS=['product_scope_scaffold_proof_path','product_scope_scaffold_proof_sha256',
        'product_scope_scaffold_processed_row','product_scope_scaffold_processed_sha256',
        'product_scope_scaffold_stock_status']
RESIDENT_FIELDS=[f'product_scope_resident_{field}{year}' for year in (2015,2020)
                 for field in ('stock','source_year','stock_method','source_id','source_locator')]
FIELDS += RESIDENT_FIELDS
ITEMS={'Ducks':{'Meat of ducks, fresh or chilled'},
       'Swine':{'Meat of pig with the bone, fresh or chilled','Meat of pig, fresh or chilled'}}
ROLES={'processed_base_year','historical_qcl','current_qcl','supplementary_scl','generator_code'}


def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def _text(x):return '' if pd.isna(x) else str(x).strip()


def _equal(x,y):
    try:return bool(np.isfinite(float(x)) and np.isfinite(float(y)) and np.isclose(float(x),float(y),rtol=1e-12,atol=1e-9))
    except (TypeError,ValueError):return False


class _SimpleTables(HTMLParser):
    """Read the original GLW source table without an optional HTML dependency."""
    def __init__(self):
        super().__init__();self.tables=[];self.table=None;self.row=None;self.cell=None
    def handle_starttag(self,tag,attrs):
        if tag=='table':
            if self.table is not None:raise ValueError('Nested stock evidence tables are unsupported')
            self.table=[]
        elif self.table is not None and tag=='tr':self.row=[]
        elif self.row is not None and tag in ('th','td'):
            if any(k in ('rowspan','colspan') and v!='1' for k,v in attrs):
                raise ValueError('Spanning stock evidence cells require explicit source review')
            self.cell=[]
    def handle_data(self,text):
        if self.cell is not None:self.cell.append(text)
    def handle_endtag(self,tag):
        if tag in ('th','td') and self.cell is not None:
            self.row.append(' '.join(''.join(self.cell).split()));self.cell=None
        elif tag=='tr' and self.row is not None:
            self.table.append(self.row);self.row=None
        elif tag=='table' and self.table is not None:
            self.tables.append(self.table);self.table=None


@lru_cache(maxsize=8)
def _glw_duck_census(path,digest):
    raw=Path(path).read_text(encoding='utf-8-sig')
    if not re.search(r'<h2[^>]*>\s*Ducks 2015\s*</h2>',raw):
        raise ValueError('Resident herd proof is not the GLW duck inventory source')
    parser=_SimpleTables();parser.feed(raw)
    tables=[x for x in parser.tables if x and x[0]==['','Country','ASR','Year','Census','FAOSTAT','Source']]
    if len(tables)!=1:raise ValueError('Resident herd census table is missing or ambiguous')
    if any(len(row)!=7 for row in tables[0]):raise ValueError('Malformed resident herd source table')
    if _sha(path)!=digest:raise ValueError('Resident herd source changed while parsing')
    return pd.DataFrame(tables[0][1:],columns=['ISO3','Country','ASR','Year','Census','FAOSTAT','Source'])


@lru_cache(maxsize=8)
def _armenia_duck_census(path,digest):
    """Validate the original national Table6.4, including legal holdings.

    xlrd is an explicit runtime dependency when this original .xls source is
    selected. A missing reader blocks validation; a derived CSV never silently
    substitutes for the original workbook.
    """
    frame=pd.read_excel(path,sheet_name='Sheet1',header=None,engine='xlrd')
    if (frame.shape!=(140,13) or _text(frame.iat[0,9])!='RA Agricultural Census 2014'
        or not _text(frame.iat[1,0]).startswith('Table 6.4  Number of cattle and/or poultry')
        or 'as per 10.10.2014' not in _text(frame.iat[2,0])
        or _text(frame.iat[4,1])!='Republic of Armenia, total'
        or _text(frame.iat[3,10])!='(head, number)'
        or _text(frame.iat[7,0])!='Holdings without legal status'
        or _text(frame.iat[76,0])!='Holdings with legal status'
        or any(_text(frame.iat[r,0])!='ducks' for r in (67,131))):
        raise ValueError('Armenia stock proof lacks exact national census table identity')
    # The official table represents no ducks in legal holdings by dashes.
    # Any replacement observation must be separately reviewed, not omitted.
    if not frame.iloc[131,1:13].map(_text).eq('-').all():
        raise ValueError('Armenia legal-holding duck population requires a fresh source review')
    values=pd.to_numeric(frame.iloc[67,1:13],errors='coerce').to_numpy(dtype=float)
    if (not np.isfinite(values).all() or (values<0).any() or values[0]<=0
        or not np.allclose(values,np.round(values),rtol=0,atol=1e-7)
        or not np.isclose(values[0],values[1:].sum(),rtol=0,atol=1e-7)):
        raise ValueError('Armenia duck national total does not close to its regions')
    if _sha(path)!=digest:raise ValueError('Resident herd source changed while parsing')
    return float(round(values[0])),2014.,'National Statistical Service of the Republic of Armenia'


def _resident_stock_proof(review):
    """A source-less product does not negate an independently observed herd.

    This narrowly supported route re-reads the underlying duck census table;
    it never treats a GLW raster sum or its 2015 model year as a census year.
    Dated transfer is explicit for both model reference years.
    """
    specs=review.get('resident_stock_evidence')
    if specs is None:return {}
    identities={"'004":('AFG','Afghanistan'),"'051":('ARM','Armenia')}
    country=normalize_m49(review['M49_Country_Code'])
    if review['commodity']!='Ducks' or country not in identities or set(specs)!={'2015','2020'}:
        raise ValueError('Unsupported or incomplete individually reviewed resident herd evidence')
    result={}
    for year in (2015,2020):
        s=specs[str(year)]
        path=resolve_project_source(s['source_path'])
        digest=_sha(path)
        recorded_source = str(path.resolve()) if path == Path(s['source_path']) else s['source_path']
        if digest!=s.get('source_sha256'):
            raise ValueError('Independent resident stock source hash or kind changed')
        if s.get('source_kind')=='glw4_duck_census_html':
            frame=_glw_duck_census(str(path.resolve()),digest)
            iso,name=identities[country];rows=frame[frame.ISO3.eq(iso)&frame.Country.eq(name)]
            if len(rows)!=1:raise ValueError('Independent resident stock country is missing or ambiguous')
            r=rows.iloc[0];heads=float(r.Census.replace(',',''));source_year=float(r.Year);authority=r.Source
        elif s.get('source_kind')=='armenia_2014_duck_census_xls' and country=="'051":
            heads,source_year,authority=_armenia_duck_census(str(path.resolve()),digest)
        else:raise ValueError('Unsupported independent resident stock source kind')
        method=s.get('method')
        if (not _equal(heads,s.get('heads')) or not heads>0
            or not _equal(source_year,s.get('source_year')) or not 1900<=source_year<=year
            or (source_year<year and method!='dated_physical_population_carry_forward')
            or (source_year==year and method!='national_physical_population')
            or not _text(s.get('source_id')) or not _text(s.get('source_locator'))
            or _text(s.get('source_authority'))!=authority):
            raise ValueError('Independent resident stock differs from dated census evidence')
        result.update({f'product_scope_resident_stock{year}':heads,
            f'product_scope_resident_source_year{year}':source_year,
            f'product_scope_resident_stock_method{year}':method,
            f'product_scope_resident_source_id{year}':s['source_id'],
            f'product_scope_resident_source_locator{year}':s['source_locator']+';source_path='+recorded_source+';sha256='+digest})
    return result


@lru_cache(maxsize=16)
def _country_rows(path,digest,countries):
    """Cache parsed rows by actual content hash, never solely by file stat."""
    p=Path(path)
    archive=zipfile.ZipFile(p) if p.suffix.lower()=='.zip' else None
    if archive:
        names=[n for n in archive.namelist() if n.endswith('.csv') and '(Normalized)' in n]
        if len(names)!=1:raise ValueError('Scaffold source ZIP needs one normalized data member')
        stream=archive.open(names[0])
    else:stream=p.open('rb')
    found=[]
    try:
        for chunk in pd.read_csv(stream,encoding='utf-8-sig',chunksize=100000,low_memory=False):
            country_col=next((x for x in ['M49_Country_Code','Area Code (M49)'] if x in chunk),None)
            if country_col is None:raise ValueError('Scaffold source has no country identity')
            codes=chunk[country_col].map(normalize_m49)
            chosen=chunk.loc[codes.isin(countries)].copy()
            chosen['M49_Country_Code']=codes.loc[chosen.index]
            chosen['_file_row']=chosen.index+2
            found.append(chosen)
    finally:
        stream.close()
        if archive:archive.close()
    if _sha(p)!=digest:raise ValueError('Scaffold source changed while parsing')
    return pd.concat(found,ignore_index=True) if found else pd.DataFrame()


def audit_scaffold_proof(proof_path,proof_sha256):
    """Recompute each review's source-only scaffold proof from pinned files."""
    path=resolve_project_source(proof_path)
    recorded_path = str(path.resolve()) if path == Path(proof_path) else str(proof_path)
    if not re.fullmatch(r'[0-9a-f]{64}',str(proof_sha256)) or _sha(path)!=proof_sha256:
        raise ValueError('Scaffold review proof hash changed or is missing')
    proof=json.loads(path.read_text())
    reviews=proof.get('reviews',[]);sources=proof.get('sources',[])
    if proof.get('version')!='source_only_scaffold_review_v1' or not reviews or not ROLES<=set(s.get('role') for s in sources):
        raise ValueError('Scaffold proof lacks original/current/supplementary source coverage')
    countries=tuple(sorted({normalize_m49(r['M49_Country_Code']) for r in reviews}))
    frames=[];processed=[]
    for src in sources:
        p=resolve_project_source(src['path'])
        expected = src.get('sha256')
        is_generator = src['role'] == 'generator_code'
        digest = source_sha256(p, frozen_sha256=expected) if is_generator else _sha(p)
        if digest != expected:
            raise ValueError('Pinned scaffold evidence changed: '+str(p))
        if is_generator:
            continue
        frame=_country_rows(str(p.resolve()),digest,countries)
        frames.append((src,frame))
        if src['role']=='processed_base_year':processed.append((src,frame))
    if len(processed)!=1:raise ValueError('Scaffold review needs one exact processed input')
    evidence={}
    for review in reviews:
        c=normalize_m49(review['M49_Country_Code']);commodity=review['commodity'];year=review['year']
        key=(c,commodity,int(year))
        if key in evidence or not _equal(year,2020) or commodity not in ITEMS:
            raise ValueError('Duplicate or unsupported individually reviewed scaffold key')
        if (review.get('action')!=POLICY or review.get('reason')!=REASON
            or review.get('expected_previous_method')!='unchanged'
            or review.get('expected_previous_flag')!='unrecorded'
            or _text(review.get('expected_previous_source'))
            or not _text(review.get('review_id')) or not _text(review.get('source_id'))):
            raise ValueError('Scaffold review cannot withdraw a source-labelled estimate')
        aliases=ITEMS[commodity]
        src,df=processed[0]
        rows=df[df.M49_Country_Code.eq(c)&df.Item.str.strip().isin(aliases)&df.Element.eq('Production')]
        if len(rows)!=1:raise ValueError('Processed scaffold identity is missing or ambiguous')
        row=rows.iloc[0]
        years=[x for x in rows if re.fullmatch(r'Y\d{4}',x)]
        flags=[x for x in rows if x=='Flag' or re.fullmatch(r'Y\d{4}F',x)]
        if (not _equal(row['_file_row'],review.get('processed_source_row'))
            or row.get('Unit')!='t' or not pd.isna(row.get('Element Code'))
            or not _equal(row.get('Y2020'),review.get('expected_previous_production_t'))
            or not float(row.get('Y2020',0))>0
            or row[[x for x in years if x!='Y2020']].notna().any()
            or any(_text(row[x]) for x in flags)):
            raise ValueError('Processed row is not the pinned source-less base-year scaffold')
        checked=[]
        for source,frame in frames:
            role=source['role']
            if role=='processed_base_year':continue
            country=frame[frame.M49_Country_Code.eq(c)]
            if country.empty or not country.Element.eq('Production').any():
                raise ValueError('A pinned source does not cover this country production universe')
            leaf=country[country.Item.str.strip().isin(aliases)&country.Element.eq('Production')]
            if 'Value' in leaf:
                numeric=pd.to_numeric(leaf.Value,errors='coerce')
            else:
                yearcols=[x for x in leaf if re.fullmatch(r'Y\d{4}',x)]
                numeric=leaf[yearcols].apply(pd.to_numeric,errors='coerce').stack()
            # Any older actual/estimated/imputed source value is a different
            # scientific case, even if the current year is absent.
            if numeric.notna().any():raise ValueError('Independent source leaf exists; reconcile it instead of withdrawing scaffold')
            checked.append(dict(role=role,path=source['path'],sha256=source['sha256'],leaf_rows=len(leaf)))
        resident_meta=_resident_stock_proof(review)
        evidence[key]={**review,'M49_Country_Code':c,'processed_sha256':src['sha256'],
            'resident_stock_metadata':resident_meta,
            'source_checks':checked,'proof_path':recorded_path,'proof_sha256':proof_sha256}
    return evidence


def withdraw_unverified_model_scaffolds(production,inventory,reviews,*,proof_path,proof_sha256):
    """Return production copy and audit; stock and demand inputs stay untouched."""
    from product_source_scope import source_flag
    p=production.copy();inv=inventory.copy();reviews=reviews.copy()
    for f in [p,inv,reviews]:f['M49_Country_Code']=f.M49_Country_Code.map(normalize_m49)
    if p.duplicated(KEY).any() or reviews.duplicated(KEY).any() or inv.duplicated(['M49_Country_Code','livestock_commodity']).any():
        raise ValueError('Duplicate scaffold production/review/inventory key')
    evidence=audit_scaffold_proof(proof_path,proof_sha256)
    expected=set(reviews[KEY].itertuples(index=False,name=None))
    if expected!=set(evidence):raise ValueError('Scaffold review CSV and source proof keys differ')
    out=p.set_index(KEY);stocks=inv.set_index(['M49_Country_Code','livestock_commodity']);audit=[]
    for key,proof in evidence.items():
        c,commodity,year=key
        if key not in out.index or key[:2] not in stocks.index:raise ValueError('Scaffold review cannot create production or inventory rows')
        row=out.loc[key];stock=stocks.loc[key[:2]]
        supplied=reviews.set_index(KEY).loc[key]
        for field in ['action','reason','review_id','source_id','expected_previous_method','expected_previous_flag']:
            if _text(supplied.get(field))!=_text(proof.get(field)):raise ValueError('Scaffold CSV differs from pinned review')
        if not _equal(supplied.get('expected_previous_production_t'),proof['expected_previous_production_t']):
            raise ValueError('Scaffold CSV changed pinned old quantity')
        if (not _equal(row.production_t,proof['expected_previous_production_t'])
            or _text(row.get('production_reconciliation_method'))!='unchanged'
            or source_flag(row)!='unrecorded' or _text(row.get('production_reconciliation_source'))
            or _text(row.get('product_scope_policy'))):
            raise ValueError('Pinned source-less previous scaffold changed or already has a source/scope')
        resident=proof['resident_stock_metadata']
        if resident:
            for y in (2015,2020):
                heads=resident[f'product_scope_resident_stock{y}']
                method=resident[f'product_scope_resident_stock_method{y}']
                source_year=resident[f'product_scope_resident_source_year{y}']
                provenance=_text(stock.get(f'stock_source{y}'))
                if (not all(_equal(stock.get(k),heads) for k in (f'stock{y}',f'parent_stock{y}'))
                    or any(_text(stock.get(k))!=method for k in (f'stock_method{y}',f'parent_stock_method{y}'))
                    or not _equal(stock.get(f'stock_share_source_year{y}'),source_year)
                    or resident[f'product_scope_resident_source_id{y}'] not in provenance
                    or f'source_year={int(source_year)}' not in provenance):
                    raise ValueError('Resident herd inventory must retain the independently pinned physical stock and provenance')
        else:
            for name in ['stock2015','stock2020','parent_stock2015','parent_stock2020']:
                value=stock.get(name,np.nan)
                if not pd.isna(value) and (not np.isfinite(value) or value!=0):
                    raise ValueError('Positive or invalid physical stock prevents source-only scaffold exclusion')
        if any(_text(stock.get(x)) for x in ['nonresident_policy','resident_parent_policy']):
            raise ValueError('Sourced nonresident or resident secondary production must be preserved')
        meta=dict(product_scope_policy=POLICY,product_scope_status=RESIDENT_STATUS if resident else STATUS,
            product_scope_review_id=proof['review_id'],product_scope_source_id=proof['source_id'],
            product_scope_source_locator=proof['proof_path']+';sha256='+proof_sha256,
            product_scope_reason=REASON,product_scope_reference_year=2020,
            product_scope_previous_production_t=float(row.production_t),
            product_scope_previous_method='unchanged',product_scope_previous_flag='unrecorded',
            product_scope_previous_source='',product_scope_new_leaf_status='absent_in_pinned_historical_and_current_sources',
            product_scope_withdrawn_estimate_t=float(row.production_t),product_scope_production_is_unknown=True,
            product_scope_entry_policy=ENTRY_POLICY,
            product_scope_scaffold_proof_path=proof['proof_path'],product_scope_scaffold_proof_sha256=proof_sha256,
            product_scope_scaffold_processed_row=proof['processed_source_row'],
            product_scope_scaffold_processed_sha256=proof['processed_sha256'],
            product_scope_scaffold_stock_status=RESIDENT_STOCK_STATUS if resident else UNKNOWN_STOCK_STATUS)
        meta.update({name:resident.get(name,np.nan) for name in RESIDENT_FIELDS})
        for name,value in meta.items():
            if name not in out:out[name]=pd.Series(index=out.index,dtype=object)
            elif out[name].dtype!=object:out[name]=out[name].astype(object)
            out.at[key,name]=value
        out.at[key,'production_t']=np.nan
        out.at[key,'production_reconciliation_method']=POLICY
        out.at[key,'production_reconciliation_gate']='requires_main_model_production_input_sync'
        audit.append(dict(zip(KEY,key))|meta|dict(action=POLICY,applied=True,
            model_original_production_t=row.get('model_original_production_t',np.nan),
            corrected_production_t=np.nan,physical_production_delta_t=np.nan,
            stock2020_preserved=stock.get('stock2020',np.nan),
            resident_feed_must_be_preserved=bool(resident)))
    return out.reset_index(),pd.DataFrame(audit)


def validated_model_scaffold_keys(production):
    """Validate a propagated production decision against its original proof."""
    if 'product_scope_policy' not in production:return {}
    rows=production[production.product_scope_policy.eq(POLICY)&production.year.eq(2020)]
    if rows.empty:return {}
    required=set(KEY+[x for x in FIELDS if x not in RESIDENT_FIELDS]+['production_t','production_reconciliation_method','product_scope_status',
        'product_scope_reference_year','product_scope_previous_method','product_scope_previous_flag',
        'product_scope_previous_production_t','product_scope_withdrawn_estimate_t',
        'product_scope_production_is_unknown','product_scope_entry_policy','product_scope_reason',
        'product_scope_review_id','product_scope_source_id','product_scope_source_locator'])
    if not required<=set(rows) or rows.duplicated(KEY).any():raise ValueError('Incomplete or duplicate scaffold exclusion metadata')
    proofs={};result={}
    for r in rows.to_dict('records'):
        pair=(r['product_scope_scaffold_proof_path'],r['product_scope_scaffold_proof_sha256'])
        if pair not in proofs:proofs[pair]=audit_scaffold_proof(*pair)
        key=(normalize_m49(r['M49_Country_Code']),r['commodity'],2020)
        p=proofs[pair].get(key)
        resident=p.get('resident_stock_metadata',{}) if p else {}
        if (p is None or not pd.isna(r['production_t']) or r['production_reconciliation_method']!=POLICY
            or r['product_scope_status']!=(RESIDENT_STATUS if resident else STATUS) or r['product_scope_reference_year']!=2020
            or r['product_scope_previous_method']!='unchanged' or r['product_scope_previous_flag']!='unrecorded'
            or not _equal(r['product_scope_previous_production_t'],p['expected_previous_production_t'])
            or not _equal(r['product_scope_withdrawn_estimate_t'],p['expected_previous_production_t'])
            or not _equal(r['product_scope_scaffold_processed_row'],p['processed_source_row'])
            or r['product_scope_scaffold_processed_sha256']!=p['processed_sha256']
            or r['product_scope_scaffold_stock_status']!=(RESIDENT_STOCK_STATUS if resident else UNKNOWN_STOCK_STATUS)
            or r['product_scope_reason']!=REASON or r['product_scope_entry_policy']!=ENTRY_POLICY
            or str(r['product_scope_production_is_unknown']).lower()!='true'
            or r['product_scope_review_id']!=p['review_id'] or r['product_scope_source_id']!=p['source_id']
            or r['product_scope_source_locator']!=p['proof_path']+';sha256='+pair[1]):
            raise ValueError('Scaffold exclusion differs from validated source-only proof')
        for field in RESIDENT_FIELDS:
            if resident:
                expected=resident[field]
                if (isinstance(expected,(float,int)) and not _equal(r.get(field),expected)) or (
                    not isinstance(expected,(float,int)) and _text(r.get(field))!=expected):
                    raise ValueError('Propagated resident herd proof differs from the independent census')
            elif pd.notna(r.get(field,np.nan)):
                raise ValueError('Unknown-stock scaffold cannot manufacture resident stock proof')
        if any(pd.notna(r.get(name,np.nan)) for name in ['product_scope_zero_stock_head','product_scope_zero_parent_stock_head']):
            raise ValueError('Source-only scaffold exclusion must not manufacture zero-stock proof')
        result[key[:2]]={k:v for k,v in r.items() if k.startswith('product_scope_')}
    return result
