"""Add disjoint SUA feed leaves with source-verified quality and eligibility.

The observed Feed use is an upper bound after all competing uses, including
processing. Parent crop production is not added as another feed resource.
Unassayed/stage-restricted materials remain in the audit but cannot be fed to
an entire species. Unknown ME is never replaced with zero or another material.
"""
from pathlib import Path
from html.parser import HTMLParser
import hashlib
import numpy as np
import pandas as pd

USES=['Seed','Loss','Processed','Other uses (non-food)','Food supply quantity (tonnes)','Tourist consumption','Residuals']


class _Tables(HTMLParser):
    def __init__(self):
        super().__init__();self.tables=[];self.depth=0;self.rows=[];self.row=[];self.cell=None;self.heading='';self.h=None;self.table_heading=''
    def handle_starttag(self,tag,attrs):
        if tag in ['h1','h2','h3']:self.h=[]
        if tag=='table':
            self.depth+=1
            if self.depth==1:self.rows=[];self.table_heading=self.heading
        elif tag=='tr' and self.depth==1:self.row=[]
        elif tag in ['td','th'] and self.depth==1:self.cell=[]
    def handle_data(self,data):
        if self.h is not None:self.h.append(data)
        if self.cell is not None:self.cell.append(data)
    def handle_endtag(self,tag):
        if tag in ['h1','h2','h3'] and self.h is not None:self.heading=' '.join(''.join(self.h).split());self.h=None
        if tag in ['td','th'] and self.cell is not None:self.row.append(' '.join(''.join(self.cell).split()));self.cell=None
        if tag=='tr' and self.depth==1 and self.row:self.rows.append(self.row)
        if tag=='table':
            if self.depth==1:self.tables.append((self.table_heading,self.rows))
            self.depth-=1


def _true(value):
    if str(value).strip().lower() not in {'true','false'}:raise ValueError('Explicit Boolean resource evidence required')
    return str(value).strip().lower()=='true'


def _pinned(path,digest):
    p=Path(str(path))
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=str(digest):
        raise ValueError('Extra feed leaf source hash mismatch: '+str(p))
    return p


def _nutrient_evidence(row):
    path=_pinned(row.source_path,row.source_sha256);parser=_Tables();parser.feed(path.read_text())
    index=int(row.feedipedia_table_index)
    if index<0 or index>=len(parser.tables) or parser.tables[index][0]!=row.material_title:
        raise ValueError('Extra feed nutrient material identity or source table changed')
    cells={x[0]:x for x in parser.tables[index][1] if len(x)>=3}
    names={'dry_matter':'Dry matter','gross_energy':'Gross energy','energy_digestibility':'Energy digestibility, ruminants',
        'protein':'Crude protein','NDF':'NDF','fat':'Ether extract','CF':'Crude fibre','pig_ME':'MEn growing pig','chicken_ME':'AMEn broiler'}
    fractions={'dry_matter','energy_digestibility','protein','NDF','fat','CF'}
    for key,name in names.items():
        cell=cells.get(name,cells.get('Neutral detergent fibre') if key=='NDF' else None)
        expected=np.nan
        if cell is not None:
            expected=pd.to_numeric(cell[2],errors='coerce')
            unit='% as fed' if key=='dry_matter' else '%' if key=='energy_digestibility' else '% DM' if key in fractions else 'MJ/kg DM'
            if cell[1]!=unit:raise ValueError('Extra feed nutrient source unit mismatch')
            if key in fractions:expected/=100.
        actual=float(getattr(row,key,np.nan))
        if not ((np.isnan(expected) and np.isnan(actual)) or np.isclose(actual,expected,rtol=1e-12,atol=1e-12)):
            raise ValueError('Extra feed nutrient differs from pinned source: '+key)
    if not np.isclose(row.digestible_energy,row.gross_energy*row.energy_digestibility,rtol=1e-12) or not np.isclose(row.protein_monogastric,row.protein,rtol=1e-12):
        raise ValueError('Extra feed derived nutrient identity failed')


def read_extra_leaf_catalog(resources_path,nutrients_path):
    resources=pd.read_csv(resources_path);nutrients=pd.read_csv(nutrients_path)
    required=['M49_Country_Code','pool','source_item_code','reference_year','capacity_dm_kg','dm_fraction',
        'eligible','eligible_species','maximum_diet_DM_fraction','nutrient_material','source_kind','source_id',
        'source_path','source_sha256','nutrient_source_path','nutrient_source_sha256']
    if not set(required)<=set(resources):raise ValueError('Incomplete extra physical feed leaf schema')
    if resources.duplicated(['M49_Country_Code','source_item_code']).any() or resources.duplicated(['M49_Country_Code','pool']).any():
        raise ValueError('Duplicate physical extra leaf or mutually exclusive nutrient grades')
    if nutrients.item.duplicated().any():raise ValueError('Duplicate extra nutrient material identity')
    sources={};nutrient_index=nutrients.set_index('item',drop=False)
    for row in resources.itertuples(index=False):
        if int(row.reference_year)!=2020 or row.pool!='sua_leaf_'+str(int(row.source_item_code)):
            raise ValueError('Extra feed leaf needs explicit same-year unique physical identity')
        if not np.isfinite([row.capacity_dm_kg,row.dm_fraction,row.maximum_diet_DM_fraction]).all() or row.capacity_dm_kg<0 or not 0<row.dm_fraction<=1 or not 0<=row.maximum_diet_DM_fraction<=1:
            raise ValueError('Invalid extra leaf physical quantity or inclusion limit')
        source=_pinned(row.source_path,row.source_sha256)
        if source not in sources:sources[source]=pd.read_csv(source,low_memory=False)
        raw=sources[source];raw=raw[raw.M49_Country_Code.eq(row.M49_Country_Code)&raw['Item Code'].eq(row.source_item_code)]
        if len(raw)!=1:raise ValueError('Missing or ambiguous exact source SUA leaf')
        raw=raw.iloc[0]
        if int(raw.reference_year)!=2020 or not all(_true(raw[x]) for x in ['feed_observed','capacity_valid','balance_valid','supply_element_observed']):
            raise ValueError('Extra feed leaf lacks independent complete observed same-year balance')
        quantity=pd.to_numeric(raw[['Production','Import quantity','Export quantity','Stock Variation','Feed']+USES],errors='coerce')
        if not np.isfinite(quantity).all() or (quantity.drop('Stock Variation')<0).any():raise ValueError('Missing/negative extra source quantities')
        supply=quantity.Production+quantity['Import quantity']-quantity['Export quantity']-quantity['Stock Variation']
        competing=float(quantity[USES].sum());available=supply-competing;residual=available-quantity.Feed
        tolerance=float(raw.balance_rounding_tolerance_t)
        if not np.isfinite(tolerance) or tolerance<0 or abs(residual)>tolerance:
            raise ValueError('Extra source does not close after all competing uses')
        checks={'feed_asfed_t':quantity.Feed,'available_for_feed_t':available,'supply_asfed_t':supply,
            'processed_asfed_t':quantity.Processed,'recorded_competing_uses_t':competing,'balance_residual_t':residual}
        for key,expected in checks.items():
            if not np.isclose(float(getattr(row,key)),expected,rtol=1e-12,atol=1e-6):raise ValueError('Extra leaf balance metadata differs from source: '+key)
        expected=max(0.,min(float(quantity.Feed),available))*1000*row.dm_fraction
        if not np.isclose(row.capacity_dm_kg,expected,rtol=1e-12,atol=1e-4):raise ValueError('Extra leaf capacity exceeds or differs from source Feed after competing uses')
        if row.nutrient_material not in nutrient_index.index:raise ValueError('Missing extra material nutrient source')
        n=nutrient_index.loc[row.nutrient_material]
        if n.source_path!=row.nutrient_source_path or n.source_sha256!=row.nutrient_source_sha256:
            raise ValueError('Extra material quality source does not match physical leaf')
        _nutrient_evidence(n)
        if not np.isclose(row.dm_fraction,n.dry_matter,rtol=1e-12):raise ValueError('Extra feed DM conversion differs from exact material source')
        eligible=_true(row.eligible)
        if eligible and 'stage_assignment_pending' in str(row.eligibility_policy):
            raise ValueError('Stage-restricted material cannot be authorized for a whole species')
        if eligible and (pd.isna(row.eligible_species) or not str(row.eligible_species).strip() or row.maximum_diet_DM_fraction<=0):
            raise ValueError('Eligible extra material needs explicit species and positive inclusion limit')
        if not eligible and row.maximum_diet_DM_fraction!=0:raise ValueError('Unapproved extra material cannot have a positive inclusion allowance')
    resources['eligible']=resources.eligible.map(_true)
    return resources,nutrients


def add_extra_country_leaves(capacities,leaves,*,occupied_codes):
    cap=capacities.copy();identities={};policies={};audit=[]
    for row in leaves.itertuples(index=False):
        code=int(row.source_item_code)
        if code in set(occupied_codes) or row.pool in set(cap.pool) or ('downstream_'+str(code)) in set(cap.pool):
            raise ValueError('Extra feed source leaf is already represented')
        cap=pd.concat([cap,pd.DataFrame([dict(pool=row.pool,capacity_dm_kg=row.capacity_dm_kg,source_id=row.source_id)])],ignore_index=True)
        identities[row.pool]=(row.nutrient_material,row.source_kind)
        policies[row.pool]=dict(eligible=bool(row.eligible),species=set(str(row.eligible_species).split(';')) if pd.notna(row.eligible_species) else set(),
            maximum_fraction=float(row.maximum_diet_DM_fraction),source_id=row.source_id,eligibility_policy=row.eligibility_policy)
        audit.append(dict(M49_Country_Code=row.M49_Country_Code,pool=row.pool,source_item_code=code,
            capacity_dm_kg=row.capacity_dm_kg,eligible=bool(row.eligible),eligible_species=row.eligible_species,
            maximum_diet_DM_fraction=row.maximum_diet_DM_fraction,source_id=row.source_id,
            policy='disjoint_observed_SUA_Feed_after_all_competing_uses;quality_and_species_eligibility_separate;no_parent_mass_added'))
    return cap,identities,policies,pd.DataFrame(audit)
