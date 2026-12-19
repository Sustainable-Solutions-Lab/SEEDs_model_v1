"""Source-pinned residue boundary. Old input remains an explicit control.

The removal fractions are declared country/crop source-use scenarios, not
certificates of soil sustainability. Unknown sources retain their old cap.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import pandas as pd
from pasture_luc_accounts import normalize_m49

@dataclass(frozen=True)
class ResidueBoundary:
    sha256: str
    rows: tuple

def boundary_signature(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None

def load_residue_boundary(path):
    raw=Path(path).read_bytes()
    data=json.loads(raw)
    if data.get('schema')!='bioenergy_residue_boundary_v1':
        raise ValueError('Unsupported residue boundary schema')
    rows=[];keys=set()
    for original in data['rows']:
        row=dict(original);row['country']=normalize_m49(row['country'])
        year=float(row['year'])
        for name in ('gross_reference_tdm','removal_fraction','competing_fixed_tdm','competing_fraction'):
            row[name]=float(row[name])
        values=[row[n] for n in ('gross_reference_tdm','removal_fraction','competing_fixed_tdm','competing_fraction')]
        if (not math.isfinite(year) or year!=int(year) or year<=2020
            or not all(math.isfinite(v) and v>=0 for v in values)
            or not 0<=row['competing_fraction']<=row['removal_fraction']<=1
            or not row['source'] or not row['basis'] or not row['country'] or not row['parent_commodity']):
            raise ValueError('Invalid sourced residue boundary: '+str(original))
        row['year']=int(year);key=(row['country'],row['year'],row['parent_commodity'])
        if key in keys:raise ValueError('Duplicate sourced residue boundary: '+str(key))
        keys.add(key);rows.append(row)
    if not rows:raise ValueError('Source-consistent residue boundary is empty')
    return ResidueBoundary(hashlib.sha256(raw).hexdigest(),tuple(rows))

def apply_residue_boundary(resources, boundary, *, reference_years=None):
    """Apply only future, exactly identified physical pools; audit old and new."""
    out=resources.copy();out['competing_use_fraction']=0.
    lookup={(r['country'],r['year'],r['parent_commodity']):r for r in boundary.rows}
    if reference_years is not None:
        # SCI transfers the same reference generation/removal rules to actual parent output in every forecast year.
        lookup={(r['country'],year,r['parent_commodity']):{**r,'year':year} for r in boundary.rows for year in reference_years}
    audit=[];seen=set()
    for i,r in out.iterrows():
        if r.feedstock_category!='crop_residue':continue
        key=(r.M49_Country_Code,int(r.year),r.parent_commodity)
        if key not in lookup:continue
        if key in seen:raise ValueError('Multiple energy feedstocks duplicate one parent residue source: '+str(key))
        seen.add(key);new=lookup[key]
        audit.append(dict(country=key[0],year=key[1],parent_commodity=key[2],
            old_gross_reference_tdm=r.resource_available_tdm,
            old_removal_fraction=r.sustainable_fraction,
            old_competing_fixed_tdm=r.competing_use_tdm,**{k:v for k,v in new.items() if k not in ('country','year','parent_commodity','old_gross_reference_tdm','old_removal_fraction','old_competing_fixed_tdm')},
            contract_sha256=boundary.sha256))
        out.loc[i,'resource_available_tdm']=new['gross_reference_tdm']
        # Gross is a dry-matter quantity. Preserve the source's wet/dry ratio.
        old_dry=float(r.resource_available_tdm);old_wet=float(r.resource_available_t)
        if old_dry>0 and math.isfinite(old_wet):
            out.loc[i,'resource_available_t']=new['gross_reference_tdm']*old_wet/old_dry
        else:out.loc[i,'resource_available_t']=float('nan')
        out.loc[i,'sustainable_fraction']=new['removal_fraction']
        out.loc[i,'competing_use_tdm']=new['competing_fixed_tdm']
        out.loc[i,'competing_use_fraction']=new['competing_fraction']
        out.loc[i,'source']=new['source']
        out.loc[i,'notes']=str(r.notes)+'; '+new['basis']
    return out,pd.DataFrame(audit)

def reallocate_residue_mix(detail, resources):
    """Recompute the existing OMD-weight downscaling using current sources.

    National carrier energy, and therefore every regional/global AR6 target,
    stays fixed. Only the parent-crop split of the same residue carrier changes.
    This is deterministic preprocessing, not another optimization objective.
    """
    from bioenergy_physical_contract import usable_energy_gj_per_tdm
    out=detail.copy();audit=[]
    active=out.feedstock_category.eq('crop_residue') & out.parent_commodity.fillna('').ne('')
    keys=['M49_Country_Code','year','feedstock']
    capacity=resources.set_index(keys)
    if capacity.index.duplicated().any():raise ValueError('Ambiguous residue source weights')
    for group,rows in out[active].groupby(['scenario','M49_Country_Code','year','carrier','energy_basis'],sort=False):
        total=float(rows.energy_target_tj.sum())
        if total<=0:continue
        weights=[]
        for r in rows.itertuples(index=False):
            key=(r.M49_Country_Code,int(r.year),r.feedstock)
            if key not in capacity.index:raise ValueError('Residue mix lacks source capacity '+str(key))
            c=capacity.loc[key]
            weight=float(c.resource_available_tdm)*(float(c.sustainable_fraction)-float(c.competing_use_fraction))-float(c.competing_use_tdm)
            if not math.isfinite(weight):raise ValueError('Unknown residue source cannot define a mix weight')
            weights.append(max(0.,weight))
        mass_weights=pd.Series(weights,index=rows.index)
        usable=usable_energy_gj_per_tdm(rows)
        energy_weights=mass_weights*usable
        if energy_weights.sum()<=0:raise ValueError('Positive national residue energy has no sourced mix')
        energy=total*energy_weights/float(energy_weights.sum())
        dry=energy*1000./usable
        for i,r in rows.iterrows():
            old=float(r.feedstock_demand_tdm)
            for name in ('coproduct_feed_credit_tdm','residue_feed_competition_tdm'):
                credit=float(r[name]) if pd.notna(r[name]) else 0.
                if old<=0 and credit:raise ValueError('Cannot rebind credit without source biomass')
                out.loc[i,name]=credit*float(dry.loc[i])/old if old>0 else 0.
            audit.append(dict(country=group[1],year=group[2],feedstock=r.feedstock,
                old_energy_tj=r.energy_target_tj,new_energy_tj=energy.loc[i],
                old_dry_tdm=old,new_dry_tdm=dry.loc[i],country_energy_tj=total))
        out.loc[rows.index,'energy_target_tj']=energy
        out.loc[rows.index,'feedstock_demand_tdm']=dry
        out.loc[rows.index,'feedstock_demand_t']=dry/rows.dry_matter_fraction
        out.loc[rows.index,'energy_supplied_tj']=energy
        out.loc[rows.index,'energy_gap_tj']=0.
    return out,pd.DataFrame(audit)
