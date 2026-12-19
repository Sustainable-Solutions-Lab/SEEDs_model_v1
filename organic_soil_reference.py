"""Reconcile drained-soil parameters against the same country/year source.

Source zero drainage area is retained; it is not missing data or evidence that
organic soils cannot exist. Future use keeps the model's declared fixed-2020
drained-area fraction, not an endogenous prediction of new peatland drainage.
Gas factors are kt gas * 1000 / ha; they are already CO2/N2O, not C/N2O-N.
No regional donor, old *_org column, interpolation, or missing-to-zero rule is
used. Original parameter values remain unchanged on disk and in the audit.
"""
from pathlib import Path
import hashlib
import math

import numpy as np
import pandas as pd

from pasture_luc_accounts import normalize_m49

POLICY = 'same_country_year_FAOSTAT_TIER1_drained_area_and_gas_v1'
SOIL_LAND = {'Cropland organic soils':'Cropland', 'Grassland organic soils':'Pasture land'}
GASES = ('CO2', 'N2O')


def source_receipt(path):
    p=Path(path).resolve()
    return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}


def _number(value, label):
    try:value=float(value)
    except (ValueError,TypeError):raise ValueError('Missing/non-numeric organic-soil source: '+label)
    if not math.isfinite(value) or value<0:
        raise ValueError('Missing/negative organic-soil source: '+label)
    return value


def reconcile_parameters(parameters, emissions, land, *, countries, years=(2020,),
                         emission_source, land_source):
    """Return copied parameter table and per-cell, source-located change audit."""
    for receipt in [emission_source,land_source]:
        if not receipt.get('path') or len(str(receipt.get('sha256','')))!=64:
            raise ValueError('Organic-soil reconciliation needs source path and SHA256')
    p,e,l=parameters.copy(),emissions.copy(),land.copy()
    required={'M49_Country_Code','Item','paramName','paramMMS'}
    if not required<=set(p):raise ValueError('Invalid organic-soil parameter schema')
    for frame in [p,e,l]:frame['M49_Country_Code']=frame.M49_Country_Code.map(normalize_m49)
    e['source_row']=np.arange(len(e))+2;l['source_row']=np.arange(len(l))+2
    selected={normalize_m49(c) for c in countries}
    e=e[e.M49_Country_Code.isin(selected)&e.Source.eq('FAO TIER 1')&e.Item.isin(SOIL_LAND)]
    l=l[l.M49_Country_Code.isin(selected)&l.Element.eq('Area')&l.Item.isin(SOIL_LAND.values())]
    if e.duplicated(['M49_Country_Code','Item','Element']).any() or l.duplicated(['M49_Country_Code','Item']).any():
        raise ValueError('Ambiguous country/item source rows in organic-soil reconciliation')
    key=['M49_Country_Code','Item','paramName','paramMMS']
    target=p.M49_Country_Code.isin(selected)&p.Item.isin(SOIL_LAND)&p.paramName.isin(['Area correlation','Emission factor'])
    if p.loc[target].duplicated(key).any():raise ValueError('Duplicate organic-soil parameter key')
    p=p.set_index(key);e=e.set_index(['M49_Country_Code','Item','Element']);l=l.set_index(['M49_Country_Code','Item'])
    audits=[]
    for country in sorted(selected):
        for soil,land_item in SOIL_LAND.items():
            try:
                area=e.loc[(country,soil,'Area')]
                gases={gas:e.loc[(country,soil,f'Drained organic soils ({gas})')] for gas in GASES}
            except KeyError as exc:raise ValueError(f'Missing organic-soil source key: {country}/{soil}') from exc
            total=l.loc[(country,land_item)] if (country,land_item) in l.index else None
            if area.Unit!='ha' or any(g.Unit!='kt' for g in gases.values()):
                raise ValueError('Organic-soil source units must be area ha and gas kt')
            if total is not None and total.Unit not in {'ha','1000 ha'}:raise ValueError('Unsupported land area unit: '+str(total.Unit))
            for year in sorted({int(y) for y in years}):
                col=f'Y{year}'
                a=_number(area.get(col),f'{country}/{soil}/Area/{year}')
                denominator=(np.nan if total is None else
                    _number(total.get(col),f'{country}/{land_item}/Area/{year}')*(1000. if total.Unit=='1000 ha' else 1.))
                masses={gas:_number(row.get(col),f'{country}/{soil}/{gas}/{year}') for gas,row in gases.items()}
                if a==0.:
                    if any(v!=0. for v in masses.values()):raise ValueError('Zero source drainage area contradicts positive gas emissions')
                    fraction=0.;efs={gas:np.nan for gas in GASES}
                else:
                    if not math.isfinite(denominator) or denominator<=0. or a>denominator*(1.+1e-10):
                        raise ValueError(f'Organic-soil area exceeds matched land denominator: {country}/{soil}/{year}')
                    fraction=a/denominator;efs={gas:v*1000./a for gas,v in masses.items()}
                cells=[('Area correlation','N2O_CO2',fraction,'ratio',int(area.source_row),
                        'source_zero_drained_area' if a==0 else 'same_year_drained_area_over_land')]
                cells += [('Emission factor',gas,efs[gas],'t/ha',int(gases[gas].source_row),
                           'not_applicable_zero_drained_area' if a==0 else 'same_year_gas_mass_over_drained_area') for gas in GASES]
                for parameter,gas,new,unit,source_row,method in cells:
                    k=(country,soil,parameter,gas)
                    old=p.at[k,col] if k in p.index and col in p else np.nan
                    if k not in p.index:
                        p.loc[k,:]=np.nan
                        p.at[k,'Process']='Drained organic soils';p.at[k,'units']=unit
                    p.at[k,col]=new
                    audits.append(dict(M49_Country_Code=country,Item=soil,paramName=parameter,paramMMS=gas,
                        year=year,previous_value=old,reconciled_value=new,units=unit,policy=POLICY,method=method,
                        source_organic_area_ha=a,source_land_area_ha=denominator,
                        source_gas_emissions_kt=masses.get(gas,np.nan),
                        emission_source_path=emission_source['path'],emission_source_sha256=emission_source['sha256'],
                        emission_source_row=source_row,area_source_row=int(area.source_row),
                        land_source_path=land_source['path'],land_source_sha256=land_source['sha256'],
                        land_source_row=int(total.source_row) if total is not None else np.nan))
    return p.reset_index(),pd.DataFrame(audits)


def reconcile_from_files(parameters, emission_path, land_path, *, countries, years=(2020,)):
    return reconcile_parameters(parameters,pd.read_csv(emission_path),pd.read_csv(land_path),
        countries=countries,years=years,emission_source=source_receipt(emission_path),land_source=source_receipt(land_path))
