"""Convert verified daily, annual or energy-based intake with explicit inventory basis."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_pasture_feed import m49


def convert(df):
    required=['M49_Country_Code','Species','source_year','source_id','cohort_stock_basis']
    if any(c not in df for c in required):raise ValueError('Missing identity/provenance fields')
    d=df.copy();d['M49_Country_Code']=d.M49_Country_Code.map(m49)
    if d[required].isna().any().any():raise ValueError('Incomplete DMI source fields; template is not data')
    if d.source_id.astype(str).str.strip().eq('').any():raise ValueError('Source provenance is required')
    if not d.cohort_stock_basis.eq('annual_mean_inventory').all():raise ValueError('Throughput/slaughter counts cannot substitute for annual mean inventory')
    if d.duplicated(['M49_Country_Code','Species','source_year']).any():raise ValueError('Aggregate production systems with verified inventory weights first')
    empty=pd.Series(np.nan,index=d.index)
    annual=pd.to_numeric(d.get('annual_kg_DM_per_head',empty),errors='coerce')
    daily=pd.to_numeric(d.get('dmi_kg_DM_per_head_day',empty),errors='coerce')
    days=pd.to_numeric(d.get('feeding_days',empty),errors='coerce')
    need=annual.isna() & daily.isna()
    if need.any():
        fields=['energy_requirement_MJ_head_day','energy_density_MJ_kg_DM','energy_requirement_basis','energy_density_basis']
        if any(c not in d for c in fields):raise ValueError('Missing annual/daily intake or compatible energy inputs')
        if not d.loc[need,'energy_requirement_basis'].isin(['GE','ME']).all():raise ValueError('Unknown energy requirement basis')
        if not d.loc[need,'energy_requirement_basis'].eq(d.loc[need,'energy_density_basis']).all():raise ValueError('GE and ME must not be mixed')
        e=pd.to_numeric(d.loc[need,'energy_requirement_MJ_head_day'],errors='raise')
        q=pd.to_numeric(d.loc[need,'energy_density_MJ_kg_DM'],errors='raise')
        if not ((e>0)&(q>0)&np.isfinite(e)&np.isfinite(q)).all():raise ValueError('Invalid energy inputs')
        daily.loc[need]=e/q
    use_daily=daily.notna()
    if use_daily.any():
        if not (days[use_daily].between(1,366)&np.isfinite(days[use_daily])).all():raise ValueError('Daily intake needs an explicit feeding duration')
        if not ((daily[use_daily]>0)&np.isfinite(daily[use_daily])).all():raise ValueError('Invalid daily DMI')
        conflict=use_daily & annual.notna()
        if conflict.any() and not np.allclose(annual[conflict],daily[conflict]*days[conflict],rtol=1e-9,atol=1e-8):raise ValueError('Annual and daily intake disagree')
        annual=annual.fillna(daily*days)
    if not ((annual>0)&np.isfinite(annual)).all():raise ValueError('Invalid annual intake')
    d['dmi_kg_DM_per_head_day']=daily;d['annual_kg_DM_per_head']=annual
    d['annualization_basis']=np.where(use_daily,'daily_times_explicit_feeding_days','reported_annual_intake')
    wide=d.pivot(index=['M49_Country_Code','Species'],columns='source_year',values='annual_kg_DM_per_head')
    wide.columns=['Y'+str(int(x)) for x in wide.columns]
    return d,wide.reset_index()


def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    ledger,out=convert(pd.read_csv(a.input,dtype={'M49_Country_Code':str}));a.output.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(a.output,index=False,encoding='utf-8-sig');ledger.to_csv(a.output.with_name(a.output.stem+'_source_ledger.csv'),index=False,encoding='utf-8-sig')
if __name__=='__main__':main()
