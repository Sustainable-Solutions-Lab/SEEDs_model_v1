"""Exclusive domestic farm hectares and crop quantities for S4 land and emissions reports."""
from __future__ import annotations

import numpy as np
import pandas as pd


KEY = ['M49_Country_Code', 'year', 'commodity']


def crop_fields(records: list[dict], country_by_m49: dict) -> pd.DataFrame:
    """Marketed cottonseed stays in oilcrop supply but carries no second farm footprint."""
    columns = KEY + ['country', 'market_supply_t', 'field_production_t', 'crop_area_ha']
    if not records:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(records)
    amounts = ['raw_cotton_t', 'oilcrop_supply_t', 'fixed_supply_t',
               'cotton_area_ha', 'other_oilcrops_area_ha']
    values = frame[amounts].apply(pd.to_numeric, errors='raise')
    code = frame['country'].astype(str).str.removeprefix("'")
    if not code.str.fullmatch(r'[0-9]{1,3}').all():
        raise ValueError('Cotton farm result requires a country M49 code')
    frame['M49_Country_Code'] = "'" + code.str.zfill(3)
    frame['country'] = frame.M49_Country_Code.map(country_by_m49)
    if (frame.country.isna().any() or frame.duplicated(['M49_Country_Code', 'year']).any()
            or not np.isfinite(values).all().all() or (values < -1e-6).any().any()):
        raise ValueError('Invalid country, duplicate year, or invalid mass/area in cotton farm output')
    remaining = values.oilcrop_supply_t - values.fixed_supply_t
    if (remaining < -np.maximum(1e-5, values.oilcrop_supply_t.abs() * 1e-9)).any():
        raise ValueError('Marketed oilcrop output is smaller than fixed joint supply')
    base = frame[['M49_Country_Code', 'year', 'country']]
    cotton = base.assign(commodity='Cotton', market_supply_t=values.raw_cotton_t,
                         field_production_t=values.raw_cotton_t, crop_area_ha=values.cotton_area_ha)
    oil = base.assign(commodity='Oilpalm', market_supply_t=values.oilcrop_supply_t,
                      field_production_t=remaining.clip(lower=0), crop_area_ha=values.other_oilcrops_area_ha)
    result = pd.concat([cotton, oil], ignore_index=True)[columns]
    result['crop_area_ha'] = result.crop_area_ha.clip(lower=0)
    return result


def covered_fields(frame: pd.DataFrame, fields: pd.DataFrame) -> np.ndarray:
    """Both frames use normalized M49, year and commodity keys."""
    return pd.MultiIndex.from_frame(frame[KEY]).isin(pd.MultiIndex.from_frame(fields[KEY]))


def assert_fertilizer_coverage(results: dict, fields: pd.DataFrame, future_years: list[int]) -> None:
    """Add measured zero footprints and require physical rates for every planted joint crop."""
    current = fields[fields.year.isin(future_years)]
    if current.empty:
        return
    fertilizer = results.get('Synthetic fertilizers', pd.DataFrame(columns=[
        'M49_Country_Code', 'Item', 'year', 'process', 'CH4_kt', 'N2O_kt', 'CO2_kt']))
    planted = current.loc[current.crop_area_ha.gt(0)]
    covered = fertilizer.loc[fertilizer.N2O_kt.notna()].rename(columns={'Item': 'commodity'})
    missing = planted.loc[~covered_fields(planted, covered), KEY]
    if not missing.empty:
        raise ValueError(f'No physical fertilizer emission account for planted joint crop: {missing.to_dict("records")}')
    zeros = current.loc[current.crop_area_ha.eq(0), KEY].rename(columns={'commodity': 'Item'}).assign(
        process='Synthetic fertilizers', CH4_kt=0., N2O_kt=0., CO2_kt=0.)
    results['Synthetic fertilizers'] = pd.concat([fertilizer, zeros], ignore_index=True)
