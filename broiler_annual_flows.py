"""Annual slaughter and carcass yields of chickens from the archived FAOSTAT production release."""
from config_paths import get_data_path
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from yield_peer_reference import yield_peers

MEAT = 'Meat of chickens, fresh or chilled'
BROILERS = 'Chickens, broilers'
FLOW = 'Producing Animals/Slaughtered'
CARCASS = 'Yield/Carcass Weight'
COUNTRY = 'M49_Country_Code'
RAW_FILE = Path('retired-unused-raw/Production_Crops_Livestock_E_All_Data_NOFLAG.csv')
MODEL_FILE = 'Production_Crops_Livestock_annual_slaughter.csv'


def annual_observations(path, years):
    columns = {'Area Code (M49)', 'Item', 'Element', 'Unit', *years}
    raw = pd.read_csv(path, usecols=lambda c: c in columns, encoding='latin1')
    raw = raw[raw.Item.eq(MEAT)].rename(columns={'Area Code (M49)': COUNTRY})
    required = {FLOW: ('1000 An', 1000.), CARCASS: ('0.1 g/An', .0001), 'Production': ('t', 1.)}
    tables = {}
    for name, (unit, factor) in required.items():
        part = raw[raw.Element.eq(name)]
        if set(part.Unit) != {unit} or part[COUNTRY].duplicated().any():
            raise ValueError(f'Unexpected FAOSTAT chicken units or duplicate countries for {name} in {path}')
        table = part.set_index(COUNTRY).reindex(columns=years).apply(pd.to_numeric, errors='raise') * factor
        if (table < 0).any().any():
            raise ValueError(f'Negative FAOSTAT chicken observation for {name}')
        tables[name] = table
    # A recorded zero with no slaughter does not measure a carcass weight.
    weight = tables[CARCASS]
    positive_heads = tables[FLOW].where(tables[FLOW].gt(0))
    weight = weight.where(weight.gt(0) | (weight.eq(0) & tables['Production'].eq(0) & positive_heads.notna()))
    tables[CARCASS] = weight.combine_first(tables['Production'] * 1000. / positive_heads)
    return tables


def correct_broiler_accounts(frame, raw_path, dictionary, feed_reference):
    """Preserve selected meat tonnes and inventories. Reconcile flow, yield and turnover in their own units."""
    years = [c for c in frame if c.startswith('Y') and c[1:].isdigit()]
    source = annual_observations(raw_path, years)
    selected = frame[frame.Select.eq(1)]
    def account(item, element, unit):
        subset = selected[selected.Item.eq(item) & selected.Element.eq(element)]
        if subset[COUNTRY].duplicated().any() or set(subset.Unit) != {unit}:
            raise ValueError(f'Invalid selected broiler account: {item}/{element}/{unit}')
        return subset.set_index(COUNTRY)[years]
    original_q = account(MEAT, 'Production', 't')
    original_stock = account(BROILERS, 'Stocks', 'An')
    # S2 synchronizes these two years with the accepted product and resident flock ledgers.
    # Use precisely those quantities for the flow identity without overwriting their inputs.
    prepared = pd.read_csv(feed_reference/'production_reference_2015_2020.csv',
        usecols=[COUNTRY,'commodity','year','production_t'])
    prepared = prepared[prepared.commodity.eq(BROILERS)].pivot(index=COUNTRY,columns='year',values='production_t')
    inventory = pd.read_csv(feed_reference/'stock_reference_2015_2020.csv',
        usecols=[COUNTRY,'livestock_commodity','stock2015','stock2020'])
    inventory = inventory[inventory.livestock_commodity.eq(BROILERS)].set_index(COUNTRY,verify_integrity=True)
    countries = original_q.index.union(prepared.index)
    production = original_q.reindex(countries).copy()
    stock = original_stock.reindex(countries).copy()
    for y in (2015,2020):
        production.loc[prepared.index,f'Y{y}'] = prepared[y]
        stock.loc[inventory.index.intersection(countries),f'Y{y}'] = inventory[f'stock{y}']
    heads = source[FLOW].reindex(production.index)
    published = source[CARCASS].reindex(production.index)
    flow = heads.where(heads.gt(0) | (heads.eq(0) & production.eq(0)))
    inferred = flow.isna() & production.gt(0) & published.gt(0)
    flow = flow.mask(inferred, production * 1000. / published.where(published.gt(0)))
    weight = production * 1000. / flow.where(flow.gt(0))
    method = pd.DataFrame('unobserved', index=production.index, columns=years)
    method = method.mask(flow.notna(), 'reported_slaughter').mask(inferred, 'derived_from_reported_carcass')
    peers = {}
    geo = pd.read_excel(dictionary, sheet_name='region',
        usecols=[COUNTRY,'Region_agg5','Region_agg2','Income_group']).set_index(COUNTRY)
    for year in ('Y2015','Y2020'):
        missing = production[year].gt(0) & weight[year].isna() & production.index.isin(prepared.index)
        donor_yields = weight[year].where(production[year].gt(0)).copy()
        for country in production.index[missing]:
            value, level, donors = yield_peers(country, donor_yields, geo)
            weight.at[country,year] = value
            flow.at[country,year] = production.at[country,year] * 1000. / value
            method.at[country,year] = 'prepared_year_peer_estimate'
            peers[country,year] = (level, donors)
    ratio = flow / stock.reindex(flow.index).where(lambda s: s.gt(0))
    out = frame.copy()
    for item, elem, unit, values in [(BROILERS,FLOW,'An',flow),(MEAT,CARCASS,'kg/An',weight),
                                     (BROILERS,'Producing/Slaughtered ratio','ratio',ratio)]:
        existing = account(item,elem,unit)
        missing = values.index[values.notna().any(axis=1)].difference(existing.index)
        for country in missing:
            template=selected[selected.Item.eq(item) & selected.Element.eq(elem)].iloc[0].copy()
            template[COUNTRY]=country
            template['Area']=frame.loc[frame[COUNTRY].eq(country),'Area'].iloc[0]
            template['Note']='Annual chicken flow from prepared product and carcass accounts'
            out.loc[len(out)] = template
        rows = out.index[out.Select.eq(1) & out.Item.eq(item) & out.Element.eq(elem)]
        out.loc[rows,years] = values.reindex(out.loc[rows,COUNTRY]).to_numpy()
    audit = pd.concat({key:table.rename_axis(columns='year').stack() for key,table in {
        'production_t':production,'source_slaughter_head':heads,'source_carcass_kg_head':published,
        'model_annual_flow_head':flow,'model_carcass_kg_head':weight,'stock_for_turnover_head':stock,
        'source_table_production_t':original_q.reindex(countries),
        'turnover_per_year':ratio,'method':method}.items()},axis=1).reset_index()
    audit['peer_countries'] = [peers.get((c,y),(None,None))[1] for c,y in zip(audit[COUNTRY],audit.year)]
    audit['peer_group'] = [peers.get((c,y),(None,None))[0] for c,y in zip(audit[COUNTRY],audit.year)]
    return out, audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production', required=True, type=Path)
    parser.add_argument('--dictionary', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--audit', required=True, type=Path)
    from config_paths import get_feed_reference_base
    parser.add_argument('--feed-reference',type=Path,default=Path(get_data_path('dmi_2020')))
    args = parser.parse_args()
    data = pd.read_csv(args.production, low_memory=False, float_precision='round_trip')
    corrected, audit = correct_broiler_accounts(data, args.production.parent/RAW_FILE, args.dictionary,args.feed_reference)
    # This maintenance command updates an existing published table. Retain the
    # original text, precision and missing-value notation in unrelated accounts.
    original_text = pd.read_csv(args.production, dtype=str, keep_default_na=False)
    years = [c for c in data if c.startswith('Y') and c[1:].isdigit()]
    edit = data.Select.eq(1) & ((data.Item.eq(BROILERS) & data.Element.isin([FLOW,'Producing/Slaughtered ratio']))
                                | (data.Item.eq(MEAT) & data.Element.eq(CARCASS)))
    original_text.loc[edit,years] = corrected.loc[original_text.index[edit],years].astype('string').fillna('')
    original_text = pd.concat([original_text,corrected.iloc[len(data):]],ignore_index=True)
    original_text.to_csv(args.output, index=False)
    audit.to_csv(args.audit, index=False)
