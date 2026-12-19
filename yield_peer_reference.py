"""Calibrate a positive yield parameter from other producers of the same item."""
import numpy as np
import pandas as pd


def yield_peers(country, values, geography):
    """Give each donor country one vote. Prefer the same subregion and income class."""
    donors = values.loc[values.gt(0) & np.isfinite(values) & (values.index != country)].dropna()
    donors = donors.loc[donors.index.intersection(geography.index)].sort_index()
    levels = [('Region_agg5', 'Income_group'), ('Region_agg5',), ('Region_agg2', 'Income_group'),
              ('Region_agg2',), ('Income_group',), ()]
    for level in levels:
        peers = donors
        for field in level:
            label = geography.at[country, field]
            peers = peers.loc[geography.loc[peers.index, field].eq(label)]
        if len(peers) >= 2 or (not level and len(peers)):
            return float(peers.median()), '+'.join(level) or 'global', '|'.join(peers.index)
    raise ValueError(f'No positive peer yield for {country}, {values.name}')


def repair_base_yields(stats, dictionary, base_year=2020):
    geo = pd.read_excel(dictionary, sheet_name='region', usecols=['M49_Country_Code',
                        'Region_agg5', 'Region_agg2', 'Income_group']).set_index('M49_Country_Code')
    keys = ['M49_Country_Code', 'commodity']
    production = stats['production'].loc[lambda d: d.year.eq(base_year)].groupby(keys).production_t.sum(min_count=1)
    audits = []
    for table, unit in [('yield', 'yield_t_per_ha'), ('livestock_yield', 'yield_t_per_head')]:
        frame = stats[table]
        base = frame.loc[frame.year.eq(base_year)].set_index(keys)
        if base.index.has_duplicates:
            raise ValueError(f'Duplicate base {unit} accounts')
        # The generic yield table can also contain the source kg/animal series.
        # Its operational crop scope is identified by harvested-area accounts.
        items = set(stats['area'].commodity) if table == 'yield' else set(frame.commodity)
        base = base.loc[base.index.get_level_values('commodity').isin(items)]
        candidates = base[unit].reindex(base.index.union(production.loc[
            production.gt(0) & production.index.get_level_values('commodity').isin(items)].index))
        for (country, item), old in candidates.loc[candidates.eq(0) |
                (candidates.isna() & production.reindex(candidates.index).gt(0))].items():
            values = base[unit].where(production.reindex(base.index).gt(0)).xs(item, level='commodity')
            value, level, peers = yield_peers(country, values, geo)
            # Existing future projections may already contain a copied zero.
            mask = frame.M49_Country_Code.eq(country) & frame.commodity.eq(item) & frame.year.ge(base_year)
            frame = frame.copy() if frame is stats[table] else frame
            frame.loc[mask & (frame[unit].eq(0) | frame[unit].isna()), unit] = value
            if (country, item) not in base.index:
                source = stats['production'].loc[lambda d: d.M49_Country_Code.eq(country) & d.commodity.eq(item)
                                                 & d.year.eq(base_year), ['country', 'M49_Country_Code', 'iso3', 'commodity', 'year']]
                frame = pd.concat([frame, source.assign(**{unit: value})], ignore_index=True)
            audits.append(dict(country=country, commodity=item, parameter='base_value_2020', unit=unit,
                               observed=old, effective=value, peer_median=value, peer_level=level,
                               peer_countries=peers, production_t=production.get((country, item), np.nan)))
        stats[table] = frame
    stats['base_yield_peer_audit'] = pd.DataFrame(audits, columns=['country','commodity','parameter','unit',
        'observed','effective','peer_median','peer_level','peer_countries','production_t'])
