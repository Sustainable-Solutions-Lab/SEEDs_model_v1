"""Domain-specific contracts from dict_v3/Emis_item.

Rows describe emission processes, not independent product quantities. Repeated
process rows are deduplicated; a shared elasticity/feed alias remains one-to-many.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
import pandas as pd

VERSION = 'emis_item_accounts_v1_20261020'
EMPTY = {'', 'nan', 'none', 'no', 'non food', 'non-food'}
DOMAIN_COLUMNS = {
    'production': 'Item_Production_Map', 'demand': 'Item_Demand_Map',
    'nutrition': 'Item_Nutrition_Map', 'yield': 'Item_Yield_Map',
    'area': 'Item_Area_Map', 'slaughter': 'Item_Slaughtered_Map',
    'stock': 'Item_Stock_Map', 'elasticity': 'Item_Elasticity_Map',
    'price': 'Item_Price_Map', 'trade': 'Item_Trade_Map',
    'feed_species': 'Item_Feed_Map', 'fertilizer': 'Item_Fertilizer_Map',
}


def clean(value):
    if value is None or pd.isna(value): return None
    value = str(value).strip()
    return None if value.casefold() in EMPTY else value


def key(value):
    """Normalize typography only; never equate milk, meat, grain or oil scopes."""
    return re.sub(r'\s+', ' ', re.sub(r'\s*[-–—]\s*', '-', str(value).strip())).casefold()


@dataclass
class ItemDictionary:
    rows: pd.DataFrame

    def __post_init__(self):
        from oilcrop_accounts import effective_dictionary
        self.rows = effective_dictionary(self.rows)
        self.rows.columns = self.rows.columns.astype(str).str.strip()
        if 'Item_Emis' not in self.rows: raise ValueError('Emis_item requires Item_Emis')
        self.rows = self.rows[self.rows.Item_Emis.map(clean).notna()].copy()
        self.rows['Item_Emis'] = self.rows.Item_Emis.map(clean)

    def aliases(self, domain):
        column = DOMAIN_COLUMNS[domain]
        result = {}
        if column not in self.rows: return result
        for commodity, value in self.rows[['Item_Emis', column]].drop_duplicates().itertuples(index=False):
            value = clean(value)
            if value is None: continue
            for alias in re.split(r'[;|]', value):
                alias = clean(alias)
                if alias: result.setdefault(key(alias), set()).add(commodity)
        return {alias: tuple(sorted(targets)) for alias, targets in result.items()}

    def unique_aliases(self, domain):
        aliases = self.aliases(domain)
        ambiguous = {k:v for k,v in aliases.items() if len(v)!=1}
        if ambiguous: raise ValueError(f'{DOMAIN_COLUMNS[domain]} requires explicit allocation: {ambiguous}')
        return {k:v[0] for k,v in aliases.items()}

    def property(self, column):
        result = {}
        if column not in self.rows: return result
        for commodity, group in self.rows.groupby('Item_Emis', sort=False):
            vals = [v for v in group[column].dropna().unique() if str(v).strip()]
            if len(vals)>1: raise ValueError(f'Conflicting {column} for {commodity}: {vals}')
            if vals: result[commodity]=vals[0]
        return result


def load_item_dictionary(path):
    from runtime_data_cache import read_excel_cached
    return ItemDictionary(read_excel_cached(path, sheet_name='Emis_item'))


def audit_mass_scope(dictionary):
    """Flag known incompatible aggregate mass bases; mapping is not conversion."""
    production=dictionary.property('Item_Production_Map')
    demand=dictionary.property('Item_Demand_Map')
    rows=[]
    for commodity in set(dictionary.unique_aliases('demand').values()):
        if 'oil equivalent' in key(production.get(commodity,'')) and key(demand.get(commodity,''))=='oilcrops':
            rows.append(dict(country='ALL',commodity=commodity,
                reason='Unresolved oil-equivalent production versus primary-oilcrop demand; aggregate overlaps separately modeled oilcrops',
                production_mapping=production[commodity],demand_mapping=demand[commodity]))
    return pd.DataFrame(rows,columns=['country','commodity','reason','production_mapping','demand_mapping'])
