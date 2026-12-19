# -*- coding: utf-8 -*-
from __future__ import annotations
from config_paths import get_data_path

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd
from config_paths import get_src_base


def _norm_m49(val) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ''
    s = str(val).strip()
    if s.startswith("'"):
        s = s[1:]
    s = s.strip()
    if not s:
        return ''
    if s.count('.') == 1:
        left, right = s.split('.', 1)
        if left.isdigit() and right.strip('0') == '':
            s = left
    if s.isdigit():
        return f"'{s.zfill(3)}"
    return f"'{s}"


def _year_cols(cols: Iterable[str]) -> List[str]:
    out = []
    for c in cols:
        if isinstance(c, str) and c.startswith('Y') and c[1:].isdigit():
            out.append(c)
    return out


def _load_region_m49(dict_path: Path) -> List[str]:
    df = pd.read_excel(dict_path, sheet_name='region')
    df.columns = [str(c).strip() for c in df.columns]
    if 'M49_Country_Code' not in df.columns or 'Region_label_new' not in df.columns:
        return []
    label = df['Region_label_new'].astype(str).str.strip().str.lower()
    df = df[(label != 'no') & (label != '')]
    codes = {_norm_m49(v) for v in df['M49_Country_Code'].tolist()}
    return sorted(c for c in codes if c)


def _load_production_long(prod_path: Path,
                          country_set: set,
                          item_set: set) -> Tuple[Dict[Tuple[str, int], Dict[str, float]], List[str]]:
    with prod_path.open('r', encoding='utf-8', errors='ignore') as f:
        df = pd.read_csv(f)
    df.columns = [str(c).replace('\ufeff', '').strip() for c in df.columns]
    from S2_0_load_data import _filter_select_rows
    df=_filter_select_rows(df)
    if 'Element' not in df.columns or 'Item' not in df.columns:
        return {}, []
    df['Element'] = df['Element'].astype(str).str.strip()
    df = df[df['Element'].str.lower() == 'production']
    if 'M49_Country_Code' not in df.columns:
        return {}, []
    df['m49_norm'] = df['M49_Country_Code'].apply(_norm_m49)
    df = df[df['m49_norm'].isin(country_set)]
    df['Item'] = df['Item'].astype(str).str.strip()
    df = df[df['Item'].isin(item_set)]
    if df.empty:
        return {}, []
    year_cols = _year_cols(df.columns)
    factor=df['Unit'].astype(str).str.strip().str.lower().map(
        {'t':1.,'tonnes':1.,'tonne':1.,'1000 t':1000.,'1000 tonnes':1000.})
    if factor.isna().any():raise ValueError('Unsupported production mass unit')
    for c in year_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')*factor
    df=df[['m49_norm','Item']+year_cols].drop_duplicates()
    if df.duplicated(['m49_norm','Item']).any():raise ValueError('Conflicting production rows for child allocation')
    long_df = df.melt(id_vars=['m49_norm', 'Item'],
                      value_vars=year_cols,
                      var_name='year',
                      value_name='value')
    long_df['year'] = pd.to_numeric(long_df['year'].astype(str).str.lstrip('Y'), errors='coerce')
    long_df = long_df.dropna(subset=['year'])
    long_df['year'] = long_df['year'].astype(int)
    long_df=long_df.dropna(subset=['value'])
    prod_by: Dict[Tuple[str, int], Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for r in long_df.itertuples(index=False):
        prod_by[(r.m49_norm, int(r.year))][str(r.Item)] += float(r.value)
    return prod_by, year_cols


def _split_rows(demand_df: pd.DataFrame,
                year_cols: List[str],
                prod_by: Dict[Tuple[str, int], Dict[str, float]],
                split_rules: Dict[str, List[Tuple[str, str]]],
                audit: list | None = None) -> List[Dict[str, object]]:
    from item_dictionary import VERSION
    new_rows: List[Dict[str, object]] = []
    target_items = set(split_rules.keys())
    if demand_df.empty or not target_items:
        return new_rows
    parent_production=demand_df[demand_df.Element.astype(str).str.lower().eq('production')]
    parent_lookup={(r['m49_norm'],r['Item']):r for r in parent_production.to_dict('records')}
    for _, row in demand_df[demand_df['Item'].isin(target_items)].iterrows():
        row_dict = row.to_dict()
        base_item = str(row_dict.get('Item', '')).strip()
        m49_norm = row_dict.get('m49_norm', '')
        splits = split_rules.get(base_item, [])
        if not splits:
            continue
        for new_item, prod_item in splits:
            new_row = dict(row_dict)
            new_row['Item'] = new_item
            new_row['split_scope_version']=VERSION
            for ycol in year_cols:
                year = int(ycol[1:])
                base_val=pd.to_numeric(row_dict.get(ycol),errors='coerce')
                prod_map = prod_by.get((m49_norm, year), {})
                total_prod = sum(float(prod_map.get(p_item, 0.0) or 0.0) for _, p_item in splits)
                parent=parent_lookup.get((m49_norm,base_item),{})
                parent_value=pd.to_numeric(parent.get(ycol),errors='coerce')
                factor=1000. if '1000' in str(parent.get('Unit','')) else 1.
                parent_t=float(parent_value)*factor if pd.notna(parent_value) else float('nan')
                scope_status=('parent_production_control' if pd.notna(parent_t) and parent_t>0
                    else 'estimated_children_control_parent_zero_or_missing')
                if pd.isna(base_val):
                    new_row[ycol]=float('nan')
                elif total_prod > 0 and base_val != 0:
                    # Rounded aggregate production can be zero while detailed
                    # child output is positive. Retain the explicit child
                    # control and flag its unverified parent coverage.
                    denominator=max(total_prod,parent_t) if pd.notna(parent_t) and parent_t>0 else total_prod
                    share = float(prod_map.get(prod_item, 0.0) or 0.0) / denominator
                    new_row[ycol] = base_val * share
                else:
                    new_row[ycol] = 0.0 if pd.notna(new_row.get(ycol)) else float('nan')
                if audit is not None:
                    audit.append(dict(country=m49_norm,parent=base_item,child=new_item,element=row_dict['Element'],
                        year=year,parent_value=base_val,child_value=new_row[ycol],unit=row_dict.get('Unit'),
                        child_production_t=prod_map.get(prod_item,0.),parent_production_t=parent_t,
                        represented_production_t=total_prod,scope_version=VERSION,scope_status=scope_status))
            # Keep zero/blank child rows: deleting them made import-only
            # countries vanish from the food-use account.
            new_rows.append(new_row)
    return new_rows


def main() -> None:
    base = Path(__file__).resolve().parent
    fbs_path = base / 'input' / 'Driver' / 'retired_unused_raw' / 'FoodBalanceSheets_E_All_Data_NOFLAG.csv'
    prod_path = base / 'input' / 'Production_Trade' / 'Production_Crops_Livestock_E_All_Data_NOFLAG_yield_refilled_baseYearFilled.csv'
    dict_path = Path(get_data_path('dict_v3_path'))
    import argparse
    parser=argparse.ArgumentParser(description='Create dictionary-based FBS children with explicit parent coverage')
    parser.add_argument('--output',type=Path,default=base/'input'/'Production_Trade'/'FoodBalanceSheets_shared_accounts_20261020.csv')
    args=parser.parse_args()
    out_path=args.output

    country_codes = _load_region_m49(dict_path)
    country_set = set(country_codes)

    with fbs_path.open('r', encoding='utf-8', errors='ignore') as f:
        full_df = pd.read_csv(f)
    full_df.columns = [str(c).replace('\ufeff', '').strip() for c in full_df.columns]
    if 'Element' not in full_df.columns or 'Item' not in full_df.columns:
        raise ValueError("FBS file missing Element/Item columns")
    if 'M49_Country_Code' not in full_df.columns:
        raise ValueError("FBS file missing M49_Country_Code column")

    year_cols = _year_cols(full_df.columns)
    m49_norm = full_df['M49_Country_Code'].apply(_norm_m49)
    elem_norm = full_df['Element'].astype(str).str.strip().str.lower()
    demand_mask = (
        m49_norm.isin(country_set)
        & elem_norm.isin({'domestic supply quantity','production','seed','feed','food','losses',
            'processing','other uses (non-food)','tourist consumption','stock variation','residuals',
            'import quantity','export quantity'})
    )
    demand_df = full_df.loc[demand_mask].copy()
    demand_df['m49_norm'] = m49_norm[demand_mask].values
    demand_df['Item'] = demand_df['Item'].astype(str).str.strip()
    for c in year_cols:
        demand_df[c] = pd.to_numeric(demand_df[c], errors='coerce')

    # The dictionary owns child demand and production names. The five parent
    # groups are FBS categories; they are not substitute model commodity names.
    from item_dictionary import load_item_dictionary,clean
    from commodity_reference import SPLIT_PARENTS
    contract=load_item_dictionary(dict_path)
    demand=contract.property('Item_Demand_Map');production=contract.property('Item_Production_Map')
    split_rules={parent:[(str(alias),str(production[item])) for item,alias in demand.items()
        if clean(alias) and str(alias).startswith(prefix) and clean(production.get(item))]
        for prefix,parent in SPLIT_PARENTS.items()}
    prod_items = sorted({prod for pairs in split_rules.values() for _, prod in pairs})
    prod_by, _ = _load_production_long(prod_path, country_set, set(prod_items))

    audit=[]
    new_rows = _split_rows(demand_df, year_cols, prod_by, split_rules,audit)
    extra_df = pd.DataFrame(new_rows) if new_rows else pd.DataFrame(columns=full_df.columns)
    if 'm49_norm' in extra_df.columns:
        extra_df = extra_df.drop(columns=['m49_norm'])
    child_names={item for pairs in split_rules.values() for item,_ in pairs}
    full_df=full_df[~full_df.Item.isin(child_names)].copy()
    out_df = pd.concat([full_df, extra_df], ignore_index=True)
    out_df = out_df.sort_values(['M49_Country_Code', 'Item', 'Element'], kind='mergesort')
    if out_path.suffix.lower()!='.csv':raise ValueError('Use a new .csv derived output; preserve source workbooks')
    out_path.parent.mkdir(parents=True,exist_ok=True)
    out_df.to_csv(out_path,index=False,encoding='utf-8-sig')
    pd.DataFrame(audit).to_csv(out_path.with_name(out_path.stem+'_split_audit.csv'),index=False)
    print(f"output_rows={len(out_df)} new_rows={len(extra_df)} output={out_path}")


if __name__ == '__main__':
    main()
